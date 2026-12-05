"""24/7 cloud scheduler dispatching due jobs to TikTok Inbox and notifying Telegram."""

from __future__ import annotations

import asyncio
import html
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Awaitable, Callable

from tiktok_workflow.config import AccountsConfig
from tiktok_workflow.models import AccountProfile, JobStatus, VideoJob, utc_now
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.tiktok_client import TikTokClient

logger = logging.getLogger(__name__)

NotifyCallback = Callable[[int, str], Awaitable[None]]


def format_inbox_ready_notification(job: VideoJob, account: AccountProfile) -> str:
    """Format an HTML Telegram notification with a 1-tap copyable caption/hashtag block."""
    safe_account = html.escape(account.display_name, quote=False)
    safe_theme = html.escape(job.theme_id, quote=False)
    safe_publish_id = html.escape(job.publish_id or "pending", quote=False)
    safe_copy = html.escape(job.full_caption(), quote=False)
    return (
        f"<b>Draft Ready in TikTok Inbox!</b>\n\n"
        f"<b>Account:</b> {safe_account}\n"
        f"<b>Theme:</b> <code>{safe_theme}</code>\n"
        f"<b>Publish ID:</b> <code>{safe_publish_id}</code>\n\n"
        f"<b>Next in TikTok app:</b>\n"
        f"1. Open your TikTok Inbox notification for this draft\n"
        f"2. Pick your trending sound manually\n"
        f"3. Tap to copy and paste this caption + hashtags:\n\n"
        f"<pre><code>{safe_copy}</code></pre>"
    )


def format_job_failure_notification(job: VideoJob, account: AccountProfile, error: str) -> str:
    """Format an HTML Telegram error alert when a job fails permanently."""
    safe_account = html.escape(account.display_name, quote=False)
    safe_job_id = html.escape(job.job_id, quote=False)
    safe_error = html.escape(error, quote=False)
    return (
        f"<b>TikTok Draft Upload Failed</b>\n\n"
        f"<b>Account:</b> {safe_account}\n"
        f"<b>Job ID:</b> <code>{safe_job_id}</code>\n"
        f"<b>Error:</b> {safe_error}"
    )


class DraftScheduler:
    """Polls SQLite for due approved jobs and uploads them to TikTok Drafts 24/7."""

    def __init__(
        self,
        *,
        storage: WorkflowStorage,
        accounts_config: AccountsConfig,
        tiktok_client: TikTokClient,
        notify_callback: NotifyCallback | None = None,
        poll_interval_seconds: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.storage = storage
        self.accounts_config = accounts_config
        self.tiktok_client = tiktok_client
        self.notify_callback = notify_callback
        self.poll_interval_seconds = max(1, int(poll_interval_seconds))
        self.max_retries = max(1, int(max_retries))

    async def run_once(self, now: datetime | None = None) -> list[VideoJob]:
        """Process all currently due approved jobs once and return updated job objects."""
        current = (now or utc_now()).astimezone(timezone.utc)
        due_jobs = self.storage.get_due_jobs(now_iso=current.isoformat())
        processed: list[VideoJob] = []

        for job in due_jobs:
            account = self.accounts_config.get(job.account_id)
            self.storage.update_job_status(job.job_id, JobStatus.UPLOADING, error_message=None)

            try:
                publish_id = await self.tiktok_client.upload_video_to_inbox(
                    job.account_id,
                    Path(job.rendered_video_path),
                )
                updated = self.storage.update_job_status(
                    job.job_id,
                    JobStatus.SENT_TO_INBOX,
                    publish_id=publish_id,
                    error_message=None,
                )
                if updated is not None:
                    self._cleanup_job_files(updated)
                    processed.append(updated)
                    await self._safe_notify(
                        updated.chat_id,
                        format_inbox_ready_notification(updated, account),
                    )
            except Exception as exc:
                err_text = str(exc)
                next_retry = job.retry_count + 1
                if next_retry >= self.max_retries:
                    updated = self.storage.update_job_status(
                        job.job_id,
                        JobStatus.FAILED,
                        error_message=err_text,
                        increment_retry=True,
                    )
                    if updated is not None:
                        processed.append(updated)
                        await self._safe_notify(
                            updated.chat_id,
                            format_job_failure_notification(updated, account, err_text),
                        )
                else:
                    # Re-queue with linear backoff so transient network/token errors retry cleanly.
                    updated = self.storage.update_job_status(
                        job.job_id,
                        JobStatus.APPROVED,
                        error_message=err_text,
                        increment_retry=True,
                    )
                    if updated is not None:
                        updated.scheduled_at = (
                            current + timedelta(minutes=2 * next_retry)
                        ).isoformat()
                        self.storage.save_job(updated)
                        processed.append(updated)

        return processed

    def _cleanup_job_files(self, job: VideoJob) -> None:
        """Delete rendered artifacts and unreferenced raw source videos after upload."""
        if job.rendered_video_path:
            rendered = Path(job.rendered_video_path)
            for path in (rendered, rendered.with_suffix(".ass")):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Failed to delete rendered file %s", path, exc_info=True)

        if job.source_video_path and not self.storage.has_active_jobs_for_source(job.source_video_path):
            try:
                Path(job.source_video_path).unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Failed to delete source file %s", job.source_video_path, exc_info=True
                )

    async def _safe_notify(self, chat_id: int, message: str) -> None:
        if self.notify_callback is None:
            return
        try:
            await self.notify_callback(chat_id, message)
        except Exception:
            # Never fail an already-completed TikTok Inbox upload on notification error.
            logger.exception("Failed to send Telegram notification to chat %s", chat_id)

    async def run_forever(self, stop_event: asyncio.Event) -> None:
        """Continuously dispatch due jobs until stop_event is set."""
        while not stop_event.is_set():
            try:
                await self.run_once()
            except Exception:
                logger.exception("Scheduler poll iteration failed")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.poll_interval_seconds)
            except TimeoutError:
                continue
