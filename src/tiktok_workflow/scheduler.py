"""24/7 cloud scheduler dispatching due jobs to TikTok Inbox and notifying Telegram."""

from __future__ import annotations

import asyncio
import html
import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable

from tiktok_workflow.config import AccountsConfig
from tiktok_workflow.models import AccountProfile, JobStatus, PublishTarget, VideoJob, utc_now
from tiktok_workflow.music import format_track_label
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.tiktok_client import TikTokClient

if TYPE_CHECKING:
    from tiktok_workflow.learning import LearningEngine

logger = logging.getLogger(__name__)

NotifyCallback = Callable[[int, str], Awaitable[None]]


def format_inbox_ready_notification(job: VideoJob, account: AccountProfile) -> str:
    """Format an HTML Telegram notification with a 1-tap copyable caption/hashtag block."""
    safe_account = html.escape(account.display_name, quote=False)
    safe_theme = html.escape(job.theme_id, quote=False)
    safe_publish_id = html.escape(job.publish_id or "pending", quote=False)
    safe_copy = html.escape(job.full_caption(), quote=False)
    if job.music_path:
        safe_music = html.escape(format_track_label(job.music_path), quote=False)
        music_line = f"<b>Music:</b> <code>{safe_music}</code>\n"
        sound_step = "2. Review your mixed audio (or swap/layer a trending sound if desired)\n"
    else:
        music_line = ""
        sound_step = "2. Pick your trending sound manually\n"
    return (
        f"<b>Draft Ready in TikTok Inbox!</b>\n\n"
        f"<b>Account:</b> {safe_account}\n"
        f"<b>Theme:</b> <code>{safe_theme}</code>\n"
        f"{music_line}"
        f"<b>Publish ID:</b> <code>{safe_publish_id}</code>\n\n"
        f"<b>Next in TikTok app:</b>\n"
        f"1. Open your TikTok Inbox notification for this draft\n"
        f"{sound_step}"
        f"3. Tap to copy and paste this caption + hashtags:\n\n"
        f"<pre><code>{safe_copy}</code></pre>"
    )


def format_direct_published_notification(job: VideoJob, account: AccountProfile) -> str:
    """Format an HTML Telegram confirmation when a video is published directly to a TikTok account."""
    safe_account = html.escape(account.display_name, quote=False)
    safe_theme = html.escape(job.theme_id, quote=False)
    safe_publish_id = html.escape(job.publish_id or "pending", quote=False)
    safe_copy = html.escape(job.full_caption(), quote=False)
    music_line = (
        f"<b>Music:</b> <code>{html.escape(format_track_label(job.music_path), quote=False)}</code>\n"
        if job.music_path
        else ""
    )
    return (
        f"<b>Posted Directly to TikTok!</b>\n\n"
        f"<b>Account:</b> {safe_account}\n"
        f"<b>Theme:</b> <code>{safe_theme}</code>\n"
        f"{music_line}"
        f"<b>Publish ID:</b> <code>{safe_publish_id}</code>\n\n"
        f"<b>Caption Posted:</b>\n"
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
        learning_engine: LearningEngine | None = None,
        metrics_sync_interval_seconds: int = 21600,
        preferred_privacy: str = "PUBLIC_TO_EVERYONE",
    ) -> None:
        self.storage = storage
        self.accounts_config = accounts_config
        self.tiktok_client = tiktok_client
        self.notify_callback = notify_callback
        self.poll_interval_seconds = max(1, int(poll_interval_seconds))
        self.max_retries = max(1, int(max_retries))
        self.learning_engine = learning_engine
        self.metrics_sync_interval_seconds = max(60, int(metrics_sync_interval_seconds))
        self.preferred_privacy = preferred_privacy
        self._last_metrics_sync: datetime | None = None

    async def run_once(self, now: datetime | None = None) -> list[VideoJob]:
        """Process all currently due approved jobs once and return updated job objects."""
        current = (now or utc_now()).astimezone(timezone.utc)
        due_jobs = self.storage.get_due_jobs(now_iso=current.isoformat())
        processed: list[VideoJob] = []

        for job in due_jobs:
            account = self.accounts_config.get(job.account_id)
            self.storage.update_job_status(job.job_id, JobStatus.UPLOADING, error_message=None)

            try:
                if job.publish_target == PublishTarget.DIRECT:
                    publish_id = await self.tiktok_client.upload_video_direct(
                        job.account_id,
                        Path(job.rendered_video_path),
                        title=job.full_caption(),
                        preferred_privacy=self.preferred_privacy,
                    )
                    target_status = JobStatus.PUBLISHED
                else:
                    publish_id = await self.tiktok_client.upload_video_to_inbox(
                        job.account_id,
                        Path(job.rendered_video_path),
                    )
                    target_status = JobStatus.SENT_TO_INBOX

                updated = self.storage.update_job_status(
                    job.job_id,
                    target_status,
                    publish_id=publish_id,
                    error_message=None,
                )
                if updated is not None:
                    self._cleanup_job_files(updated)
                    processed.append(updated)
                    msg = (
                        format_direct_published_notification(updated, account)
                        if target_status == JobStatus.PUBLISHED
                        else format_inbox_ready_notification(updated, account)
                    )
                    await self._safe_notify(updated.chat_id, msg)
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
            src_path = Path(job.source_video_path)
            try:
                if src_path.is_dir():
                    shutil.rmtree(src_path, ignore_errors=True)
                else:
                    src_path.unlink(missing_ok=True)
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

    async def sync_tiktok_metrics_once(self) -> int:
        """Pull stats from TikTok Display API (video.list) when granted and link to recent jobs."""
        if self.learning_engine is None:
            return 0

        synced = 0
        for account_id in self.storage.list_connected_accounts():
            tok = self.storage.get_oauth_token(account_id)
            if tok is None or "video.list" not in tok.scope:
                continue
            try:
                videos = await self.tiktok_client.fetch_user_videos(account_id, max_count=20)
            except Exception:
                logger.warning("Failed to fetch TikTok video metrics for %s", account_id, exc_info=True)
                continue
            if not videos:
                continue

            recent_jobs = [
                j
                for j in self.storage.list_recent_jobs(account_id=account_id, limit=25)
                if j.status in (JobStatus.SENT_TO_INBOX, JobStatus.PUBLISHED)
            ]
            for vid in videos:
                title = str(vid.get("title") or "").strip().lower()
                matched_job: VideoJob | None = None
                if title:
                    for j in recent_jobs:
                        cap_low = j.caption.strip().lower()
                        if cap_low and (cap_low[:28] in title or title[:28] in cap_low):
                            matched_job = j
                            break
                if matched_job is None and len(recent_jobs) == 1:
                    matched_job = recent_jobs[0]
                if matched_job is None:
                    continue

                views = int(vid.get("view_count") or 0)
                likes = int(vid.get("like_count") or 0)
                comments = int(vid.get("comment_count") or 0)
                shares = int(vid.get("share_count") or 0)
                existing = self.storage.list_post_metrics(job_id=matched_job.job_id, limit=1)
                if existing and (
                    existing[0].views == views
                    and existing[0].likes == likes
                    and existing[0].comments == comments
                    and existing[0].shares == shares
                ):
                    continue

                await self.learning_engine.record_metrics(
                    job_id=matched_job.job_id,
                    account_id=account_id,
                    views=views,
                    likes=likes,
                    comments=comments,
                    shares=shares,
                    source="tiktok_api",
                    notes=f"TikTok video {vid.get('id', '')}".strip(),
                )
                synced += 1
        return synced

    async def run_forever(self, stop_event: asyncio.Event) -> None:
        """Continuously dispatch due jobs and periodically sync TikTok video metrics."""
        while not stop_event.is_set():
            try:
                await self.run_once()
                if self.learning_engine is not None:
                    now = utc_now()
                    if (
                        self._last_metrics_sync is None
                        or (now - self._last_metrics_sync).total_seconds()
                        >= self.metrics_sync_interval_seconds
                    ):
                        await self.sync_tiktok_metrics_once()
                        self._last_metrics_sync = now
            except Exception:
                logger.exception("Scheduler poll iteration failed")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.poll_interval_seconds)
            except TimeoutError:
                continue
