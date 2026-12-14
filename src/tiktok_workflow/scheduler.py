"""24/7 cloud scheduler dispatching due jobs to TikTok Inbox and notifying Telegram."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable

from tiktok_workflow.config import AccountsConfig
from tiktok_workflow.models import AccountProfile, JobStatus, PublishTarget, VideoJob, utc_now
from tiktok_workflow.music import format_track_label
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.tiktok_client import TikTokAuthError, TikTokClient

if TYPE_CHECKING:
    from tiktok_workflow.learning import LearningEngine

logger = logging.getLogger(__name__)

NotifyCallback = Callable[[int, str], Awaitable[None]]


def format_inbox_ready_notification(
    job: VideoJob,
    account: AccountProfile,
    *,
    note: str = "",
) -> str:
    """Format an HTML Telegram notification with a 1-tap copyable caption/hashtag block."""
    safe_account = html.escape(account.display_name, quote=False)
    safe_style = html.escape(
        "Edit (Mixtape Beat-Sync)" if job.edit_style == "edit" else "Standard",
        quote=False,
    )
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
    note_block = f"\n<i>{html.escape(note, quote=False)}</i>\n" if note else ""
    return (
        f"<b>Draft Ready in TikTok Inbox!</b>\n\n"
        f"<b>Account:</b> {safe_account}\n"
        f"<b>Style:</b> <code>{safe_style}</code>\n"
        f"<b>Theme:</b> <code>{safe_theme}</code>\n"
        f"{music_line}"
        f"<b>Publish ID:</b> <code>{safe_publish_id}</code>{note_block}\n\n"
        f"<b>Next in TikTok app:</b>\n"
        f"1. Open TikTok -&gt; Inbox -&gt; System Notifications -&gt; tap the draft notification from your app\n"
        f"{sound_step}"
        f"3. Tap to copy and paste this caption + hashtags:\n\n"
        f"<pre><code>{safe_copy}</code></pre>"
    )


def format_direct_published_notification(
    job: VideoJob,
    account: AccountProfile,
    *,
    privacy_note: str = "",
) -> str:
    """Format an HTML Telegram confirmation when a video is published directly to a TikTok account."""
    safe_account = html.escape(account.display_name, quote=False)
    safe_style = html.escape(
        "Edit (Mixtape Beat-Sync)" if job.edit_style == "edit" else "Standard",
        quote=False,
    )
    safe_theme = html.escape(job.theme_id, quote=False)
    safe_publish_id = html.escape(job.publish_id or "pending", quote=False)
    safe_copy = html.escape(job.full_caption(), quote=False)
    music_line = (
        f"<b>Music:</b> <code>{html.escape(format_track_label(job.music_path), quote=False)}</code>\n"
        if job.music_path
        else ""
    )
    priv_block = f"\n<i>{html.escape(privacy_note, quote=False)}</i>\n" if privacy_note else ""
    return (
        f"<b>Posted Directly to TikTok!</b>\n\n"
        f"<b>Account:</b> {safe_account}\n"
        f"<b>Style:</b> <code>{safe_style}</code>\n"
        f"<b>Theme:</b> <code>{safe_theme}</code>\n"
        f"{music_line}"
        f"<b>Publish ID:</b> <code>{safe_publish_id}</code>{priv_block}\n\n"
        f"<b>Caption Posted:</b>\n"
        f"<pre><code>{safe_copy}</code></pre>"
    )


def format_job_failure_notification(
    job: VideoJob,
    account: AccountProfile,
    error: str,
    *,
    auth_url: str = "",
) -> str:
    """Format an HTML Telegram error alert when a job fails permanently."""
    safe_account = html.escape(account.display_name, quote=False)
    safe_job_id = html.escape(job.job_id, quote=False)
    safe_error = html.escape(error, quote=False)
    auth_line = (
        f"\n<b>Reconnect TikTok OAuth:</b> {html.escape(auth_url, quote=False)}"
        if auth_url
        else ""
    )
    return (
        f"<b>TikTok Draft Upload Failed</b>\n\n"
        f"<b>Account:</b> {safe_account}\n"
        f"<b>Job ID:</b> <code>{safe_job_id}</code>\n"
        f"<b>Error:</b> {safe_error}"
        f"{auth_line}"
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
        public_base_url: str = "",
        vault_dir: Path | None = None,
        vault_push_interval_seconds: int = 120,
        default_chat_id: int = 0,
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
        self.public_base_url = public_base_url.rstrip("/")
        self.vault_dir = vault_dir
        self.vault_push_interval_seconds = max(10, int(vault_push_interval_seconds))
        self.default_chat_id = int(default_chat_id)
        self._last_metrics_sync: datetime | None = None
        self._last_vault_push: datetime | None = None
        self._run_lock = asyncio.Lock()

    def _auth_start_url(self, account_id: str) -> str:
        if self.public_base_url:
            return f"{self.public_base_url}/auth/tiktok/start/{account_id}"
        return f"/auth/tiktok/start/{account_id}"

    async def run_once(self, now: datetime | None = None) -> list[VideoJob]:
        """Process all currently due approved jobs once and return updated job objects."""
        async with self._run_lock:
            current = (now or utc_now()).astimezone(timezone.utc)
            due_jobs = self.storage.get_due_jobs(now_iso=current.isoformat())
            processed: list[VideoJob] = []

            for job in due_jobs:
                account = self.accounts_config.get(job.account_id)
                self.storage.update_job_status(job.job_id, JobStatus.UPLOADING, error_message=None)
                logger.info(
                    "Dispatching TikTok job %s (account=%s target=%s style=%s)",
                    job.job_id,
                    job.account_id,
                    job.publish_target.value,
                    job.edit_style,
                )

                try:
                    fallback_note = ""
                    privacy_note = ""
                    if job.publish_target == PublishTarget.DIRECT:
                        tok = self.storage.get_oauth_token(job.account_id)
                        if (
                            tok is not None
                            and "video.publish" not in tok.scope
                            and "video.upload" in tok.scope
                        ):
                            logger.warning(
                                "Account %s lacks video.publish scope; falling back to TikTok Inbox Drafts for job %s",
                                job.account_id,
                                job.job_id,
                            )
                            publish_id = await self.tiktok_client.upload_video_to_inbox(
                                job.account_id,
                                Path(job.rendered_video_path),
                            )
                            target_status = JobStatus.SENT_TO_INBOX
                            if "video.publish" in getattr(self.tiktok_client, "oauth_scope", ""):
                                fallback_note = (
                                    "Delivered to TikTok Drafts because this account lacks 'video.publish' "
                                    f"(Direct Post) permission. Reconnect: {self._auth_start_url(job.account_id)}"
                                )
                            else:
                                fallback_note = (
                                    "Delivered to TikTok Drafts because this account lacks 'video.publish' "
                                    "(Direct Post) permission. Enable Direct Post in TikTok Developer Portal "
                                    f"and reconnect once enabled: {self._auth_start_url(job.account_id)}?direct=true"
                                )
                        else:
                            publish_id = await self.tiktok_client.upload_video_direct(
                                job.account_id,
                                Path(job.rendered_video_path),
                                title=job.full_caption(),
                                preferred_privacy=self.preferred_privacy,
                            )
                            target_status = JobStatus.PUBLISHED
                            actual_priv = getattr(
                                self.tiktok_client,
                                "last_direct_privacy_level",
                                self.preferred_privacy,
                            )
                            if actual_priv == "SELF_ONLY" and self.preferred_privacy != "SELF_ONLY":
                                privacy_note = (
                                    "Note: TikTok posted this as Private (SELF_ONLY) because the app is "
                                    "unaudited for public Direct Post — you can change visibility in TikTok."
                                )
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
                            format_direct_published_notification(
                                updated,
                                account,
                                privacy_note=privacy_note,
                            )
                            if target_status == JobStatus.PUBLISHED
                            else format_inbox_ready_notification(
                                updated,
                                account,
                                note=fallback_note,
                            )
                        )
                        await self._safe_notify(updated.chat_id, msg)
                        logger.info(
                            "Delivered job %s to TikTok (%s, publish_id=%s)",
                            updated.job_id,
                            target_status.value,
                            publish_id,
                        )
                except (TikTokAuthError, FileNotFoundError) as exc:
                    err_text = str(exc)
                    logger.error(
                        "TikTok delivery failed immediately for job %s (%s): %s",
                        job.job_id,
                        job.account_id,
                        err_text,
                    )
                    updated = self.storage.update_job_status(
                        job.job_id,
                        JobStatus.FAILED,
                        error_message=err_text,
                        increment_retry=True,
                    )
                    if updated is not None:
                        processed.append(updated)
                        auth_link = self._auth_start_url(job.account_id) if isinstance(exc, TikTokAuthError) else ""
                        await self._safe_notify(
                            updated.chat_id,
                            format_job_failure_notification(
                                updated,
                                account,
                                err_text,
                                auth_url=auth_link,
                            ),
                        )
                except Exception as exc:
                    err_text = str(exc)
                    next_retry = job.retry_count + 1
                    logger.exception(
                        "TikTok upload failed for job %s (attempt %d/%d)",
                        job.job_id,
                        next_retry,
                        self.max_retries,
                    )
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
                        # Re-queue with linear backoff so transient network errors retry cleanly.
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

    async def push_vault_to_drafts_once(self) -> int:
        """Push all unpushed altered videos in each account's Vault to its TikTok Drafts (Inbox)."""
        if self.vault_dir is None or not self.vault_dir.exists():
            return 0

        pushed_count = 0
        for acc_id, account in self.accounts_config.accounts.items():
            acc_dir = self.vault_dir / acc_id
            if not acc_dir.exists():
                continue

            mp4s = sorted(acc_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
            if not mp4s:
                continue

            # Skip if this TikTok account has not completed OAuth yet
            if self.storage.get_oauth_token(acc_id) is None:
                continue

            for mp4_path in mp4s:
                meta_path = mp4_path.with_suffix(".json")
                meta: dict = {}
                if meta_path.exists():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}
                if meta.get("pushed_to_drafts"):
                    continue

                job_id = str(meta.get("job_id") or mp4_path.stem)
                try:
                    publish_id = await self.tiktok_client.upload_video_to_inbox(acc_id, mp4_path)
                    meta["pushed_to_drafts"] = True
                    meta["publish_id"] = publish_id
                    meta["pushed_at"] = utc_now().isoformat()
                    meta["last_error"] = None
                    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

                    # Sync SQLite job status if a matching job exists
                    try:
                        self.storage.update_job_status(
                            job_id,
                            JobStatus.SENT_TO_INBOX,
                            publish_id=publish_id,
                            error_message=None,
                        )
                    except Exception:
                        pass

                    pushed_count += 1
                    logger.info(
                        "Pushed vault video %s to %s TikTok Drafts (publish_id=%s)",
                        mp4_path.name,
                        account.display_name,
                        publish_id,
                    )

                    chat_id = int(meta.get("chat_id") or self.default_chat_id or 0)
                    if chat_id and self.notify_callback is not None:
                        caption = str(meta.get("caption") or "").strip()
                        tags = " ".join(str(t) for t in (meta.get("hashtags") or [])).strip()
                        full_copy = f"{caption}\n\n{tags}".strip() if (caption and tags) else (caption or tags)
                        msg = (
                            f"<b>Vault Video Pushed to TikTok Drafts!</b>\n\n"
                            f"<b>Account:</b> {html.escape(account.display_name, quote=False)}\n"
                            f"<b>Header:</b> <code>{html.escape(str(meta.get('header_title') or mp4_path.stem), quote=False)}</code>\n"
                            f"<b>Variant:</b> {html.escape(str(meta.get('speed_label') or '1.00x'), quote=False)} · "
                            f"<code>{html.escape(str(meta.get('lighting_filter') or ''), quote=False)}</code>\n"
                            f"<b>Publish ID:</b> <code>{html.escape(publish_id, quote=False)}</code>\n\n"
                            f"<b>Caption + Hashtags (tap to copy):</b>\n"
                            f"<pre><code>{html.escape(full_copy, quote=False)}</code></pre>"
                        )
                        await self._safe_notify(chat_id, msg)
                except Exception as exc:
                    logger.warning(
                        "Vault draft push failed for %s (%s): %s",
                        mp4_path.name,
                        account.display_name,
                        exc,
                    )
                    meta["last_error"] = str(exc)[:300]
                    try:
                        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                    except Exception:
                        pass
        return pushed_count

    async def run_forever(self, stop_event: asyncio.Event) -> None:
        """Continuously dispatch due jobs, push Vault videos to TikTok Drafts every 2 min, and sync metrics."""
        while not stop_event.is_set():
            try:
                await self.run_once()
                now = utc_now()
                if (
                    self._last_vault_push is None
                    or (now - self._last_vault_push).total_seconds()
                    >= self.vault_push_interval_seconds
                ):
                    await self.push_vault_to_drafts_once()
                    self._last_vault_push = utc_now()
                if self.learning_engine is not None:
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
