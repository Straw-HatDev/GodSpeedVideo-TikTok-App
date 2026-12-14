"""Telegram Bot adapter wiring python-telegram-bot to MenuEngine and AgentOrchestrator."""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from tiktok_workflow.config import AppSettings
from tiktok_workflow.models import JobStatus, SessionStep, utc_now
from tiktok_workflow.music import render_audio_preview
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.telegram_menus import MenuEngine, MenuResponse
from tiktok_workflow.video_editor import probe_video_duration
from tiktok_workflow.web import create_upload_link

logger = logging.getLogger(__name__)


def _to_inline_markup(response: MenuResponse) -> Any:
    if not response.buttons:
        return None
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup

    keyboard = [
        [InlineKeyboardButton(btn.text, callback_data=btn.callback_data) for btn in row]
        for row in response.buttons
    ]
    return InlineKeyboardMarkup(keyboard)


class TelegramWorkflowBot:
    """Interactive Telegram bot receiving phone clips and guiding account/theme/schedule selection."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        storage: WorkflowStorage,
        menu_engine: MenuEngine,
        learning_engine: Any = None,
        scheduler: Any = None,
        auto_distributor: Any = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.menu_engine = menu_engine
        self.learning_engine = learning_engine or getattr(menu_engine, "learning_engine", None)
        self.scheduler = scheduler
        self.auto_distributor = auto_distributor
        self.application: Any = None

    def is_authorized(self, user_id: int | None) -> bool:
        if user_id is None:
            return False
        if not self.settings.telegram_allowed_user_ids:
            return False
        return int(user_id) in self.settings.telegram_allowed_user_ids

    def build_application(self) -> Any:
        from telegram.ext import (
            Application,
            CallbackQueryHandler,
            CommandHandler,
            MessageHandler,
            filters,
        )

        builder = Application.builder().token(self.settings.telegram_bot_token)
        if self.settings.telegram_api_base_url:
            builder = builder.base_url(self.settings.telegram_api_base_url)
        if self.settings.telegram_file_base_url:
            builder = builder.base_file_url(self.settings.telegram_file_base_url)

        app = builder.build()
        app.add_handler(CommandHandler("start", self._cmd_start))
        app.add_handler(CommandHandler("upload", self._cmd_upload))
        app.add_handler(CommandHandler("accounts", self._cmd_accounts))
        app.add_handler(CommandHandler("vault", self._cmd_vault))
        app.add_handler(CommandHandler("status", self._cmd_status))
        app.add_handler(CommandHandler("brain", self._cmd_brain))
        app.add_handler(CommandHandler("perf", self._cmd_perf))
        app.add_handler(CommandHandler("music", self._cmd_music))
        app.add_handler(CommandHandler("cancel", self._cmd_cancel))
        app.add_handler(
            MessageHandler(filters.VIDEO | filters.Document.VIDEO, self._handle_video_message)
        )
        audio_filter = filters.AUDIO | filters.VOICE | filters.Document.AUDIO
        for ext in ("mp3", "m4a", "wav", "aac", "ogg", "flac", "opus"):
            audio_filter = audio_filter | filters.Document.FileExtension(ext)
        app.add_handler(
            MessageHandler(audio_filter, self._handle_audio_message)
        )
        app.add_handler(MessageHandler(filters.PHOTO, self._handle_photo_message))
        app.add_handler(CallbackQueryHandler(self._handle_callback))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self._handle_text))
        self.application = app
        return app

    async def start_polling(self) -> None:
        if self.application is None:
            self.build_application()
        await self.application.initialize()
        await self.application.start()
        await self.application.updater.start_polling(drop_pending_updates=True)

    async def stop(self) -> None:
        if self.application is None:
            return
        try:
            await self.application.updater.stop()
        except Exception:
            pass
        try:
            await self.application.stop()
            await self.application.shutdown()
        except Exception:
            pass

    async def send_notification(self, chat_id: int, message: str) -> None:
        if self.application is None:
            return
        await self.application.bot.send_message(
            chat_id=chat_id,
            text=message,
            parse_mode="HTML",
        )

    async def send_menu(self, chat_id: int, response: MenuResponse) -> None:
        """Push an interactive MenuEngine message (e.g., after a browser upload finishes)."""
        if self.application is None:
            return
        await self.application.bot.send_message(
            chat_id=chat_id,
            text=response.text,
            reply_markup=_to_inline_markup(response),
        )

    async def _guard(self, update: Any) -> bool:
        user = getattr(update, "effective_user", None)
        uid = getattr(user, "id", None)
        if self.is_authorized(uid):
            return True
        msg = getattr(update, "effective_message", None)
        if msg is not None:
            await msg.reply_text(
                "Unauthorized. Add your numeric Telegram user ID to TELEGRAM_ALLOWED_USER_IDS."
            )
        return False

    def _account_label(self, account_id: str) -> str:
        if self.settings.accounts_config is not None and account_id in self.settings.accounts_config.accounts:
            return self.settings.accounts_config.get(account_id).short_label
        return account_id

    async def _cmd_start(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        acc_names = (
            [p.short_label for p in self.settings.accounts_config.accounts.values()]
            if self.settings.accounts_config is not None
            else []
        )
        acc_count = len(acc_names)
        acc_list = ", ".join(acc_names) if acc_names else "None configured"
        await update.effective_message.reply_text(
            "GodSpeedVideo Auto-Scheduler is LIVE!\n\n"
            f"Connected Accounts ({acc_count}): {acc_list}.\n"
            "Zero menus & zero editing steps — every video from Video Hub (or sent here) is automatically:\n"
            f"• Turned into {acc_count} unique variants with micro speed & lighting differences\n"
            "• Stamped with a different classic TikTok white-bubble header title\n"
            "• Paired with a different caption & non-overlapping hashtags\n"
            f"• Auto-scheduled across all {acc_count} TikTok accounts!\n\n"
            "Commands: /vault | /accounts | /status | /upload | /cancel"
        )

    async def _cmd_upload(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        link = create_upload_link(
            chat_id=update.effective_chat.id,
            user_id=update.effective_user.id,
            storage=self.storage,
            public_base_url=self.settings.public_base_url,
        )
        await update.effective_message.reply_text(
            "Tap this private upload link (expires in 30 minutes, up to 250 MB):\n"
            f"{link}\n\n"
            "Pick the video on your phone and submit — your editing menu will appear right here as soon as it finishes."
        )

    async def _cmd_accounts(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        if self.settings.accounts_config is None:
            await update.effective_message.reply_text("No accounts config loaded.")
            return

        connected = set(self.storage.list_connected_accounts())
        direct_scope_enabled = "video.publish" in self.settings.tiktok_oauth_scope
        lines = ["Managed TikTok Accounts:\n"]
        for acc_id, prof in self.settings.accounts_config.accounts.items():
            tok = self.storage.get_oauth_token(acc_id)
            if tok is not None:
                if "video.publish" in tok.scope:
                    direct_note = "Ready (Drafts + Direct Post)"
                elif direct_scope_enabled:
                    direct_note = (
                        "Drafts ready — reconnect link below for Direct Post (video.publish)"
                    )
                else:
                    direct_note = "Drafts/Inbox ready (video.upload)"
                status = f"Connected | {direct_note}"
            else:
                status = "Connected" if acc_id in connected else "Not connected"
            auth_link = f"{self.settings.public_base_url}/auth/tiktok/start/{acc_id}"
            lines.append(
                f"• {prof.display_name} ({acc_id})\n"
                f"  Text mode: {prof.text_mode.value}\n"
                f"  Status: {status}\n"
                f"  Connect OAuth: {auth_link}"
            )
        lines.append(
            f"Active OAuth scope: {self.settings.tiktok_oauth_scope}\n"
            "Note: Direct Post requires enabling Direct Post (video.publish) in the "
            "TikTok Developer Portal and setting TIKTOK_OAUTH_SCOPE=video.upload,video.publish."
        )
        await update.effective_message.reply_text("\n\n".join(lines))

    async def _cmd_vault(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        if self.settings.accounts_config is None:
            await update.effective_message.reply_text("No accounts configured.")
            return
        lines = ["Account Video Vaults (altered variants archived per account):\n"]
        for acc_id, prof in self.settings.accounts_config.accounts.items():
            vdir = self.settings.account_vault_dir(acc_id)
            mp4s = sorted(vdir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True) if vdir.exists() else []
            latest = mp4s[0].name if mp4s else "empty"
            lines.append(f"• {prof.display_name} ({acc_id}): {len(mp4s)} video(s) · latest: {latest}")
        vault_url = f"{self.settings.public_base_url.rstrip('/')}/vault"
        lines.append(f"\nOpen Account Vaults Web UI:\n{vault_url}")
        await update.effective_message.reply_text("\n".join(lines))

    async def _cmd_status(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        chat_id = update.effective_chat.id
        jobs = self.storage.list_jobs(chat_id=chat_id, limit=15)
        if not jobs:
            await update.effective_message.reply_text("No scheduled or recent video jobs yet.")
            return
        lines = ["Recent Video Jobs:\n"]
        for job in jobs:
            err_note = f" — Error: {job.error_message[:120]}" if job.error_message else ""
            lines.append(
                f"• [{job.status.value}] {self._account_label(job.account_id)} "
                f"[{job.edit_style} | {job.publish_target.value} | {job.theme_id}] — {job.scheduled_at}{err_note}"
            )
        await update.effective_message.reply_text("\n".join(lines))

    async def _cmd_brain(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        if self.settings.accounts_config is None or self.learning_engine is None:
            await update.effective_message.reply_text("Learning engine is not initialized.")
            return
        sections = [
            self.learning_engine.format_playbook_summary(acc_id)
            for acc_id in self.settings.accounts_config.accounts
        ]
        await update.effective_message.reply_text(
            "Learned AI Editing Playbooks:\n\n" + "\n\n".join(sections)
        )

    async def _cmd_perf(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        resp = self.menu_engine.build_perf_picker_menu(update.effective_chat.id)
        await update.effective_message.reply_text(
            resp.text, reply_markup=_to_inline_markup(resp)
        )

    async def _cmd_music(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        await update.effective_message.reply_text(self.menu_engine.build_music_library_summary())

    async def _handle_audio_message(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        message = update.effective_message
        media = message.audio or message.voice or message.document
        if media is None:
            return

        from telegram.error import BadRequest

        self.settings.ensure_directories()
        target_path = self.menu_engine.music_library.allocate_upload_path(
            original_filename=getattr(media, "file_name", None),
            title=getattr(media, "title", None),
            mime_type=getattr(media, "mime_type", None),
        )
        try:
            tg_file = await context.bot.get_file(media.file_id)
            await tg_file.download_to_drive(custom_path=str(target_path))
        except BadRequest as exc:
            target_path.unlink(missing_ok=True)
            if "too big" in str(exc).lower():
                await message.reply_text(
                    "That audio file exceeds Telegram's 20 MB cloud Bot API download limit."
                )
                return
            raise
        except Exception:
            target_path.unlink(missing_ok=True)
            raise

        latest = self.storage.get_latest_session_for_chat(update.effective_chat.id)
        if latest is not None and latest.state == SessionStep.AWAITING_JOB_MUSIC_UPLOAD:
            await message.reply_text(
                "Re-rendering video with your uploaded music (vocal boost + noise reduction)..."
            )

        track = self.menu_engine.music_library.track_from_path(target_path)
        try:
            resp = await self.menu_engine.handle_music_upload(
                chat_id=update.effective_chat.id,
                track=track,
                render=True,
            )
            await self._deliver_menu_response(
                update.effective_chat.id,
                message,
                resp,
                context,
            )
        except Exception as exc:
            logger.exception("Audio handling failed")
            await message.reply_text(
                f"Saved '{track.name}', but processing failed: {exc}\n\n"
                "Try selecting it again or run /cancel."
            )

    async def _handle_photo_message(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        message = update.effective_message
        photos = getattr(message, "photo", None)
        if not photos:
            return
        self.settings.ensure_directories()
        img_path = self.settings.raw_uploads_dir / f"analytics_{uuid.uuid4().hex[:8]}.jpg"
        try:
            tg_file = await context.bot.get_file(photos[-1].file_id)
            await tg_file.download_to_drive(custom_path=str(img_path))
            resp = await self.menu_engine.handle_analytics_screenshot(
                update.effective_chat.id, img_path
            )
            await message.reply_text(resp.text, reply_markup=_to_inline_markup(resp))
        except Exception as exc:
            logger.exception("Analytics screenshot handling failed")
            await message.reply_text(
                f"Could not read that screenshot: {exc}\n\n"
                "You can also run /perf and type your stats manually (e.g. `views 12000 likes 800 completion 40%`)."
            )
        finally:
            try:
                img_path.unlink(missing_ok=True)
            except OSError:
                pass

    async def _cmd_cancel(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        session = self.storage.get_latest_session_for_chat(update.effective_chat.id)
        if session is None:
            await update.effective_message.reply_text("No active menu session to cancel.")
            return
        for jid in session.active_job_ids:
            job = self.storage.update_job_status(jid, JobStatus.CANCELLED)
            if job is not None and job.rendered_video_path:
                rendered = Path(job.rendered_video_path)
                for p in (rendered, rendered.with_suffix(".ass")):
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
        if session.source_video_path and not self.storage.has_active_jobs_for_source(
            session.source_video_path
        ):
            src_path = Path(session.source_video_path)
            try:
                if src_path.is_dir():
                    shutil.rmtree(src_path, ignore_errors=True)
                else:
                    src_path.unlink(missing_ok=True)
            except OSError:
                pass
        session.state = SessionStep.COMPLETED
        self.storage.save_session(session)
        await update.effective_message.reply_text("Active session and pending jobs cancelled.")

    async def _handle_video_message(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        message = update.effective_message
        media = message.video or message.document
        if media is None:
            return

        from telegram.error import BadRequest

        self.settings.ensure_directories()
        raw_path = self.settings.raw_uploads_dir / f"{uuid.uuid4().hex[:12]}.mp4"

        try:
            tg_file = await context.bot.get_file(media.file_id)
            await tg_file.download_to_drive(custom_path=str(raw_path))
        except BadRequest as exc:
            if "too big" in str(exc).lower():
                link = create_upload_link(
                    chat_id=update.effective_chat.id,
                    user_id=update.effective_user.id,
                    storage=self.storage,
                    public_base_url=self.settings.public_base_url,
                )
                await message.reply_text(
                    "That video exceeds Telegram's 20 MB download limit.\n"
                    "Tap this private upload link (valid 30 min, up to 250 MB) to send it straight to your server:\n"
                    f"{link}\n\n"
                    "As soon as it finishes uploading, your editing menu will pop up right here."
                )
                return
            raise

        if self.auto_distributor is not None:
            caption_hint = (getattr(message, "caption", None) or "").strip()
            file_title = Path(getattr(media, "file_name", None) or raw_path.name).stem
            await message.reply_text(
                "Video received! Creating 3 unique TikTok variants (normal, micro-slow, micro-fast) "
                "with white-bubble headers & auto-scheduling all 3 accounts..."
            )
            try:
                await self.auto_distributor.ingest_and_schedule(
                    source_path=raw_path,
                    title=caption_hint or file_title,
                    caption_hint=caption_hint,
                    chat_id=update.effective_chat.id,
                    user_id=update.effective_user.id,
                    source_label="Telegram",
                )
            except Exception as exc:
                logger.exception("Auto-distributor failed for Telegram video")
                await message.reply_text(f"Auto-scheduling failed: {exc}")
            return

        duration = getattr(media, "duration", None)
        duration_sec = float(duration) if duration else probe_video_duration(raw_path, default_sec=30.0)

        _, response = self.menu_engine.start_video_session(
            chat_id=update.effective_chat.id,
            user_id=update.effective_user.id,
            source_video_path=raw_path,
            video_duration_sec=duration_sec,
        )
        await message.reply_text(response.text, reply_markup=_to_inline_markup(response))

    async def _handle_callback(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        query = update.callback_query
        data = query.data or ""
        if data.startswith("musprev:"):
            track_id = data.split(":", 1)[1]
            track = self.menu_engine.music_library.get_track(track_id)
            if track is None or not track.path.exists():
                await query.answer("Track not found in library.", show_alert=True)
                return
            await query.answer(f"Sending 5s preview: {track.name[:35]}")
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    preview_path = Path(tmp) / f"preview_{track.track_id}.mp3"
                    await asyncio.to_thread(
                        render_audio_preview,
                        track.path,
                        preview_path,
                        duration_sec=5.0,
                    )
                    with preview_path.open("rb") as fh:
                        await context.bot.send_audio(
                            chat_id=update.effective_chat.id,
                            audio=fh,
                            title=f"{track.name[:48]} (5s preview)",
                            duration=5,
                            caption=f"🔊 5s preview: {track.name}",
                            write_timeout=60,
                            read_timeout=60,
                        )
            except Exception as exc:
                logger.exception("Audio preview failed for track %s", track_id)
                await context.bot.send_message(
                    chat_id=update.effective_chat.id,
                    text=f"Could not generate 5s audio preview for '{track.name}': {exc}",
                )
            return

        await query.answer()

        if data.startswith("sched:") and not data.endswith(":custom"):
            parts = data.split(":")
            sess = self.storage.get_session(parts[1]) if len(parts) >= 2 else None
            if sess is not None and sess.edit_style == "edit":
                await query.edit_message_text(
                    "AI agents are analyzing audio beats, picking themes, and rendering your TikTok mixtape edit..."
                )
            else:
                await query.edit_message_text(
                    "AI agents are cutting to talking/showing moments, adding spoken subtitles, mixing music, and rendering..."
                )
        elif (
            data.startswith("setmus:")
            and not data.endswith(":upload")
            and not data.endswith(":back")
            and not data.endswith(":list")
        ):
            await query.edit_message_text(
                "Re-rendering video with your selected music..."
            )

        try:
            response = await self.menu_engine.handle_callback(data, render=True)
            await self._deliver_menu_response(
                update.effective_chat.id, query.message, response, context
            )
            if (
                data.startswith("rev:")
                and data.endswith(":approve")
                and self.scheduler is not None
                and response.jobs
            ):
                now = utc_now()
                if any(
                    datetime.fromisoformat(j.scheduled_at) <= now + timedelta(minutes=2)
                    for j in response.jobs
                ):
                    task = asyncio.create_task(self.scheduler.run_once())

                    def _log_dispatch_done(t: asyncio.Task[Any]) -> None:
                        if not t.cancelled() and t.exception() is not None:
                            logger.error(
                                "Immediate TikTok dispatch task failed",
                                exc_info=t.exception(),
                            )

                    task.add_done_callback(_log_dispatch_done)
        except Exception as exc:
            logger.exception("Callback handling failed for %s", data)
            await context.bot.send_message(
                chat_id=update.effective_chat.id,
                text=(
                    f"Something went wrong while processing your video: {exc}\n\n"
                    "Try sending the video again or run /cancel."
                ),
            )

    async def _handle_text(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        try:
            response = await self.menu_engine.handle_text_input(
                chat_id=update.effective_chat.id,
                text=update.effective_message.text or "",
                render=True,
            )
            if response is None:
                return
            await self._deliver_menu_response(
                update.effective_chat.id,
                update.effective_message,
                response,
                context,
            )
        except Exception as exc:
            logger.exception("Text input handling failed for chat %s", update.effective_chat.id)
            await context.bot.send_message(
                chat_id=update.effective_chat.id,
                text=(
                    f"Something went wrong while handling your reply: {exc}\n\n"
                    "Try sending the video again or run /cancel."
                ),
            )

    async def _deliver_menu_response(
        self,
        chat_id: int,
        origin_message: Any,
        response: MenuResponse,
        context: Any,
    ) -> None:
        if response.should_send_previews and response.jobs:
            for job in response.jobs:
                rendered = Path(job.rendered_video_path)
                if rendered.exists():
                    try:
                        with rendered.open("rb") as fh:
                            await context.bot.send_video(
                                chat_id=chat_id,
                                video=fh,
                                caption=f"Preview: {self._account_label(job.account_id)} ({job.theme_id})",
                                supports_streaming=True,
                                write_timeout=120,
                                read_timeout=120,
                            )
                    except Exception as exc:
                        logger.warning(
                            "Could not send Telegram video preview for job %s: %s",
                            job.job_id,
                            exc,
                        )
                        await context.bot.send_message(
                            chat_id=chat_id,
                            text=(
                                f"Rendered {self._account_label(job.account_id)} ({job.theme_id}), "
                                "but the preview exceeded Telegram's send limit — it is still ready to approve below."
                            ),
                        )
        if (
            response.edit_origin_message
            and origin_message is not None
            and not response.should_send_previews
        ):
            try:
                await origin_message.edit_text(
                    text=response.text,
                    reply_markup=_to_inline_markup(response),
                )
                return
            except Exception as exc:
                if "message is not modified" in str(exc).lower():
                    return
                logger.warning("Could not edit menu message in place; sending new message: %s", exc)
        await context.bot.send_message(
            chat_id=chat_id,
            text=response.text,
            reply_markup=_to_inline_markup(response),
        )
