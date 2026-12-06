"""Telegram Bot adapter wiring python-telegram-bot to MenuEngine and AgentOrchestrator."""

from __future__ import annotations

import asyncio
import logging
import shutil
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from tiktok_workflow.config import AppSettings
from tiktok_workflow.models import JobStatus, SessionStep, utc_now
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.telegram_menus import MenuEngine, MenuResponse
from tiktok_workflow.video_editor import probe_video_duration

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
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.menu_engine = menu_engine
        self.learning_engine = learning_engine or getattr(menu_engine, "learning_engine", None)
        self.scheduler = scheduler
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
        app.add_handler(CommandHandler("accounts", self._cmd_accounts))
        app.add_handler(CommandHandler("status", self._cmd_status))
        app.add_handler(CommandHandler("brain", self._cmd_brain))
        app.add_handler(CommandHandler("perf", self._cmd_perf))
        app.add_handler(CommandHandler("music", self._cmd_music))
        app.add_handler(CommandHandler("faceless", self._cmd_faceless))
        app.add_handler(CommandHandler("cancel", self._cmd_cancel))
        app.add_handler(
            MessageHandler(filters.VIDEO | filters.Document.VIDEO, self._handle_video_message)
        )
        app.add_handler(
            MessageHandler(
                filters.AUDIO | filters.VOICE | filters.Document.AUDIO,
                self._handle_audio_message,
            )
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
        a_label = self._account_label("face_a")
        b_label = self._account_label("face_b")
        c_label = self._account_label("account_c")
        await update.effective_message.reply_text(
            "Send any video from your phone here to start!\n\n"
            "You can route it to:\n"
            f"• All 3 Accounts ({a_label}, {c_label} & {b_label} — all edited & staggered)\n"
            f"• Both ({a_label} & {c_label} — unique themes, captions, hashtags & bottom subtitles)\n"
            f"• {a_label} (themes, captions, hashtags & bottom subtitles)\n"
            f"• {c_label} (themes, captions, hashtags & bottom subtitles)\n"
            f"• {b_label} (unlimited creative director — full artistic control)\n\n"
            f"Or use /faceless (or /faceless <topic>) to have {b_label} create a faceless "
            "narrated clip from scratch with trending TikTok hooks, Gemini visuals & voiceover!\n\n"
            "Commands: /accounts | /status | /brain | /perf | /music | /faceless | /cancel"
        )

    async def _cmd_accounts(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        if self.settings.accounts_config is None:
            await update.effective_message.reply_text("No accounts config loaded.")
            return

        connected = set(self.storage.list_connected_accounts())
        lines = ["Managed TikTok Accounts:\n"]
        for acc_id, prof in self.settings.accounts_config.accounts.items():
            tok = self.storage.get_oauth_token(acc_id)
            if tok is not None:
                direct_note = (
                    "Ready (video.publish)"
                    if "video.publish" in tok.scope
                    else "Drafts only — reconnect link below for Direct Post (video.publish)"
                )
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
        await update.effective_message.reply_text("\n\n".join(lines))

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
            lines.append(
                f"• [{job.status.value}] {self._account_label(job.account_id)} ({job.theme_id}) — {job.scheduled_at}"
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

    async def _cmd_faceless(self, update: Any, context: Any) -> None:
        if not await self._guard(update):
            return
        args = getattr(context, "args", None) or []
        topic = " ".join(args).strip() or None
        _, response = self.menu_engine.start_faceless_session(
            chat_id=update.effective_chat.id,
            user_id=update.effective_user.id,
            topic=topic,
        )
        await update.effective_message.reply_text(
            response.text, reply_markup=_to_inline_markup(response)
        )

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
                await message.reply_text(
                    "That video exceeds Telegram's 20 MB cloud Bot API download limit.\n"
                    "To handle full-size >20 MB phone clips, run the included `telegram-bot-api` "
                    "container (`docker compose --profile large-files up -d`) and set "
                    "`TELEGRAM_API_BASE_URL` in `.env`."
                )
                return
            raise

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
        await query.answer()

        data = query.data or ""
        if data.startswith("sched:") and not data.endswith(":custom"):
            parts = data.split(":")
            sess = self.storage.get_session(parts[1]) if len(parts) >= 2 else None
            if sess is not None and sess.session_mode == "faceless":
                await query.edit_message_text(
                    "Quantum Carrot is writing a viral script, generating 9:16 visuals, "
                    "recording Gemini voiceover, and rendering your faceless clip..."
                )
            else:
                await query.edit_message_text(
                    "AI agents are analyzing your video, selecting looks, and rendering edits..."
                )
        elif data.startswith("setthm:"):
            await query.edit_message_text("Re-rendering video with your selected theme...")
        elif data.startswith("setmus:") and not data.endswith(":upload") and not data.endswith(":back"):
            await query.edit_message_text(
                "Re-rendering video with your selected music (vocal boost + noise reduction)..."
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
                    asyncio.create_task(self.scheduler.run_once())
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
                    with rendered.open("rb") as fh:
                        await context.bot.send_video(
                            chat_id=chat_id,
                            video=fh,
                            caption=f"Preview: {self._account_label(job.account_id)} ({job.theme_id})",
                            supports_streaming=True,
                            write_timeout=120,
                            read_timeout=120,
                        )
        await context.bot.send_message(
            chat_id=chat_id,
            text=response.text,
            reply_markup=_to_inline_markup(response),
        )
