"""Pure-Python interactive Telegram menu state machine and keyboard specifications."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path

from tiktok_workflow.agents.orchestrator import AgentOrchestrator, resolve_target_accounts
from tiktok_workflow.config import AccountsConfig
from tiktok_workflow.faceless import TRENDING_HOOK_FORMATS
from tiktok_workflow.learning import LearningEngine, parse_performance_text
from tiktok_workflow.models import (
    JobStatus,
    PublishTarget,
    SessionStep,
    TelegramSession,
    VideoJob,
    resolve_timezone,
    utc_now,
)
from tiktok_workflow.music import MusicLibrary, MusicTrack, format_track_label
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.themes import get_theme, list_themes_for_account


@dataclass(frozen=True, slots=True)
class MenuButton:
    """Platform-agnostic inline button descriptor."""

    text: str
    callback_data: str


@dataclass(slots=True)
class MenuResponse:
    """Menu reply rendered by the Telegram bot adapter."""

    text: str
    buttons: list[list[MenuButton]] = field(default_factory=list)
    jobs: list[VideoJob] = field(default_factory=list)
    should_send_previews: bool = False


def parse_schedule_choice(
    choice: str,
    *,
    now_utc: datetime | None = None,
    tz: tzinfo | None = None,
    preferred_hours: list[int] | None = None,
) -> datetime:
    """Resolve a quick-schedule menu key into a UTC datetime."""
    now = (now_utc or utc_now()).astimezone(timezone.utc)
    zone = tz or timezone.utc
    local_now = now.astimezone(zone)

    if choice in ("now", "draft", "direct"):
        return now
    if choice == "direct_4h":
        return now + timedelta(hours=4)
    if choice == "direct_8h":
        return now + timedelta(hours=8)
    if choice == "1h":
        return now + timedelta(hours=1)
    if choice == "today19":
        target = local_now.replace(hour=19, minute=0, second=0, microsecond=0)
        if target <= local_now + timedelta(minutes=5):
            target += timedelta(days=1)
        return target.astimezone(timezone.utc)
    if choice == "tom09":
        target = (local_now + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)
        return target.astimezone(timezone.utc)
    if choice == "auto":
        hours = sorted(set(preferred_hours or [11, 17]))
        candidates: list[datetime] = []
        for day_offset in (0, 1):
            base_day = local_now + timedelta(days=day_offset)
            for hr in hours:
                slot = base_day.replace(hour=hr, minute=0, second=0, microsecond=0)
                if slot >= local_now + timedelta(minutes=15):
                    candidates.append(slot)
        chosen = min(candidates) if candidates else local_now + timedelta(minutes=30)
        return chosen.astimezone(timezone.utc)

    raise ValueError(f"Unknown schedule choice: {choice!r}")


def parse_custom_datetime(
    text: str,
    *,
    tz: tzinfo | None = None,
    now_utc: datetime | None = None,
) -> datetime:
    """Parse user-entered schedule timestamps like '2026-12-06 18:30', '18:30', or 'in 2h'."""
    raw = text.strip()
    now = (now_utc or utc_now()).astimezone(timezone.utc)
    zone = tz or timezone.utc
    local_now = now.astimezone(zone)

    rel_match = re.fullmatch(r"in\s+(\d+)\s*([mh])", raw, flags=re.IGNORECASE)
    if rel_match:
        qty = int(rel_match.group(1))
        unit = rel_match.group(2).lower()
        delta = timedelta(minutes=qty) if unit == "m" else timedelta(hours=qty)
        return now + delta

    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            naive = datetime.strptime(raw, fmt)
            return naive.replace(tzinfo=zone).astimezone(timezone.utc)
        except ValueError:
            continue

    time_only = re.fullmatch(r"(\d{1,2}):(\d{2})", raw)
    if time_only:
        hour = int(time_only.group(1))
        minute = int(time_only.group(2))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError("Hour must be 0-23 and minute 0-59.")
        candidate = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= local_now:
            candidate += timedelta(days=1)
        return candidate.astimezone(timezone.utc)

    raise ValueError(
        "Unrecognized date/time. Try 'YYYY-MM-DD HH:MM' (e.g. 2026-12-06 18:30), "
        "'19:30', or 'in 2h'."
    )


def parse_caption_and_hashtags(text: str) -> tuple[str, list[str]]:
    """Split user-supplied post text into body caption and normalized #hashtags."""
    tags = re.findall(r"#\w+", text)
    seen: set[str] = set()
    clean_tags: list[str] = []
    for tag in tags:
        low = tag.lower()
        if low not in seen:
            seen.add(low)
            clean_tags.append(tag)

    body = re.sub(r"#\w+", "", text)
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return body, clean_tags


class MenuEngine:
    """Drives the interactive Telegram button workflow across accounts, themes, and schedules."""

    def __init__(
        self,
        *,
        storage: WorkflowStorage,
        accounts_config: AccountsConfig,
        orchestrator: AgentOrchestrator,
        timezone_name: str = "UTC",
        learning_engine: LearningEngine | None = None,
        music_library: MusicLibrary | None = None,
    ) -> None:
        self.storage = storage
        self.accounts_config = accounts_config
        self.orchestrator = orchestrator
        self.tz = resolve_timezone(timezone_name)
        self.learning_engine = learning_engine or LearningEngine(
            storage=storage,
            accounts_config=accounts_config,
        )
        self.music_library = music_library or MusicLibrary(storage.db_path.parent / "music")

    def start_video_session(
        self,
        *,
        chat_id: int,
        user_id: int,
        source_video_path: str | Path,
        video_duration_sec: float,
    ) -> tuple[TelegramSession, MenuResponse]:
        session_id = uuid.uuid4().hex[:10]
        session = TelegramSession(
            session_id=session_id,
            chat_id=chat_id,
            user_id=user_id,
            source_video_path=str(source_video_path),
            video_duration_sec=float(video_duration_sec),
            state=SessionStep.SELECT_ACCOUNT,
        )
        self.storage.save_session(session)
        return session, self._account_picker_menu(session)

    def start_faceless_session(
        self,
        *,
        chat_id: int,
        user_id: int,
        topic: str | None = None,
        account_id: str = "face_b",
    ) -> tuple[TelegramSession, MenuResponse]:
        """Start a Quantum Carrot faceless narrated clip creation session."""
        session_id = uuid.uuid4().hex[:10]
        cleaned_topic = (topic or "").strip() or None
        if cleaned_topic:
            session = TelegramSession(
                session_id=session_id,
                chat_id=chat_id,
                user_id=user_id,
                source_video_path="",
                video_duration_sec=0.0,
                target_selection=account_id,
                state=SessionStep.SELECT_THEME,
                session_mode="faceless",
                faceless_topic=cleaned_topic,
                faceless_hook_style="trending_auto",
            )
            self.storage.save_session(session)
            return session, self._theme_picker_menu(session)

        session = TelegramSession(
            session_id=session_id,
            chat_id=chat_id,
            user_id=user_id,
            source_video_path="",
            video_duration_sec=0.0,
            target_selection=account_id,
            state=SessionStep.SELECT_FACELESS_STYLE,
            session_mode="faceless",
        )
        self.storage.save_session(session)
        return session, self._faceless_style_picker_menu(session)

    def _faceless_style_picker_menu(self, session: TelegramSession) -> MenuResponse:
        sid = session.session_id
        profile = self.accounts_config.get(session.target_selection or "face_b")
        rows = [
            [MenuButton(fmt.label, f"fls:{sid}:{fmt.style_id}")]
            for fmt in TRENDING_HOOK_FORMATS.values()
        ]
        rows.append([MenuButton("✍️ Custom Topic / Script Idea", f"fls:{sid}:custom")])
        return MenuResponse(
            text=(
                f"{profile.display_name} — Faceless Narrated Clip Studio\n\n"
                "Gemini will write a viral TikTok script using trending hook patterns, "
                "generate custom 9:16 visuals with smooth camera motion, and record a voiceover.\n\n"
                "Choose a trending viral hook format or enter your own topic:"
            ),
            buttons=rows,
        )

    def _account_picker_menu(self, session: TelegramSession) -> MenuResponse:
        sid = session.session_id
        a_label = self.accounts_config.get("face_a").short_label
        b_label = self.accounts_config.get("face_b").short_label
        c_label = self.accounts_config.get("account_c").short_label
        return MenuResponse(
            text=(
                f"Video received ({session.video_duration_sec:.1f}s).\n"
                "Which TikTok account(s) should edit and schedule this clip?"
            ),
            buttons=[
                [MenuButton("All 3 Accounts", f"acct:{sid}:all_accounts")],
                [MenuButton(f"Both ({a_label} & {c_label})", f"acct:{sid}:both_faces")],
                [
                    MenuButton(a_label, f"acct:{sid}:face_a"),
                    MenuButton(c_label, f"acct:{sid}:account_c"),
                ],
                [MenuButton(f"{b_label} (Unlimited Creative)", f"acct:{sid}:face_b")],
            ],
        )

    def _theme_picker_menu(self, session: TelegramSession) -> MenuResponse:
        sid = session.session_id
        account_ids = resolve_target_accounts(session.target_selection)
        if len(account_ids) == 1:
            profile = self.accounts_config.get(account_ids[0])
            themes = list_themes_for_account(profile)
            if profile.creative_mode:
                rows: list[list[MenuButton]] = [
                    [MenuButton("AI Unlimited Creative Director (Recommended)", f"theme:{sid}:auto")]
                ]
                for idx in range(0, len(themes), 2):
                    rows.append(
                        [
                            MenuButton(p.name, f"theme:{sid}:{p.theme_id}")
                            for p in themes[idx : idx + 2]
                        ]
                    )
                    prompt = (
                        f"Selected: {profile.display_name} (Unrestricted Creative Mode)\n"
                        "Let the AI creative director choose the best look & FX automatically, or pick a theme:"
                    )
                if session.session_mode == "faceless":
                    if session.faceless_topic:
                        detail = f"Topic: {session.faceless_topic}"
                    else:
                        fmt = TRENDING_HOOK_FORMATS.get(session.faceless_hook_style or "trending_auto")
                        detail = f"Hook style: {fmt.label if fmt else 'Trending TikTok Auto-Pick'}"
                    prompt = (
                        f"{profile.display_name} — Faceless Narrated Clip\n"
                        f"{detail}\n\n"
                        "Let the AI creative director pick the visual theme & FX, or choose one:"
                    )
            else:
                rows = [
                    [MenuButton("AI Auto-Pick Theme (Recommended)", f"theme:{sid}:auto")]
                ]
                for preset in themes:
                    rows.append([MenuButton(f"{preset.name} — {preset.description[:32]}", f"theme:{sid}:{preset.theme_id}")])
                prompt = (
                    f"Selected: {profile.display_name}\n"
                    "Pick a visual theme or let the AI agent choose automatically:"
                )
        elif len(account_ids) == 3:
            profile_a = self.accounts_config.get(account_ids[0])
            profile_c = self.accounts_config.get(account_ids[1])
            profile_b = self.accounts_config.get(account_ids[2])
            rows = [
                [MenuButton("AI Auto-Pick All 3 (Recommended)", f"theme:{sid}:auto")]
            ]
            for preset in list_themes_for_account(profile_a):
                rows.append(
                    [
                        MenuButton(
                            f"{profile_a.short_label}: {preset.name} (others auto)",
                            f"theme:{sid}:{preset.theme_id}",
                        )
                    ]
                )
            prompt = (
                f"Selected: All 3 Accounts ({profile_a.short_label}, {profile_c.short_label} & {profile_b.short_label})\n"
                f"Pick a theme preference for {profile_a.short_label} or let all 3 agents choose automatically "
                f"({profile_b.short_label} runs in Unlimited Creative Mode):"
            )
        else:
            rows = [
                [MenuButton("AI Auto-Pick Theme (Recommended)", f"theme:{sid}:auto")]
            ]
            profile_a = self.accounts_config.get(account_ids[0])
            profile_b = self.accounts_config.get(account_ids[1])
            for preset in list_themes_for_account(profile_a):
                rows.append(
                    [
                        MenuButton(
                            f"{profile_a.short_label}: {preset.name} ({profile_b.short_label} auto-diff)",
                            f"theme:{sid}:{preset.theme_id}",
                        )
                    ]
                )
            prompt = (
                f"Selected: Both ({profile_a.short_label} & {profile_b.short_label})\n"
                "Pick a theme preference or let each agent pick distinct themes automatically:"
            )
        return MenuResponse(text=prompt, buttons=rows)

    def _music_picker_menu(
        self,
        session: TelegramSession,
        *,
        note: str | None = None,
    ) -> MenuResponse:
        sid = session.session_id
        tracks = self.music_library.list_tracks()[:8]
        rows: list[list[MenuButton]] = [
            [MenuButton("No Music (Original Audio / TikTok Drafts)", f"mus:{sid}:none")],
            [MenuButton("Upload Audio Track (MP3 / Audio)", f"mus:{sid}:upload")],
        ]
        for track in tracks:
            rows.append([MenuButton(f"🎵 {track.name[:36]}", f"mus:{sid}:{track.track_id}")])

        if tracks:
            body = (
                "Background Music (Optional):\n"
                "Pick a saved track or upload a new audio file.\n"
                "Selected music blends softly under your voice while highlighting vocals "
                "and muffling background noise."
            )
        else:
            body = (
                "Background Music (Optional):\n"
                "No saved tracks in your library yet.\n"
                "Upload an MP3/audio file to save & blend softly under your voice "
                "(vocals boosted, background noise muffled), or choose No Music to pick "
                "a trending sound in TikTok Drafts."
            )
        text = f"{note}\n\n{body}" if note else body
        return MenuResponse(text=text, buttons=rows)

    def _schedule_picker_menu(
        self,
        session: TelegramSession,
        *,
        header_note: str | None = None,
    ) -> MenuResponse:
        sid = session.session_id
        prefix = f"{header_note}\n\n" if header_note else ""
        return MenuResponse(
            text=(
                f"{prefix}"
                "Where and when should this be posted?\n"
                "(Now options upload straight away across your selected accounts; "
                "4h / 8h post directly to your account.)"
            ),
            buttons=[
                [MenuButton("📥 Send to Drafts Now", f"sched:{sid}:draft")],
                [MenuButton("🚀 Post to Account Now", f"sched:{sid}:direct")],
                [
                    MenuButton("⏰ Post to Account in 4h", f"sched:{sid}:direct_4h"),
                    MenuButton("⏰ Post to Account in 8h", f"sched:{sid}:direct_8h"),
                ],
            ],
        )

    def _review_menu(
        self,
        session: TelegramSession,
        jobs: list[VideoJob],
        *,
        send_previews: bool = True,
        header: str = "AI Edits Ready for Review:",
    ) -> MenuResponse:
        sid = session.session_id
        lines = [f"{header}\n"]
        now_utc = utc_now()
        for job in jobs:
            profile = self.accounts_config.get(job.account_id)
            theme_name = get_theme(job.theme_id).name
            music_label = format_track_label(job.music_path)
            target_label = (
                "🚀 Direct Post to Account"
                if job.publish_target == PublishTarget.DIRECT
                else "📥 TikTok Drafts / Inbox"
            )
            local_dt = datetime.fromisoformat(job.scheduled_at).astimezone(self.tz)
            time_label = (
                "Straight away (on approve)"
                if local_dt <= now_utc + timedelta(minutes=2)
                else local_dt.strftime("%Y-%m-%d %H:%M %Z")
            )
            lines.append(
                f"• {profile.short_label} [{theme_name}]\n"
                f"  Target: {target_label}\n"
                f"  Music: {music_label}\n"
                f"  Time: {time_label}\n"
                f"  Caption: {job.caption}\n"
                f"  Hashtags: {' '.join(job.hashtags)}\n"
            )
        return MenuResponse(
            text="\n".join(lines).strip(),
            buttons=[
                [MenuButton("Approve & Post", f"rev:{sid}:approve")],
                [
                    MenuButton("👍 Great Edit", f"rev:{sid}:rate_up"),
                    MenuButton("👎 Teach / Note", f"rev:{sid}:rate_down"),
                ],
                [
                    MenuButton("Edit Caption/Hashtags", f"rev:{sid}:edit_cap"),
                    MenuButton("Change Theme & Re-render", f"rev:{sid}:retheme"),
                ],
                [
                    MenuButton("Change Music & Re-render", f"rev:{sid}:remusic"),
                    MenuButton("Reschedule", f"rev:{sid}:resched"),
                ],
                [MenuButton("Cancel", f"rev:{sid}:cancel")],
            ],
            jobs=jobs,
            should_send_previews=send_previews,
        )

    def build_perf_picker_menu(self, chat_id: int) -> MenuResponse:
        recent = self.storage.list_recent_jobs(chat_id=chat_id, limit=8)
        eligible = [
            j
            for j in recent
            if j.status in (JobStatus.SENT_TO_INBOX, JobStatus.PUBLISHED, JobStatus.APPROVED)
        ]
        if not eligible:
            return MenuResponse(text="No posted or scheduled videos found yet. Send a video first!")
        rows: list[list[MenuButton]] = []
        for job in eligible:
            label = self.accounts_config.get(job.account_id).short_label
            snippet = job.caption.strip()[:22] or job.theme_id
            rows.append([MenuButton(f"{label} ({job.theme_id}): {snippet}", f"perf:{job.job_id}")])
        return MenuResponse(
            text=(
                "Which post do you want to log TikTok performance metrics for?\n"
                "(After picking, reply with stats or send a TikTok Analytics screenshot.)"
            ),
            buttons=rows,
        )

    async def _start_perf_input_for_job(self, job_id: str) -> MenuResponse:
        job = self.storage.get_job(job_id)
        if job is None:
            return MenuResponse(text="Job not found.")
        sess = TelegramSession(
            session_id=uuid.uuid4().hex[:10],
            chat_id=job.chat_id,
            user_id=job.user_id,
            source_video_path=job.source_video_path,
            video_duration_sec=30.0,
            state=SessionStep.AWAITING_PERF_INPUT,
            editing_job_id=job.job_id,
        )
        self.storage.save_session(sess)
        label = self.accounts_config.get(job.account_id).short_label
        return MenuResponse(
            text=(
                f"Logging analytics for {label} [{job.theme_id}]:\n"
                "Reply with stats (e.g. `views 12.5k likes 840 comments 35 shares 60 watch 14.2s completion 41%`) "
                "OR send a TikTok Analytics screenshot photo right here."
            )
        )

    async def handle_analytics_screenshot(self, chat_id: int, image_path: Path) -> MenuResponse:
        """Read a TikTok Analytics screenshot, attach stats to the target job, and refresh playbook."""
        latest = self.storage.get_latest_session_for_chat(chat_id)
        target_job: VideoJob | None = None
        if latest and latest.state == SessionStep.AWAITING_PERF_INPUT and latest.editing_job_id:
            target_job = self.storage.get_job(latest.editing_job_id)

        if target_job is None:
            recent = self.storage.list_recent_jobs(chat_id=chat_id, limit=10)
            for candidate in recent:
                if candidate.status in (
                    JobStatus.SENT_TO_INBOX,
                    JobStatus.PUBLISHED,
                    JobStatus.APPROVED,
                ):
                    target_job = candidate
                    break

        if target_job is None:
            return MenuResponse(
                text="No scheduled or posted video found yet. Send a video first before logging analytics."
            )

        extracted = await self.learning_engine.extract_metrics_from_screenshot(image_path)
        rec = await self.learning_engine.record_metrics(
            job_id=target_job.job_id,
            account_id=target_job.account_id,
            views=extracted["views"],
            likes=extracted["likes"],
            comments=extracted["comments"],
            shares=extracted["shares"],
            avg_watch_sec=extracted.get("avg_watch_sec"),
            completion_rate_pct=extracted.get("completion_rate_pct"),
            source="screenshot",
            notes=extracted.get("notes", ""),
            use_ai_reflection=bool(self.learning_engine.api_key),
        )
        if latest and latest.state == SessionStep.AWAITING_PERF_INPUT:
            latest.editing_job_id = None
            latest.state = SessionStep.COMPLETED
            self.storage.save_session(latest)

        label = self.accounts_config.get(target_job.account_id).short_label
        comp = f" | Completion: {rec.completion_rate_pct:.1f}%" if rec.completion_rate_pct is not None else ""
        watch = f" | Avg Watch: {rec.avg_watch_sec:.1f}s" if rec.avg_watch_sec is not None else ""
        note_line = f"\nTakeaway: {rec.notes}" if rec.notes else ""
        return MenuResponse(
            text=(
                f"Logged screenshot analytics for {label} [{target_job.theme_id}]!\n"
                f"Views: {rec.views:,} | Likes: {rec.likes:,} | Comments: {rec.comments:,} | Shares: {rec.shares:,}"
                f"{watch}{comp}{note_line}\n\n"
                "Playbook updated for future edits! Run /brain to inspect."
            )
        )

    async def handle_callback(
        self,
        callback_data: str,
        *,
        render: bool = True,
        now_utc: datetime | None = None,
    ) -> MenuResponse:
        parts = callback_data.split(":")
        if len(parts) >= 2 and parts[0] == "perf":
            return await self._start_perf_input_for_job(parts[1])
        if len(parts) < 3:
            return MenuResponse(text="Invalid menu action.")

        action, sid = parts[0], parts[1]
        session = self.storage.get_session(sid)
        if session is None:
            return MenuResponse(text="This menu session expired. Send a new video to start again.")

        if action == "acct":
            target = parts[2]
            resolve_target_accounts(target)  # validates selection
            session.target_selection = target
            session.state = SessionStep.SELECT_THEME
            self.storage.save_session(session)
            return self._theme_picker_menu(session)

        if action == "fls":
            style = parts[2]
            if style == "custom":
                session.state = SessionStep.AWAITING_FACELESS_TOPIC
                self.storage.save_session(session)
                return MenuResponse(
                    text=(
                        "Send your topic or rough script idea for Quantum Carrot "
                        "(e.g. 'why most creators burn out after 30 days' or 'a weird historical coincidence'):"
                    )
                )
            if style not in TRENDING_HOOK_FORMATS:
                return MenuResponse(text="Unknown faceless hook style.")
            session.faceless_hook_style = style
            session.faceless_topic = None
            session.state = SessionStep.SELECT_THEME
            self.storage.save_session(session)
            return self._theme_picker_menu(session)

        if action == "theme":
            theme_choice = parts[2]
            session.selected_theme_override = None if theme_choice == "auto" else theme_choice
            session.state = SessionStep.SELECT_MUSIC
            self.storage.save_session(session)
            return self._music_picker_menu(session)

        if action == "mus":
            choice = parts[2]
            if choice == "none":
                session.selected_music_path = None
                session.state = SessionStep.SELECT_SCHEDULE
                self.storage.save_session(session)
                return self._schedule_picker_menu(session)
            if choice == "upload":
                session.state = SessionStep.AWAITING_MUSIC_UPLOAD
                self.storage.save_session(session)
                return MenuResponse(
                    text=(
                        "Send an audio file (MP3, M4A, WAV, OGG, or Voice) right here.\n"
                        "It will be saved to your reusable music library and mixed softly "
                        "under your video with vocal boost & noise reduction."
                    ),
                    buttons=[[MenuButton("Skip / No Music", f"mus:{sid}:none")]],
                )
            track = self.music_library.get_track(choice)
            if track is None:
                return self._music_picker_menu(
                    session,
                    note="That track was no longer found in the library. Please pick another:",
                )
            session.selected_music_path = str(track.path)
            session.state = SessionStep.SELECT_SCHEDULE
            self.storage.save_session(session)
            return self._schedule_picker_menu(
                session,
                header_note=f"Music selected: {track.name}",
            )

        if action == "sched":
            choice = parts[2]
            if choice == "custom":
                session.state = SessionStep.AWAITING_CUSTOM_TIME
                self.storage.save_session(session)
                return MenuResponse(
                    text=(
                        "Reply with your desired date & time (e.g. `2026-12-06 18:30`, "
                        "`19:30`, or `in 2h`)."
                    )
                )

            session.publish_target = (
                PublishTarget.DIRECT
                if choice in ("direct", "direct_4h", "direct_8h")
                else PublishTarget.DRAFT
            )
            target_accounts = resolve_target_accounts(session.target_selection)
            primary_profile = self.accounts_config.get(target_accounts[0])
            sched_dt = parse_schedule_choice(
                choice,
                now_utc=now_utc,
                tz=self.tz,
                preferred_hours=primary_profile.preferred_post_hours,
            )
            session.scheduled_at_iso = sched_dt.isoformat()
            stagger = choice not in ("draft", "direct", "direct_4h", "direct_8h", "now")
            return await self._process_and_present_review(session, render=render, stagger=stagger)

        if action == "rev":
            sub = parts[2]
            jobs = self._load_session_jobs(session)
            use_ai = bool(self.learning_engine.api_key)
            if sub == "approve":
                for job in jobs:
                    self.storage.update_job_status(job.job_id, JobStatus.APPROVED)
                    await self.learning_engine.record_feedback(
                        job_id=job.job_id,
                        account_id=job.account_id,
                        signal_type="approved",
                        rating=1,
                        theme_id=job.theme_id,
                        use_ai_reflection=use_ai,
                    )
                session.state = SessionStep.COMPLETED
                self.storage.save_session(session)
                updated_jobs = self._load_session_jobs(session)
                now_check = utc_now()
                summary_lines: list[str] = []
                for j in updated_jobs:
                    dest = (
                        "Direct Post to Account"
                        if j.publish_target == PublishTarget.DIRECT
                        else "TikTok Drafts"
                    )
                    j_dt = datetime.fromisoformat(j.scheduled_at)
                    when = (
                        "Straight away"
                        if j_dt <= now_check + timedelta(minutes=2)
                        else j_dt.astimezone(self.tz).strftime("%Y-%m-%d %H:%M %Z")
                    )
                    summary_lines.append(
                        f"• {self.accounts_config.get(j.account_id).short_label}: {dest} ({when})"
                    )
                return MenuResponse(
                    text=(
                        "Approved & Scheduled! Dispatch status:\n" + "\n".join(summary_lines)
                    ),
                    jobs=updated_jobs,
                )

            if sub == "cancel":
                for job in jobs:
                    self.storage.update_job_status(job.job_id, JobStatus.CANCELLED)
                    await self.learning_engine.record_feedback(
                        job_id=job.job_id,
                        account_id=job.account_id,
                        signal_type="cancelled",
                        rating=-1,
                        theme_id=job.theme_id,
                        use_ai_reflection=False,
                    )
                session.state = SessionStep.COMPLETED
                self.storage.save_session(session)
                return MenuResponse(text="Cancelled. No drafts were scheduled.")

            if sub == "rate_up":
                for job in jobs:
                    await self.learning_engine.record_feedback(
                        job_id=job.job_id,
                        account_id=job.account_id,
                        signal_type="rated_up",
                        rating=1,
                        theme_id=job.theme_id,
                        use_ai_reflection=use_ai,
                    )
                return self._review_menu(
                    session,
                    jobs,
                    send_previews=False,
                    header="Saved 👍 feedback — agents updated their playbook!",
                )

            if sub == "rate_down":
                if len(jobs) == 1:
                    session.editing_job_id = jobs[0].job_id
                    session.state = SessionStep.AWAITING_FEEDBACK_NOTE
                    self.storage.save_session(session)
                    label = self.accounts_config.get(jobs[0].account_id).short_label
                    return MenuResponse(
                        text=(
                            f"Tell {label} what to improve next time "
                            "(e.g. 'tighter jump cuts, less zoom, punchier hook'):"
                        )
                    )
                rows = [
                    [MenuButton(self.accounts_config.get(j.account_id).short_label, f"jobfb:{sid}:{j.job_id}")]
                    for j in jobs
                ]
                rows.append([MenuButton("All accounts in this batch", f"jobfb:{sid}:all")])
                return MenuResponse(
                    text="Which account do you want to leave improvement feedback for?",
                    buttons=rows,
                )

            if sub == "edit_cap":
                if len(jobs) == 1:
                    session.editing_job_id = jobs[0].job_id
                    session.state = SessionStep.AWAITING_CAPTION_EDIT
                    self.storage.save_session(session)
                    return MenuResponse(
                        text=(
                            f"Send the new caption and #hashtags for "
                            f"{self.accounts_config.get(jobs[0].account_id).short_label}:"
                        )
                    )
                return MenuResponse(
                    text="Which account's caption & hashtags do you want to edit?",
                    buttons=[
                        [MenuButton(self.accounts_config.get(j.account_id).short_label, f"jobcap:{sid}:{j.job_id}")]
                        for j in jobs
                    ],
                )

            if sub == "retheme":
                if len(jobs) == 1:
                    return self._theme_options_for_job(session, jobs[0])
                return MenuResponse(
                    text="Which account's visual theme do you want to change and re-render?",
                    buttons=[
                        [MenuButton(self.accounts_config.get(j.account_id).short_label, f"jobthm:{sid}:{j.job_id}")]
                        for j in jobs
                    ],
                )

            if sub == "remusic":
                if len(jobs) == 1:
                    return self._music_options_for_job(session, jobs[0].job_id)
                rows = [
                    [MenuButton(self.accounts_config.get(j.account_id).short_label, f"jobmus:{sid}:{j.job_id}")]
                    for j in jobs
                ]
                rows.append([MenuButton("All accounts in this batch", f"jobmus:{sid}:all")])
                return MenuResponse(
                    text="Which account's background music do you want to change and re-render?",
                    buttons=rows,
                )

            if sub == "resched":
                if len(jobs) == 1:
                    session.editing_job_id = jobs[0].job_id
                    session.state = SessionStep.AWAITING_RESCHEDULE_TIME
                    self.storage.save_session(session)
                    return MenuResponse(
                        text=(
                            f"Send the new schedule time for "
                            f"{self.accounts_config.get(jobs[0].account_id).short_label} "
                            "(e.g. `2026-12-06 18:30`, `19:30`, or `in 3h`):"
                        )
                    )
                return MenuResponse(
                    text="Which account do you want to reschedule?",
                    buttons=[
                        [MenuButton(self.accounts_config.get(j.account_id).short_label, f"jobsch:{sid}:{j.job_id}")]
                        for j in jobs
                    ],
                )

        if action == "jobfb":
            target = parts[2]
            session.editing_job_id = target
            session.state = SessionStep.AWAITING_FEEDBACK_NOTE
            self.storage.save_session(session)
            if target == "all":
                label = "all accounts in this batch"
            else:
                job = self.storage.get_job(target)
                label = self.accounts_config.get(job.account_id).short_label if job else target
            return MenuResponse(
                text=f"Send your improvement note for {label} (e.g. 'shorter hook, tighter cuts'):"
            )

        if action == "jobcap":
            job_id = parts[2]
            session.editing_job_id = job_id
            session.state = SessionStep.AWAITING_CAPTION_EDIT
            self.storage.save_session(session)
            job = self.storage.get_job(job_id)
            label = self.accounts_config.get(job.account_id).short_label if job else job_id
            return MenuResponse(text=f"Send the new caption and #hashtags for {label}:")

        if action == "jobsch":
            job_id = parts[2]
            session.editing_job_id = job_id
            session.state = SessionStep.AWAITING_RESCHEDULE_TIME
            self.storage.save_session(session)
            job = self.storage.get_job(job_id)
            label = self.accounts_config.get(job.account_id).short_label if job else job_id
            return MenuResponse(text=f"Send the new schedule time for {label}:")

        if action == "jobthm":
            job_id = parts[2]
            job = self.storage.get_job(job_id)
            if job is None:
                return MenuResponse(text="Job not found.")
            return self._theme_options_for_job(session, job)

        if action == "setthm" and len(parts) >= 4:
            job_id, new_theme_id = parts[2], parts[3]
            job = self.storage.get_job(job_id)
            if job is None:
                return MenuResponse(text="Job not found.")
            old_theme = job.theme_id
            await self.orchestrator.rerender_job_with_theme(job, new_theme_id, render=render)
            await self.learning_engine.record_feedback(
                job_id=job.job_id,
                account_id=job.account_id,
                signal_type="theme_changed",
                rating=0,
                before_value=old_theme,
                after_value=new_theme_id,
                theme_id=new_theme_id,
                use_ai_reflection=bool(self.learning_engine.api_key),
            )
            session.state = SessionStep.REVIEW
            self.storage.save_session(session)
            return self._review_menu(session, self._load_session_jobs(session))

        if action == "jobmus":
            target = parts[2]
            if target != "all" and self.storage.get_job(target) is None:
                return MenuResponse(text="Job not found.")
            return self._music_options_for_job(session, target)

        if action == "setmus" and len(parts) >= 4:
            target, choice = parts[2], parts[3]
            if choice == "back":
                session.editing_job_id = None
                session.state = SessionStep.REVIEW
                self.storage.save_session(session)
                return self._review_menu(
                    session,
                    self._load_session_jobs(session),
                    send_previews=False,
                )

            jobs = self._load_session_jobs(session)
            target_jobs = (
                jobs
                if target == "all"
                else [j for j in [self.storage.get_job(target)] if j is not None]
            )
            if not target_jobs:
                return MenuResponse(text="Job not found.")

            if choice == "upload":
                session.editing_job_id = target
                session.state = SessionStep.AWAITING_JOB_MUSIC_UPLOAD
                self.storage.save_session(session)
                return MenuResponse(
                    text=(
                        "Send the new audio file (MP3, M4A, WAV, OGG, or Voice) right here.\n"
                        "It will be saved to your music library and re-rendered with vocal boost "
                        "& background noise reduction."
                    ),
                    buttons=[[MenuButton("Back to Review", f"setmus:{sid}:{target}:back")]],
                )

            if choice == "none":
                new_music_path: str | None = None
                header = "Removed background music (reverted to original audio):"
            else:
                track = self.music_library.get_track(choice)
                if track is None:
                    return MenuResponse(text="Track not found in library.")
                new_music_path = str(track.path)
                header = f"Updated music to '{track.name}' (vocal boost + noise reduction):"

            for j in target_jobs:
                await self.orchestrator.rerender_job_with_music(
                    j,
                    new_music_path,
                    render=render,
                )

            session.editing_job_id = None
            session.state = SessionStep.REVIEW
            self.storage.save_session(session)
            return self._review_menu(
                session,
                self._load_session_jobs(session),
                send_previews=True,
                header=header,
            )

        return MenuResponse(text="Unsupported menu action.")

    def _music_options_for_job(self, session: TelegramSession, target_job_id: str) -> MenuResponse:
        sid = session.session_id
        if target_job_id == "all":
            label = "all accounts in this batch"
        else:
            job = self.storage.get_job(target_job_id)
            label = self.accounts_config.get(job.account_id).short_label if job else target_job_id
        tracks = self.music_library.list_tracks()[:8]
        rows: list[list[MenuButton]] = [
            [MenuButton("No Music (Remove Music)", f"setmus:{sid}:{target_job_id}:none")],
            [MenuButton("Upload New Audio Track", f"setmus:{sid}:{target_job_id}:upload")],
        ]
        for track in tracks:
            rows.append(
                [MenuButton(f"🎵 {track.name[:36]}", f"setmus:{sid}:{target_job_id}:{track.track_id}")]
            )
        rows.append([MenuButton("Back to Review", f"setmus:{sid}:{target_job_id}:back")])
        return MenuResponse(
            text=(
                f"Pick background music for {label} (will re-render video with vocal boost "
                "& background noise reduction):"
            ),
            buttons=rows,
        )

    async def handle_music_upload(
        self,
        *,
        chat_id: int,
        track: MusicTrack,
        render: bool = True,
    ) -> MenuResponse:
        """Handle an uploaded audio file during setup, review re-render, or standalone library save."""
        session = self.storage.get_latest_session_for_chat(chat_id)
        if session is not None and session.state == SessionStep.AWAITING_MUSIC_UPLOAD:
            session.selected_music_path = str(track.path)
            session.state = SessionStep.SELECT_SCHEDULE
            self.storage.save_session(session)
            return self._schedule_picker_menu(
                session,
                header_note=f"Saved & selected music: {track.name}",
            )

        if (
            session is not None
            and session.state == SessionStep.AWAITING_JOB_MUSIC_UPLOAD
            and session.editing_job_id
        ):
            jobs = self._load_session_jobs(session)
            target_jobs = (
                jobs
                if session.editing_job_id == "all"
                else [j for j in [self.storage.get_job(session.editing_job_id)] if j is not None]
            )
            if not target_jobs:
                return MenuResponse(text="Job not found.")
            for j in target_jobs:
                await self.orchestrator.rerender_job_with_music(
                    j,
                    str(track.path),
                    render=render,
                )
            session.editing_job_id = None
            session.state = SessionStep.REVIEW
            self.storage.save_session(session)
            return self._review_menu(
                session,
                self._load_session_jobs(session),
                send_previews=True,
                header=f"Updated music to '{track.name}' (vocal boost + noise reduction):",
            )

        return MenuResponse(
            text=(
                f"Saved '{track.name}' to your music library! "
                "It will appear in the Music menu on your next video."
            )
        )

    def build_music_library_summary(self) -> str:
        """Format the saved background music library for the /music Telegram command."""
        tracks = self.music_library.list_tracks()
        if not tracks:
            return (
                "Saved Music Library is empty.\n\n"
                "Send any MP3, M4A, WAV, or audio file in chat at any time to save it here."
            )
        lines = ["Saved Music Library:\n"]
        for idx, track in enumerate(tracks, start=1):
            lines.append(f"{idx}. {track.name} ({track.filename})")
        lines.append("\nSend another audio file any time to add it to your library.")
        return "\n".join(lines)

    def _theme_options_for_job(self, session: TelegramSession, job: VideoJob) -> MenuResponse:
        sid = session.session_id
        profile = self.accounts_config.get(job.account_id)
        rows = [
            [
                MenuButton(
                    preset.name,
                    f"setthm:{sid}:{job.job_id}:{preset.theme_id}",
                )
            ]
            for preset in list_themes_for_account(profile)
        ]
        return MenuResponse(
            text=f"Pick a new theme for {profile.short_label} (will re-render video):",
            buttons=rows,
        )

    async def handle_text_input(
        self,
        *,
        chat_id: int,
        text: str,
        render: bool = True,
        now_utc: datetime | None = None,
    ) -> MenuResponse | None:
        """Handle text replies when a session expects custom time, caption edit, note, or stats."""
        session = self.storage.get_latest_session_for_chat(chat_id)
        if session is None:
            return None

        if session.state == SessionStep.AWAITING_FACELESS_TOPIC:
            topic_text = text.strip()
            if not topic_text:
                return MenuResponse(text="Send a topic or short idea for the faceless clip.")
            session.faceless_topic = topic_text
            session.faceless_hook_style = "trending_auto"
            session.state = SessionStep.SELECT_THEME
            self.storage.save_session(session)
            return self._theme_picker_menu(session)

        if session.state == SessionStep.AWAITING_CUSTOM_TIME:
            try:
                dt = parse_custom_datetime(text, tz=self.tz, now_utc=now_utc)
            except ValueError as exc:
                return MenuResponse(text=str(exc))
            session.scheduled_at_iso = dt.isoformat()
            return await self._process_and_present_review(session, render=render)

        if session.state == SessionStep.AWAITING_CAPTION_EDIT and session.editing_job_id:
            job = self.storage.get_job(session.editing_job_id)
            if job is None:
                return MenuResponse(text="Job not found.")
            before_copy = job.full_caption()
            caption, tags = parse_caption_and_hashtags(text)
            if caption:
                job.caption = caption
            if tags:
                job.hashtags = tags
            self.storage.save_job(job)
            await self.learning_engine.record_feedback(
                job_id=job.job_id,
                account_id=job.account_id,
                signal_type="caption_edited",
                rating=0,
                before_value=before_copy,
                after_value=job.full_caption(),
                theme_id=job.theme_id,
                use_ai_reflection=bool(self.learning_engine.api_key),
            )
            session.editing_job_id = None
            session.state = SessionStep.REVIEW
            self.storage.save_session(session)
            return self._review_menu(session, self._load_session_jobs(session))

        if session.state == SessionStep.AWAITING_RESCHEDULE_TIME and session.editing_job_id:
            job = self.storage.get_job(session.editing_job_id)
            if job is None:
                return MenuResponse(text="Job not found.")
            try:
                dt = parse_custom_datetime(text, tz=self.tz, now_utc=now_utc)
            except ValueError as exc:
                return MenuResponse(text=str(exc))
            job.scheduled_at = dt.isoformat()
            self.storage.save_job(job)
            session.editing_job_id = None
            session.state = SessionStep.REVIEW
            self.storage.save_session(session)
            return self._review_menu(session, self._load_session_jobs(session))

        if session.state == SessionStep.AWAITING_FEEDBACK_NOTE and session.editing_job_id:
            note_text = text.strip()
            if not note_text:
                return MenuResponse(
                    text="Send a short note describing what to improve (e.g. 'shorter hook, tighter cuts')."
                )
            jobs = self._load_session_jobs(session)
            target_jobs = (
                jobs
                if session.editing_job_id == "all"
                else [j for j in [self.storage.get_job(session.editing_job_id)] if j is not None]
            )
            if not target_jobs:
                return MenuResponse(text="Job not found.")
            use_ai = bool(self.learning_engine.api_key)
            for j in target_jobs:
                await self.learning_engine.record_feedback(
                    job_id=j.job_id,
                    account_id=j.account_id,
                    signal_type="note",
                    rating=-1,
                    note=note_text,
                    theme_id=j.theme_id,
                    use_ai_reflection=use_ai,
                )
            session.editing_job_id = None
            session.state = SessionStep.REVIEW
            self.storage.save_session(session)
            return self._review_menu(
                session,
                self._load_session_jobs(session),
                send_previews=False,
                header="Saved your note! Agents updated their playbook:",
            )

        if session.state == SessionStep.AWAITING_PERF_INPUT and session.editing_job_id:
            job = self.storage.get_job(session.editing_job_id)
            if job is None:
                return MenuResponse(text="Job not found.")
            try:
                metrics = parse_performance_text(text)
            except ValueError as exc:
                return MenuResponse(text=str(exc))
            rec = await self.learning_engine.record_metrics(
                job_id=job.job_id,
                account_id=job.account_id,
                views=metrics["views"],
                likes=metrics["likes"],
                comments=metrics["comments"],
                shares=metrics["shares"],
                avg_watch_sec=metrics["avg_watch_sec"],
                completion_rate_pct=metrics["completion_rate_pct"],
                source="manual",
                use_ai_reflection=bool(self.learning_engine.api_key),
            )
            session.editing_job_id = None
            session.state = SessionStep.COMPLETED
            self.storage.save_session(session)
            label = self.accounts_config.get(job.account_id).short_label
            comp = (
                f" | Completion: {rec.completion_rate_pct:.1f}%"
                if rec.completion_rate_pct is not None
                else ""
            )
            watch = f" | Avg Watch: {rec.avg_watch_sec:.1f}s" if rec.avg_watch_sec is not None else ""
            return MenuResponse(
                text=(
                    f"Logged analytics for {label} [{job.theme_id}]!\n"
                    f"Views: {rec.views:,} | Likes: {rec.likes:,} | Comments: {rec.comments:,} | Shares: {rec.shares:,}"
                    f"{watch}{comp}\n\n"
                    "Playbook updated for future edits! Run /brain to inspect."
                )
            )

        return None

    async def _process_and_present_review(
        self,
        session: TelegramSession,
        *,
        render: bool,
        stagger: bool = True,
    ) -> MenuResponse:
        session.state = SessionStep.PROCESSING
        self.storage.save_session(session)

        if session.session_mode == "faceless":
            job = await self.orchestrator.create_and_render_faceless_job(
                batch_id=session.session_id,
                chat_id=session.chat_id,
                user_id=session.user_id,
                account_id=session.target_selection or "face_b",
                hook_style=session.faceless_hook_style or "trending_auto",
                topic=session.faceless_topic,
                base_scheduled_at=session.scheduled_at_iso,
                theme_override=session.selected_theme_override,
                music_path=session.selected_music_path,
                publish_target=session.publish_target,
                render=render,
            )
            jobs = [job]
        else:
            jobs = await self.orchestrator.create_and_render_jobs(
                batch_id=session.session_id,
                chat_id=session.chat_id,
                user_id=session.user_id,
                target_selection=session.target_selection,
                source_video_path=Path(session.source_video_path),
                video_duration_sec=session.video_duration_sec,
                base_scheduled_at=session.scheduled_at_iso,
                theme_override=session.selected_theme_override,
                music_path=session.selected_music_path,
                publish_target=session.publish_target,
                stagger=stagger,
                render=render,
            )
        session.active_job_ids = [j.job_id for j in jobs]
        session.state = SessionStep.REVIEW
        self.storage.save_session(session)
        return self._review_menu(session, jobs)

    def _load_session_jobs(self, session: TelegramSession) -> list[VideoJob]:
        jobs: list[VideoJob] = []
        for jid in session.active_job_ids:
            job = self.storage.get_job(jid)
            if job is not None:
                jobs.append(job)
        return jobs
