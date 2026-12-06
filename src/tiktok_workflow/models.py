"""Domain dataclasses and enumerations for the TikTok video workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, tzinfo
from enum import Enum
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def utc_now() -> datetime:
    """Return the current UTC timestamp as a timezone-aware datetime."""
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted in ISO-8601."""
    return utc_now().isoformat()


def resolve_timezone(tz_name: str = "UTC") -> tzinfo:
    """Resolve an IANA timezone name, falling back to datetime.timezone.utc if tzdata is absent."""
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, OSError):
        return timezone.utc


class TextMode(str, Enum):
    """Controls whether on-screen text is rendered onto the video."""

    CAPTION_ONLY = "caption_only"
    SUBTITLES_ONLY = "subtitles_only"
    OVERLAYS_AND_SUBTITLES = "overlays_and_subtitles"


class JobStatus(str, Enum):
    """Lifecycle states of a scheduled TikTok draft or direct-post job."""

    AWAITING_REVIEW = "awaiting_review"
    APPROVED = "approved"
    UPLOADING = "uploading"
    SENT_TO_INBOX = "sent_to_inbox"
    PUBLISHED = "published"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PublishTarget(str, Enum):
    """Destination on TikTok when a job is dispatched."""

    DRAFT = "draft"
    DIRECT = "direct"


class SessionStep(str, Enum):
    """Interactive Telegram bot menu steps."""

    SELECT_ACCOUNT = "select_account"
    SELECT_THEME = "select_theme"
    SELECT_FACELESS_STYLE = "select_faceless_style"
    AWAITING_FACELESS_TOPIC = "awaiting_faceless_topic"
    SELECT_MUSIC = "select_music"
    AWAITING_MUSIC_UPLOAD = "awaiting_music_upload"
    SELECT_SCHEDULE = "select_schedule"
    AWAITING_CUSTOM_TIME = "awaiting_custom_time"
    PROCESSING = "processing"
    REVIEW = "review"
    AWAITING_CAPTION_EDIT = "awaiting_caption_edit"
    SELECT_RESCHEDULE_JOB = "select_reschedule_job"
    AWAITING_RESCHEDULE_TIME = "awaiting_reschedule_time"
    SELECT_RETHEME_JOB = "select_retheme_job"
    SELECT_NEW_THEME = "select_new_theme"
    AWAITING_JOB_MUSIC_UPLOAD = "awaiting_job_music_upload"
    AWAITING_FEEDBACK_NOTE = "awaiting_feedback_note"
    AWAITING_PERF_INPUT = "awaiting_perf_input"
    COMPLETED = "completed"


@dataclass(slots=True)
class AccountProfile:
    """Configuration for a single managed TikTok account and its dedicated agent."""

    account_id: str
    display_name: str
    short_label: str
    content_type: str
    text_mode: TextMode
    persona: str
    tone: str
    visual_theme_pool: list[str]
    default_theme_id: str
    hashtag_pool: list[str]
    forbidden_hashtags_from: list[str] = field(default_factory=list)
    preferred_post_hours: list[int] = field(default_factory=lambda: [12, 18])
    cutting_style: str = "smooth_conversational"
    framing_bias: str = "center_medium"
    keep_original_voice: bool = True
    creative_mode: bool = False
    faceless_mode: bool = False
    ai_model: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AccountProfile:
        raw_model = data.get("ai_model")
        return cls(
            account_id=str(data["account_id"]),
            display_name=str(data["display_name"]),
            short_label=str(data.get("short_label", data["display_name"])),
            content_type=str(data.get("content_type", "face_talking")),
            text_mode=TextMode(data["text_mode"]),
            persona=str(data["persona"]),
            tone=str(data["tone"]),
            visual_theme_pool=list(data["visual_theme_pool"]),
            default_theme_id=str(data["default_theme_id"]),
            hashtag_pool=list(data["hashtag_pool"]),
            forbidden_hashtags_from=list(data.get("forbidden_hashtags_from", [])),
            preferred_post_hours=[int(h) for h in data.get("preferred_post_hours", [12, 18])],
            cutting_style=str(data.get("cutting_style", "smooth_conversational")),
            framing_bias=str(data.get("framing_bias", "center_medium")),
            keep_original_voice=bool(data.get("keep_original_voice", True)),
            creative_mode=bool(data.get("creative_mode", False)),
            faceless_mode=bool(data.get("faceless_mode", False)),
            ai_model=str(raw_model).strip() if raw_model else None,
        )


@dataclass(slots=True)
class VideoSegment:
    """A continuous kept segment from the raw source video."""

    start_sec: float
    end_sec: float
    zoom_factor: float = 1.0
    crop_x_offset: float = 0.0
    reason: str = ""
    speed: float = 1.0
    crop_y_offset: float = 0.0
    effect: str = "none"

    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VideoSegment:
        return cls(
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            zoom_factor=float(data.get("zoom_factor", 1.0)),
            crop_x_offset=float(data.get("crop_x_offset", 0.0)),
            reason=str(data.get("reason", "")),
            speed=float(data.get("speed", 1.0)),
            crop_y_offset=float(data.get("crop_y_offset", 0.0)),
            effect=str(data.get("effect", "none")),
        )


@dataclass(slots=True)
class TextOverlayCue:
    """A timed on-screen hook or title overlay (used for overlays_and_subtitles accounts)."""

    start_sec: float
    end_sec: float
    text: str
    position: str = "top_hook"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextOverlayCue:
        return cls(
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            text=str(data["text"]),
            position=str(data.get("position", "top_hook")),
        )


@dataclass(slots=True)
class SubtitleCue:
    """A timed burned-in subtitle cue (used for overlays_and_subtitles accounts)."""

    start_sec: float
    end_sec: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubtitleCue:
        return cls(
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            text=str(data["text"]),
        )


@dataclass(slots=True)
class EditPlan:
    """Structured video editing and post copy plan produced by an account agent."""

    account_id: str
    theme_id: str
    segments: list[VideoSegment]
    overlays: list[TextOverlayCue] = field(default_factory=list)
    subtitles: list[SubtitleCue] = field(default_factory=list)
    caption: str = ""
    hashtags: list[str] = field(default_factory=list)
    edit_notes: str = ""
    recommended_post_time: str | None = None
    music_path: str | None = None

    def full_caption(self) -> str:
        tags = " ".join(self.hashtags).strip()
        if self.caption and tags:
            return f"{self.caption.strip()}\n\n{tags}"
        return self.caption.strip() or tags

    def to_dict(self) -> dict[str, Any]:
        return {
            "account_id": self.account_id,
            "theme_id": self.theme_id,
            "segments": [s.to_dict() for s in self.segments],
            "overlays": [o.to_dict() for o in self.overlays],
            "subtitles": [s.to_dict() for s in self.subtitles],
            "caption": self.caption,
            "hashtags": list(self.hashtags),
            "edit_notes": self.edit_notes,
            "recommended_post_time": self.recommended_post_time,
            "music_path": self.music_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EditPlan:
        return cls(
            account_id=str(data["account_id"]),
            theme_id=str(data["theme_id"]),
            segments=[VideoSegment.from_dict(s) for s in data.get("segments", [])],
            overlays=[TextOverlayCue.from_dict(o) for o in data.get("overlays", [])],
            subtitles=[SubtitleCue.from_dict(s) for s in data.get("subtitles", [])],
            caption=str(data.get("caption", "")),
            hashtags=[str(h) for h in data.get("hashtags", [])],
            edit_notes=str(data.get("edit_notes", "")),
            recommended_post_time=data.get("recommended_post_time"),
            music_path=data.get("music_path"),
        )


@dataclass(slots=True)
class OAuthTokenRecord:
    """TikTok OAuth v2 token bundle stored per account."""

    account_id: str
    open_id: str
    access_token: str
    refresh_token: str
    expires_at: str
    refresh_expires_at: str
    scope: str
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class VideoJob:
    """A single rendered and scheduled TikTok Inbox draft job."""

    job_id: str
    batch_id: str
    chat_id: int
    user_id: int
    account_id: str
    source_video_path: str
    rendered_video_path: str
    theme_id: str
    edit_plan_json: str
    caption: str
    hashtags: list[str]
    status: JobStatus
    scheduled_at: str
    publish_id: str | None = None
    error_message: str | None = None
    retry_count: int = 0
    music_path: str | None = None
    publish_target: PublishTarget = PublishTarget.DRAFT
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def full_caption(self) -> str:
        tags = " ".join(self.hashtags).strip()
        if self.caption and tags:
            return f"{self.caption.strip()}\n\n{tags}"
        return self.caption.strip() or tags


@dataclass(slots=True)
class TelegramSession:
    """Persistent state of a user's active Telegram interactive setup flow."""

    session_id: str
    chat_id: int
    user_id: int
    source_video_path: str
    video_duration_sec: float = 30.0
    target_selection: str = ""
    selected_theme_override: str | None = None
    selected_music_path: str | None = None
    scheduled_at_iso: str | None = None
    publish_target: PublishTarget = PublishTarget.DRAFT
    state: SessionStep = SessionStep.SELECT_ACCOUNT
    active_job_ids: list[str] = field(default_factory=list)
    editing_job_id: str | None = None
    session_mode: str = "video_edit"
    faceless_topic: str | None = None
    faceless_hook_style: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class EditFeedbackRecord:
    """Implicit or explicit creator review feedback for a rendered VideoJob."""

    feedback_id: str
    job_id: str
    account_id: str
    signal_type: str  # approved, cancelled, rated_up, note, caption_edited, theme_changed
    rating: int | None = None
    note: str = ""
    before_value: str = ""
    after_value: str = ""
    theme_id: str = ""
    created_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class AccountPlaybook:
    """Distilled per-account editing rules and winning examples injected into future prompts."""

    account_id: str
    rules_markdown: str = ""
    winning_examples_json: str = "[]"
    avoid_patterns_json: str = "[]"
    feedback_count: int = 0
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class PostMetricsRecord:
    """TikTok post performance snapshot linked to a rendered VideoJob."""

    metric_id: str
    job_id: str
    account_id: str
    views: int = 0
    likes: int = 0
    comments: int = 0
    shares: int = 0
    avg_watch_sec: float | None = None
    completion_rate_pct: float | None = None
    source: str = "manual"
    notes: str = ""
    recorded_at: str = field(default_factory=utc_now_iso)
