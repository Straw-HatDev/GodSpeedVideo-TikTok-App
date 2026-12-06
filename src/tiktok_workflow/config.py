"""Configuration loading for accounts, environment settings, and runtime paths."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import tzinfo
from pathlib import Path

from tiktok_workflow.models import AccountProfile, resolve_timezone


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def _parse_int_csv(raw: str) -> set[int]:
    result: set[int] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned:
            result.add(int(cleaned))
    return result


@dataclass(slots=True)
class AccountsConfig:
    """Top-level configuration parsed from config/accounts.json."""

    min_stagger_hours: int
    accounts: dict[str, AccountProfile]

    def get(self, account_id: str) -> AccountProfile:
        if account_id not in self.accounts:
            raise KeyError(f"Unknown TikTok account_id: {account_id!r}")
        return self.accounts[account_id]


@dataclass(slots=True)
class AppSettings:
    """Runtime settings read from environment variables and accounts.json."""

    telegram_bot_token: str = ""
    telegram_allowed_user_ids: set[int] = field(default_factory=set)
    telegram_api_base_url: str | None = None
    telegram_file_base_url: str | None = None
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    gemini_image_model: str = "gemini-3.1-flash-lite-image"
    gemini_tts_model: str = "gemini-3.8-flash-tts"
    faceless_voice: str = "Fenrir"
    ai_provider: str = "gemini"
    enable_critic_pass: bool = True
    tiktok_client_key: str = ""
    tiktok_client_secret: str = ""
    tiktok_redirect_uri: str = "http://localhost:8080/auth/tiktok/callback"
    tiktok_oauth_scope: str = "video.upload,video.publish"
    tiktok_privacy_level: str = "PUBLIC_TO_EVERYONE"
    public_base_url: str = "http://localhost:8080"
    host: str = "0.0.0.0"
    port: int = 8080
    data_dir: Path = Path("data")
    accounts_config_path: Path = Path("config/accounts.json")
    default_timezone: str = "UTC"
    scheduler_poll_seconds: int = 30
    max_job_retries: int = 3
    accounts_config: AccountsConfig | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "workflow.db"

    @property
    def raw_uploads_dir(self) -> Path:
        return self.data_dir / "raw_uploads"

    @property
    def rendered_dir(self) -> Path:
        return self.data_dir / "rendered"

    @property
    def music_dir(self) -> Path:
        return self.data_dir / "music"

    @property
    def faceless_dir(self) -> Path:
        return self.data_dir / "faceless"

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_uploads_dir.mkdir(parents=True, exist_ok=True)
        self.rendered_dir.mkdir(parents=True, exist_ok=True)
        self.music_dir.mkdir(parents=True, exist_ok=True)
        self.faceless_dir.mkdir(parents=True, exist_ok=True)

    def get_timezone(self) -> tzinfo:
        return resolve_timezone(self.default_timezone)


def load_accounts_config(path: str | Path) -> AccountsConfig:
    """Load and validate the 3-account agent configuration JSON."""
    config_path = Path(path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    min_stagger_hours = int(raw.get("min_stagger_hours", 3))
    raw_accounts = raw.get("accounts", {})
    if not isinstance(raw_accounts, dict) or not raw_accounts:
        raise ValueError(f"Expected non-empty 'accounts' map in {config_path}")

    accounts: dict[str, AccountProfile] = {}
    for key, entry in raw_accounts.items():
        profile = AccountProfile.from_dict(entry)
        if profile.account_id != key:
            raise ValueError(
                f"Account key {key!r} does not match account_id {profile.account_id!r}"
            )
        if profile.default_theme_id not in profile.visual_theme_pool:
            raise ValueError(
                f"Account {key!r} default_theme_id {profile.default_theme_id!r} "
                f"must be inside visual_theme_pool {profile.visual_theme_pool!r}"
            )
        accounts[key] = profile

    return AccountsConfig(min_stagger_hours=min_stagger_hours, accounts=accounts)


def load_settings(accounts_path: str | Path | None = None) -> AppSettings:
    """Load application settings from environment variables and config/accounts.json."""
    _load_dotenv_if_available()
    cfg_path = Path(
        accounts_path
        or os.getenv("ACCOUNTS_CONFIG_PATH")
        or "config/accounts.json"
    )
    accounts_cfg = load_accounts_config(cfg_path) if cfg_path.exists() else None
    public_base = (os.getenv("PUBLIC_BASE_URL") or "http://localhost:8080").rstrip("/")
    default_redirect = f"{public_base}/auth/tiktok/callback"

    settings = AppSettings(
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_allowed_user_ids=_parse_int_csv(os.getenv("TELEGRAM_ALLOWED_USER_IDS", "")),
        telegram_api_base_url=os.getenv("TELEGRAM_API_BASE_URL", "").strip() or None,
        telegram_file_base_url=os.getenv("TELEGRAM_FILE_BASE_URL", "").strip() or None,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash",
        gemini_image_model=(
            os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-lite-image").strip()
            or "gemini-3.1-flash-lite-image"
        ),
        gemini_tts_model=(
            os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip()
            or "gemini-3.8-flash-tts"
        ),
        faceless_voice=os.getenv("FACELESS_VOICE", "Fenrir").strip() or "Fenrir",
        ai_provider=os.getenv("AI_PROVIDER", "gemini").strip().lower() or "gemini",
        enable_critic_pass=os.getenv("ENABLE_CRITIC_PASS", "true").strip().lower()
        not in ("0", "false", "no"),
        tiktok_client_key=os.getenv("TIKTOK_CLIENT_KEY", "").strip(),
        tiktok_client_secret=os.getenv("TIKTOK_CLIENT_SECRET", "").strip(),
        tiktok_redirect_uri=os.getenv("TIKTOK_REDIRECT_URI", default_redirect).strip(),
        tiktok_oauth_scope=(
            os.getenv("TIKTOK_OAUTH_SCOPE", "video.upload,video.publish").strip()
            or "video.upload,video.publish"
        ),
        tiktok_privacy_level=(
            os.getenv("TIKTOK_PRIVACY_LEVEL", "PUBLIC_TO_EVERYONE").strip()
            or "PUBLIC_TO_EVERYONE"
        ),
        public_base_url=public_base,
        host=os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
        data_dir=Path(os.getenv("DATA_DIR", "data")),
        accounts_config_path=cfg_path,
        default_timezone=os.getenv("DEFAULT_TIMEZONE", "UTC").strip() or "UTC",
        scheduler_poll_seconds=int(os.getenv("SCHEDULER_POLL_SECONDS", "30")),
        max_job_retries=int(os.getenv("MAX_JOB_RETRIES", "3")),
        accounts_config=accounts_cfg,
    )
    return settings
