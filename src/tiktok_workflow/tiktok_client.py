"""TikTok OAuth v2 and Content Posting API (Inbox / Drafts) async client."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode

from tiktok_workflow.models import OAuthTokenRecord, utc_now
from tiktok_workflow.storage import WorkflowStorage

TIKTOK_AUTH_URL = "https://www.tiktok.com/v2/auth/authorize/"
TIKTOK_TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
TIKTOK_INBOX_INIT_URL = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"
TIKTOK_STATUS_URL = "https://open.tiktokapis.com/v2/post/publish/status/fetch/"
TIKTOK_VIDEO_LIST_URL = (
    "https://open.tiktokapis.com/v2/video/list/"
    "?fields=id,title,create_time,view_count,like_count,comment_count,share_count"
)

SINGLE_UPLOAD_LIMIT_BYTES = 64 * 1024 * 1024  # 64 MiB
DEFAULT_CHUNK_SIZE_BYTES = 10 * 1024 * 1024   # 10 MiB


class TikTokAPIError(RuntimeError):
    """Raised when TikTok OAuth or Content Posting API returns an error."""


class TikTokAuthError(TikTokAPIError):
    """Raised when an account is not connected or needs re-authentication."""


@dataclass(slots=True)
class HttpResponse:
    """Minimal HTTP response returned by an HttpTransport."""

    status_code: int
    body: bytes
    headers: dict[str, str] | None = None

    def json(self) -> dict[str, Any]:
        return json.loads(self.body.decode("utf-8"))

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


class HttpTransport(Protocol):
    """Injectable async HTTP client abstraction for testability."""

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        content: bytes | None = None,
    ) -> HttpResponse: ...


class HttpxTransport:
    """Default async HTTP transport backed by lazy-imported httpx."""

    def __init__(self, timeout_seconds: float = 120.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        content: bytes | None = None,
    ) -> HttpResponse:
        import httpx

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.request(
                method,
                url,
                headers=headers,
                data=data,
                json=json_body,
                content=content,
            )
        return HttpResponse(
            status_code=resp.status_code,
            body=resp.content,
            headers=dict(resp.headers),
        )


def compute_upload_chunks(video_size: int) -> tuple[int, int, list[tuple[int, int]]]:
    """Compute TikTok FILE_UPLOAD chunk_size, total_chunk_count, and inclusive byte ranges."""
    if video_size <= 0:
        raise ValueError(f"Video file size must be positive, got {video_size}")

    if video_size <= SINGLE_UPLOAD_LIMIT_BYTES:
        return video_size, 1, [(0, video_size - 1)]

    chunk_size = DEFAULT_CHUNK_SIZE_BYTES
    total_chunks = video_size // chunk_size
    ranges: list[tuple[int, int]] = []
    for idx in range(total_chunks):
        start = idx * chunk_size
        end = (video_size - 1) if idx == total_chunks - 1 else (start + chunk_size - 1)
        ranges.append((start, end))
    return chunk_size, total_chunks, ranges


def _parse_iso(ts: str) -> Any:
    from datetime import datetime, timezone

    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class TikTokClient:
    """Handles TikTok OAuth v2 token lifecycle and Drafts/Inbox video uploads."""

    def __init__(
        self,
        *,
        client_key: str,
        client_secret: str,
        redirect_uri: str,
        storage: WorkflowStorage,
        transport: HttpTransport | None = None,
        poll_interval_sec: float = 3.0,
        poll_timeout_sec: float = 180.0,
        oauth_scope: str = "video.upload",
    ) -> None:
        self.client_key = client_key
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self.storage = storage
        self.transport: HttpTransport = transport or HttpxTransport()
        self.poll_interval_sec = poll_interval_sec
        self.poll_timeout_sec = poll_timeout_sec
        self.oauth_scope = oauth_scope

    def build_authorize_url(self, state: str, scope: str | None = None) -> str:
        """Build the TikTok OAuth v2 authorization URL for a creator account."""
        params = urlencode(
            {
                "client_key": self.client_key,
                "scope": scope or self.oauth_scope,
                "response_type": "code",
                "redirect_uri": self.redirect_uri,
                "state": state,
            }
        )
        return f"{TIKTOK_AUTH_URL}?{params}"

    async def exchange_code(self, account_id: str, code: str) -> OAuthTokenRecord:
        """Exchange an authorization code for access and refresh tokens."""
        resp = await self.transport.request(
            "POST",
            TIKTOK_TOKEN_URL,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={
                "client_key": self.client_key,
                "client_secret": self.client_secret,
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": self.redirect_uri,
            },
        )
        return self._save_token_response(account_id, resp)

    async def refresh_access_token(self, account_id: str) -> OAuthTokenRecord:
        """Refresh tokens and atomically persist the rotated refresh_token."""
        existing = self.storage.get_oauth_token(account_id)
        if existing is None:
            raise TikTokAuthError(f"Account {account_id!r} is not connected to TikTok.")

        resp = await self.transport.request(
            "POST",
            TIKTOK_TOKEN_URL,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={
                "client_key": self.client_key,
                "client_secret": self.client_secret,
                "grant_type": "refresh_token",
                "refresh_token": existing.refresh_token,
            },
        )
        return self._save_token_response(account_id, resp, fallback_open_id=existing.open_id)

    def _save_token_response(
        self,
        account_id: str,
        resp: HttpResponse,
        *,
        fallback_open_id: str = "",
    ) -> OAuthTokenRecord:
        payload = resp.json()
        if resp.status_code >= 400 or "error" in payload and payload.get("error"):
            err_msg = payload.get("error_description") or payload.get("message") or resp.text
            raise TikTokAuthError(f"TikTok OAuth failed for {account_id}: {err_msg}")

        if "access_token" not in payload or "refresh_token" not in payload:
            raise TikTokAuthError(f"Incomplete TikTok token payload for {account_id}: {payload}")

        now = utc_now()
        expires_in = int(payload.get("expires_in", 7200))
        refresh_expires_in = int(payload.get("refresh_expires_in", 15552000))

        record = OAuthTokenRecord(
            account_id=account_id,
            open_id=str(payload.get("open_id") or fallback_open_id),
            access_token=str(payload["access_token"]),
            refresh_token=str(payload["refresh_token"]),
            expires_at=(now + timedelta(seconds=expires_in)).isoformat(),
            refresh_expires_at=(now + timedelta(seconds=refresh_expires_in)).isoformat(),
            scope=str(payload.get("scope", "video.upload")),
        )
        self.storage.save_oauth_token(record)
        return record

    async def ensure_valid_access_token(self, account_id: str) -> str:
        """Return a valid access token, refreshing proactively when within 5 minutes of expiry."""
        record = self.storage.get_oauth_token(account_id)
        if record is None:
            raise TikTokAuthError(
                f"Account {account_id!r} has no TikTok OAuth token. Authorize it via /auth/tiktok/start/{account_id}."
            )
        if _parse_iso(record.expires_at) <= utc_now() + timedelta(minutes=5):
            record = await self.refresh_access_token(account_id)
        return record.access_token

    async def upload_video_to_inbox(self, account_id: str, video_path: Path) -> str:
        """Upload a rendered MP4 to the account's TikTok Inbox drafts and return publish_id."""
        if not video_path.exists():
            raise FileNotFoundError(f"Rendered video missing: {video_path}")

        access_token = await self.ensure_valid_access_token(account_id)
        video_size = video_path.stat().st_size
        chunk_size, total_chunk_count, ranges = compute_upload_chunks(video_size)

        # IMPORTANT: TikTok Inbox endpoint accepts source_info only (no caption/title fields).
        init_payload = {
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": video_size,
                "chunk_size": chunk_size,
                "total_chunk_count": total_chunk_count,
            }
        }
        init_resp = await self.transport.request(
            "POST",
            TIKTOK_INBOX_INIT_URL,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
            },
            json_body=init_payload,
        )
        init_data = init_resp.json()
        err = init_data.get("error", {})
        if init_resp.status_code >= 400 or (err and err.get("code") not in (None, "", "ok")):
            raise TikTokAPIError(
                f"TikTok Inbox init failed ({init_resp.status_code}): {err or init_resp.text}"
            )

        data_block = init_data.get("data", {})
        publish_id = str(data_block["publish_id"])
        upload_url = str(data_block["upload_url"])

        # Stream chunk bytes directly via PUT with exact Content-Range headers.
        with video_path.open("rb") as fh:
            for start, end in ranges:
                fh.seek(start)
                chunk_bytes = fh.read(end - start + 1)
                put_resp = await self.transport.request(
                    "PUT",
                    upload_url,
                    headers={
                        "Content-Type": "video/mp4",
                        "Content-Range": f"bytes {start}-{end}/{video_size}",
                        "Content-Length": str(len(chunk_bytes)),
                    },
                    content=chunk_bytes,
                )
                if put_resp.status_code not in (200, 201, 204, 206):
                    raise TikTokAPIError(
                        f"TikTok chunk PUT failed ({put_resp.status_code}): {put_resp.text}"
                    )

        await self.wait_until_inbox_ready(access_token, publish_id)
        return publish_id

    async def fetch_publish_status(self, access_token: str, publish_id: str) -> dict[str, Any]:
        """Query TikTok's asynchronous video ingestion status."""
        resp = await self.transport.request(
            "POST",
            TIKTOK_STATUS_URL,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
            },
            json_body={"publish_id": publish_id},
        )
        payload = resp.json()
        err = payload.get("error", {})
        if resp.status_code >= 400 or (err and err.get("code") not in (None, "", "ok")):
            raise TikTokAPIError(
                f"TikTok status fetch failed ({resp.status_code}): {err or resp.text}"
            )
        return payload.get("data", {})

    async def wait_until_inbox_ready(self, access_token: str, publish_id: str) -> dict[str, Any]:
        """Poll publish status until TikTok finishes sending the draft to the user's inbox."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.poll_timeout_sec
        while True:
            status_data = await self.fetch_publish_status(access_token, publish_id)
            status = str(status_data.get("status", ""))
            if status in ("SEND_TO_USER_INBOX", "PUBLISH_COMPLETE"):
                return status_data
            if status == "FAILED":
                reason = status_data.get("fail_reason") or "Unknown TikTok processing failure"
                raise TikTokAPIError(f"TikTok draft processing failed ({publish_id}): {reason}")
            if loop.time() >= deadline:
                raise TimeoutError(f"Timed out waiting for TikTok draft {publish_id} (last={status})")
            await asyncio.sleep(self.poll_interval_sec)

    async def fetch_user_videos(self, account_id: str, max_count: int = 20) -> list[dict[str, Any]]:
        """Fetch public video stats via Display API (returns [] if video.list scope isn't granted)."""
        record = self.storage.get_oauth_token(account_id)
        if record is None or "video.list" not in record.scope:
            return []

        access_token = await self.ensure_valid_access_token(account_id)
        resp = await self.transport.request(
            "POST",
            TIKTOK_VIDEO_LIST_URL,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
            },
            json_body={"max_count": max(1, min(20, int(max_count)))},
        )
        payload = resp.json()
        err = payload.get("error", {})
        if resp.status_code >= 400 or (err and err.get("code") not in (None, "", "ok")):
            raise TikTokAPIError(
                f"TikTok video list failed ({resp.status_code}): {err or resp.text}"
            )
        return list(payload.get("data", {}).get("videos", []))
