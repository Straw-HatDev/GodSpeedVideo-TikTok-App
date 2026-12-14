"""FastAPI web server providing legal pages, /health check, and TikTok OAuth v2 endpoints."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import secrets
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import unquote

from tiktok_workflow.config import AccountsConfig
from tiktok_workflow.models import JobStatus, utc_now
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.tiktok_client import TikTokClient
from tiktok_workflow.video_editor import probe_video_duration

try:
    from fastapi import Request as FastAPIRequest
except ImportError:  # pragma: no cover - stdlib-only local test environments
    FastAPIRequest = Any  # type: ignore[misc, assignment]

logger = logging.getLogger(__name__)

MAX_WEB_UPLOAD_BYTES: int = 250 * 1024 * 1024
ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".m4v", ".webm", ".mkv"})


def sanitize_video_extension(filename: str | None) -> str:
    """Return a safe lowercase video file extension from a client-supplied filename."""
    if not filename:
        return ".mp4"
    ext = Path(unquote(filename).strip()).suffix.lower()
    if ext in ALLOWED_VIDEO_EXTENSIONS:
        return ext
    return ".mp4"


def create_upload_link(
    *,
    chat_id: int,
    user_id: int,
    storage: WorkflowStorage,
    public_base_url: str,
    ttl_minutes: int = 30,
) -> str:
    """Create a 30-minute private browser upload URL linked to a Telegram chat."""
    token = secrets.token_urlsafe(24)
    expires_at = (utc_now() + timedelta(minutes=ttl_minutes)).isoformat()
    storage.save_upload_token(
        token=token,
        chat_id=chat_id,
        user_id=user_id,
        expires_at=expires_at,
    )
    base = public_base_url.rstrip("/")
    return f"{base}/upload/{token}" if base else f"/upload/{token}"


def build_upload_page_html(token: str, max_mb: int = 250) -> str:
    """Return a mobile-friendly HTML page for uploading >20 MB videos straight to Railway."""
    json_token = json.dumps(token).replace("<", "\\u003c")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Upload Video — TikTok AI Workflow</title>
  <style>
    *{{box-sizing:border-box}}
    body{{margin:0;padding:24px 16px;font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#f8fafc;min-height:100vh;display:flex;align-items:center;justify-content:center}}
    .card{{width:100%;max-width:460px;background:#1e293b;border:1px solid #334155;border-radius:18px;padding:24px;box-shadow:0 20px 45px rgba(0,0,0,.35)}}
    h1{{margin:0 0 8px;font-size:22px}}
    p{{margin:0 0 18px;color:#cbd5e1;font-size:15px;line-height:1.5}}
    label.picker{{display:block;border:2px dashed #475569;border-radius:14px;padding:22px 16px;text-align:center;cursor:pointer;background:#0f172a;margin-bottom:14px}}
    label.picker strong{{display:block;font-size:16px;margin-bottom:4px;color:#38bdf8}}
    label.picker span{{font-size:13px;color:#94a3b8;word-break:break-word}}
    input[type=file]{{display:none}}
    button{{width:100%;padding:14px;border:none;border-radius:12px;font-size:16px;font-weight:700;background:#2563eb;color:#fff;cursor:pointer}}
    button:disabled{{opacity:.55;cursor:not-allowed}}
    .bar-wrap{{display:none;margin-top:16px;background:#0f172a;border-radius:999px;height:14px;overflow:hidden;border:1px solid #334155}}
    .bar{{height:100%;width:0%;background:linear-gradient(90deg,#38bdf8,#22c55e);transition:width .15s linear}}
    .status{{margin-top:12px;font-size:14px;line-height:1.45;color:#cbd5e1;min-height:20px}}
    .status.ok{{color:#4ade80;font-weight:600}}
    .status.err{{color:#f87171;font-weight:600}}
  </style>
</head>
<body>
  <div class="card">
    <h1>Upload Large Video</h1>
    <p>Send any clip up to {max_mb} MB directly from your phone. Your editing menu will appear in Telegram automatically.</p>
    <label class="picker" for="fileInput">
      <strong>Tap to choose a video</strong>
      <span id="fileName">MP4, MOV, M4V, WebM, or MKV</span>
    </label>
    <input id="fileInput" type="file" accept="video/*,.mp4,.mov,.m4v,.webm,.mkv">
    <button id="uploadBtn" type="button" disabled>Upload Video</button>
    <div id="barWrap" class="bar-wrap"><div id="bar" class="bar"></div></div>
    <div id="status" class="status"></div>
  </div>
  <script>
    const TOKEN = {json_token};
    const MAX_BYTES = {int(max_mb) * 1024 * 1024};
    const fileInput = document.getElementById("fileInput");
    const fileNameEl = document.getElementById("fileName");
    const uploadBtn = document.getElementById("uploadBtn");
    const barWrap = document.getElementById("barWrap");
    const bar = document.getElementById("bar");
    const statusEl = document.getElementById("status");
    let chosenFile = null;

    fileInput.addEventListener("change", () => {{
      const f = fileInput.files && fileInput.files[0];
      statusEl.className = "status";
      statusEl.textContent = "";
      if (!f) {{
        chosenFile = null;
        fileNameEl.textContent = "MP4, MOV, M4V, WebM, or MKV";
        uploadBtn.disabled = true;
        return;
      }}
      const mb = (f.size / (1024 * 1024)).toFixed(1);
      fileNameEl.textContent = f.name + " (" + mb + " MB)";
      if (f.size > MAX_BYTES) {{
        chosenFile = null;
        uploadBtn.disabled = true;
        statusEl.className = "status err";
        statusEl.textContent = "That file is " + mb + " MB (limit is {max_mb} MB).";
        return;
      }}
      chosenFile = f;
      uploadBtn.disabled = false;
    }});

    uploadBtn.addEventListener("click", () => {{
      if (!chosenFile) return;
      uploadBtn.disabled = true;
      fileInput.disabled = true;
      barWrap.style.display = "block";
      bar.style.width = "0%";
      statusEl.className = "status";
      statusEl.textContent = "Uploading... keep this page open until it hits 100%.";

      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/upload/" + encodeURIComponent(TOKEN), true);
      xhr.setRequestHeader("Content-Type", "application/octet-stream");
      xhr.setRequestHeader("X-Upload-Filename", encodeURIComponent(chosenFile.name || "video.mp4"));

      xhr.upload.onprogress = (e) => {{
        if (!e.lengthComputable) return;
        const pct = Math.min(100, Math.round((e.loaded / e.total) * 100));
        const sentMb = (e.loaded / (1024 * 1024)).toFixed(1);
        const totMb = (e.total / (1024 * 1024)).toFixed(1);
        bar.style.width = pct + "%";
        statusEl.textContent = pct === 100
          ? "Upload complete! Starting your Telegram session..."
          : "Uploading " + pct + "% (" + sentMb + " / " + totMb + " MB)";
      }};

      xhr.onload = () => {{
        if (xhr.status >= 200 && xhr.status < 300) {{
          bar.style.width = "100%";
          statusEl.className = "status ok";
          statusEl.textContent = "Uploaded! Return to Telegram now — your editing menu is waiting.";
        }} else {{
          uploadBtn.disabled = false;
          fileInput.disabled = false;
          statusEl.className = "status err";
          let detail = "Upload failed (" + xhr.status + ").";
          try {{
            const parsed = JSON.parse(xhr.responseText);
            if (parsed && parsed.detail) {{
              if (typeof parsed.detail === "string") {{
                detail = parsed.detail;
              }} else if (Array.isArray(parsed.detail)) {{
                detail = parsed.detail.map((d) => (d && d.msg ? d.msg : JSON.stringify(d))).join("; ");
              }} else {{
                detail = JSON.stringify(parsed.detail);
              }}
            }}
          }} catch (_) {{}}
          statusEl.textContent = detail;
        }}
      }};

      xhr.onerror = () => {{
        uploadBtn.disabled = false;
        fileInput.disabled = false;
        statusEl.className = "status err";
        statusEl.textContent = "Network error while uploading. Please try again.";
      }};

      xhr.send(chosenFile);
    }});
  </script>
</body>
</html>"""


async def complete_web_video_upload(
    *,
    token: str,
    raw_path: Path,
    storage: WorkflowStorage,
    menu_engine: Any,
    send_menu_callback: Callable[[int, Any], Awaitable[None]] | None = None,
    probe_duration: Callable[[Path], float] | None = None,
) -> dict[str, Any]:
    """Consume the single-use upload token, create a MenuEngine session, and notify Telegram."""
    claimed = storage.consume_upload_token(token)
    if claimed is None:
        raw_path.unlink(missing_ok=True)
        raise ValueError("Invalid or expired upload link. Run /upload in Telegram for a fresh link.")

    chat_id, user_id = claimed
    if probe_duration is not None:
        duration_sec = float(probe_duration(raw_path))
    else:
        duration_sec = await asyncio.to_thread(probe_video_duration, raw_path, 30.0)

    session, response = menu_engine.start_video_session(
        chat_id=chat_id,
        user_id=user_id,
        source_video_path=raw_path,
        video_duration_sec=duration_sec,
    )
    if send_menu_callback is not None:
        await send_menu_callback(chat_id, response)

    return {
        "status": "ok",
        "session_id": session.session_id,
        "duration_sec": round(float(duration_sec), 2),
    }


def build_home_html() -> str:
    """Return a clean landing page for the service's Web/Desktop URL."""
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>TikTok Multi-Agent Drafts Workflow</title>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:720px;"
        "margin:48px auto;padding:0 20px;line-height:1.6;color:#111}a{color:#0f62fe}</style>"
        "</head><body>"
        "<h1>TikTok Multi-Agent Drafts Workflow</h1>"
        "<p>Private creator automation tool that prepares vertical edits via Telegram "
        "and delivers scheduled drafts to authorized TikTok Inbox accounts using TikTok "
        "Content Posting API (<code>video.upload</code>).</p>"
        "<ul>"
        "<li><a href='/privacy'>Privacy Policy</a></li>"
        "<li><a href='/terms'>Terms of Service</a></li>"
        "<li><a href='/health'>Service Health</a></li>"
        "</ul>"
        "</body></html>"
    )


def build_privacy_html() -> str:
    """Return the Privacy Policy HTML page required by the TikTok Developer Portal."""
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Privacy Policy — TikTok Multi-Agent Drafts Workflow</title>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:720px;"
        "margin:48px auto;padding:0 20px;line-height:1.6;color:#111}a{color:#0f62fe}</style>"
        "</head><body>"
        "<h1>Privacy Policy</h1>"
        "<p><strong>Effective Date:</strong> 2026-12-05</p>"
        "<p>This application (\"TikTok Multi-Agent Drafts Workflow\") is a private creator "
        "automation service operated solely by its owner to format and deliver video drafts "
        "to authorized TikTok accounts.</p>"
        "<h2>Data We Collect &amp; Use</h2>"
        "<ul>"
        "<li><strong>TikTok OAuth Tokens:</strong> When you authorize an account via TikTok "
        "Login Kit, we store your TikTok <code>open_id</code>, access token, and refresh token "
        "for the <code>video.upload</code> scope solely to upload user-approved videos to your "
        "TikTok Inbox drafts.</li>"
        "<li><strong>Submitted Media:</strong> Videos sent by authorized Telegram users are "
        "temporarily stored on this server for FFmpeg rendering and multimodal analysis via "
        "Google Gemini AI, then automatically deleted after delivery to TikTok Inbox or job "
        "cancellation.</li>"
        "</ul>"
        "<h2>Data Sharing &amp; Retention</h2>"
        "<p>We do not sell, rent, or share personal data or OAuth tokens with unrelated third "
        "parties. Media is sent only to configured processing/upload APIs (Google Gemini AI and "
        "TikTok Content Posting API) as requested by the account owner.</p>"
        "<h2>Revoking Access</h2>"
        "<p>You may revoke this application's access at any time from your TikTok account's "
        "Manage App Permissions settings.</p>"
        "<p><a href='/'>Back to Home</a> | <a href='/terms'>Terms of Service</a></p>"
        "</body></html>"
    )


def build_terms_html() -> str:
    """Return the Terms of Service HTML page required by the TikTok Developer Portal."""
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Terms of Service — TikTok Multi-Agent Drafts Workflow</title>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:720px;"
        "margin:48px auto;padding:0 20px;line-height:1.6;color:#111}a{color:#0f62fe}</style>"
        "</head><body>"
        "<h1>Terms of Service</h1>"
        "<p><strong>Effective Date:</strong> 2026-12-05</p>"
        "<p>By connecting a TikTok account or submitting media to \"TikTok Multi-Agent Drafts "
        "Workflow\", you agree to the following terms:</p>"
        "<ul>"
        "<li><strong>Authorized Private Use:</strong> This service is intended for private use "
        "by authorized creators and account owners to prepare and queue video drafts into "
        "their own TikTok Inbox.</li>"
        "<li><strong>Creator Responsibility:</strong> You are solely responsible for reviewing "
        "all edited drafts, captions, sounds, and hashtags inside TikTok before publishing, "
        "and for ensuring all content complies with TikTok's Terms of Service and Community "
        "Guidelines.</li>"
        "<li><strong>Availability:</strong> The service is provided on an \"as-is\" basis "
        "without warranties regarding uptime or third-party API availability.</li>"
        "</ul>"
        "<p><a href='/'>Back to Home</a> | <a href='/privacy'>Privacy Policy</a></p>"
        "</body></html>"
    )


def build_health_payload(storage: WorkflowStorage) -> dict[str, Any]:
    """Return service health and queue counts."""
    return {
        "status": "ok",
        "connected_accounts": storage.list_connected_accounts(),
        "approved_jobs": len(storage.list_jobs(status=JobStatus.APPROVED, limit=500)),
        "sent_to_inbox_jobs": len(storage.list_jobs(status=JobStatus.SENT_TO_INBOX, limit=500)),
        "published_jobs": len(storage.list_jobs(status=JobStatus.PUBLISHED, limit=500)),
    }


def start_tiktok_oauth_flow(
    *,
    account_id: str,
    accounts_config: AccountsConfig,
    storage: WorkflowStorage,
    tiktok_client: TikTokClient,
    direct: bool = False,
) -> str:
    """Validate account_id, persist CSRF state, and return the TikTok authorize URL."""
    accounts_config.get(account_id)  # raises KeyError if unknown
    state = secrets.token_urlsafe(24)
    expires_at = (utc_now() + timedelta(minutes=15)).isoformat()
    storage.save_oauth_state(state=state, account_id=account_id, expires_at=expires_at)
    scope = "video.upload,video.publish" if direct else None
    return tiktok_client.build_authorize_url(state=state, scope=scope)


async def complete_tiktok_oauth_callback(
    *,
    code: str,
    state: str,
    storage: WorkflowStorage,
    tiktok_client: TikTokClient,
) -> dict[str, str]:
    """Validate CSRF state, exchange code for tokens, and save per-account OAuth tokens."""
    account_id = storage.consume_oauth_state(state)
    if account_id is None:
        raise ValueError("Invalid or expired OAuth state parameter.")
    token = await tiktok_client.exchange_code(account_id=account_id, code=code)
    return {
        "status": "connected",
        "account_id": account_id,
        "open_id": token.open_id,
        "scope": token.scope,
    }


def create_web_app(
    *,
    storage: WorkflowStorage,
    accounts_config: AccountsConfig,
    tiktok_client: TikTokClient,
    raw_uploads_dir: Path | None = None,
    vault_dir: Path | None = None,
    menu_engine: Any = None,
    send_menu_callback: Callable[[int, Any], Awaitable[None]] | None = None,
    auto_distributor: Any = None,
    max_upload_bytes: int = MAX_WEB_UPLOAD_BYTES,
) -> Any:
    """Create the FastAPI application (lazy-imports FastAPI for stdlib-safe tests)."""
    from fastapi import FastAPI, HTTPException, Query, Request
    from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

    app = FastAPI(title="TikTok Multi-Agent Workflow", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    async def home() -> HTMLResponse:
        return HTMLResponse(build_home_html())

    @app.get("/privacy", response_class=HTMLResponse)
    async def privacy() -> HTMLResponse:
        return HTMLResponse(build_privacy_html())

    @app.get("/terms", response_class=HTMLResponse)
    async def terms() -> HTMLResponse:
        return HTMLResponse(build_terms_html())

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return build_health_payload(storage)

    @app.get("/auth/tiktok/start/{account_id}")
    async def auth_start(
        account_id: str,
        direct: bool = Query(default=False),
    ) -> RedirectResponse:
        try:
            url = start_tiktok_oauth_flow(
                account_id=account_id,
                accounts_config=accounts_config,
                storage=storage,
                tiktok_client=tiktok_client,
                direct=direct,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return RedirectResponse(url=url)

    @app.get("/auth/tiktok/callback", response_class=HTMLResponse)
    async def auth_callback(
        code: str | None = Query(default=None),
        state: str | None = Query(default=None),
        error: str | None = Query(default=None),
        error_description: str | None = Query(default=None),
    ) -> HTMLResponse:
        if error or not code or not state:
            safe_err = html.escape(error or "missing_oauth_parameters")
            safe_desc = html.escape(
                error_description
                or "Authorization did not return a code/state. Check that requested scopes are enabled in the TikTok Developer Portal."
            )
            return HTMLResponse(
                f"<html><body><h2>TikTok OAuth Error</h2>"
                f"<p><strong>Error:</strong> <code>{safe_err}</code></p>"
                f"<p>{safe_desc}</p>"
                f"<p>If the error mentions <code>scope</code>, ensure <code>video.upload</code> "
                f"(and <code>video.publish</code> if using Direct Post) is enabled for your app "
                f"in the TikTok Developer Portal.</p></body></html>",
                status_code=400,
            )
        try:
            result = await complete_tiktok_oauth_callback(
                code=code,
                state=state,
                storage=storage,
                tiktok_client=tiktok_client,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        safe_account_id = html.escape(str(result["account_id"]))
        safe_scope = html.escape(str(result["scope"]))
        return HTMLResponse(
            f"<html><body><h2>TikTok Account Connected</h2>"
            f"<p>Account <strong>{safe_account_id}</strong> is now authorized for "
            f"TikTok Drafts / Inbox uploads (scope: {safe_scope}).</p>"
            f"<p>You can close this tab and return to Telegram.</p></body></html>"
        )

    @app.get("/upload/{token}", response_class=HTMLResponse)
    async def upload_form(token: str) -> HTMLResponse:
        if storage.get_upload_token(token) is None:
            return HTMLResponse(
                "<html><body style='font-family:system-ui,sans-serif;max-width:520px;margin:48px auto;padding:0 16px'>"
                "<h2>Upload Link Expired or Invalid</h2>"
                "<p>Send <code>/upload</code> in your Telegram bot chat to get a fresh private upload link.</p>"
                "</body></html>",
                status_code=403,
            )
        max_mb = max(1, max_upload_bytes // (1024 * 1024))
        return HTMLResponse(build_upload_page_html(token, max_mb=max_mb))

    async def upload_video(token: str, request: FastAPIRequest) -> dict[str, Any]:
        if storage.get_upload_token(token) is None:
            raise HTTPException(
                status_code=403,
                detail="Invalid or expired upload link. Run /upload in Telegram for a fresh link.",
            )
        if raw_uploads_dir is None or menu_engine is None:
            raise HTTPException(status_code=503, detail="Web upload handler is not configured.")

        content_length_raw = request.headers.get("content-length")
        if content_length_raw:
            try:
                if int(content_length_raw) > max_upload_bytes:
                    max_mb = max(1, max_upload_bytes // (1024 * 1024))
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds the {max_mb} MB upload limit.",
                    )
            except ValueError:
                pass

        ext = sanitize_video_extension(request.headers.get("x-upload-filename"))
        raw_uploads_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_uploads_dir / f"{uuid.uuid4().hex[:12]}{ext}"

        total_bytes = 0
        try:
            with raw_path.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Video exceeds the {max(1, max_upload_bytes // (1024 * 1024))} MB upload limit.",
                        )
                    fh.write(chunk)
        except HTTPException:
            raw_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            raw_path.unlink(missing_ok=True)
            logger.exception("Web upload stream failed")
            raise HTTPException(status_code=500, detail=f"Upload interrupted: {exc}") from exc

        if total_bytes == 0:
            raw_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Empty upload payload.")

        try:
            return await complete_web_video_upload(
                token=token,
                raw_path=raw_path,
                storage=storage,
                menu_engine=menu_engine,
                send_menu_callback=send_menu_callback,
            )
        except ValueError as exc:
            raw_path.unlink(missing_ok=True)
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raw_path.unlink(missing_ok=True)
            logger.exception("Failed finishing web video upload")
            raise HTTPException(status_code=500, detail=f"Failed to start video session: {exc}") from exc

    upload_video.__annotations__ = {
        "token": str,
        "request": Request,
        "return": dict[str, Any],
    }
    app.post("/upload/{token}")(upload_video)

    async def ingest_video_hub(request: FastAPIRequest) -> dict[str, Any]:
        """Receive a verified MP4 directly from Video Hub and auto-schedule all 3 TikTok accounts."""
        expected_secret = os.getenv("VIDEO_HUB_INGEST_SECRET", "").strip()
        if expected_secret:
            provided = (request.headers.get("x-ingest-secret") or "").strip()
            if not secrets.compare_digest(provided, expected_secret):
                raise HTTPException(status_code=403, detail="Invalid ingest secret.")

        if raw_uploads_dir is None or auto_distributor is None:
            raise HTTPException(status_code=503, detail="Auto-distributor is not configured.")

        title = unquote(request.headers.get("x-video-title") or "").strip() or "Video Hub Clip"
        caption_hint = unquote(request.headers.get("x-caption-hint") or "").strip()
        ext = sanitize_video_extension(request.headers.get("x-upload-filename") or "video.mp4")

        raw_uploads_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_uploads_dir / f"vhub_{uuid.uuid4().hex[:12]}{ext}"

        total_bytes = 0
        try:
            with raw_path.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > max_upload_bytes:
                        raise HTTPException(status_code=413, detail="Video exceeds upload limit.")
                    fh.write(chunk)
        except HTTPException:
            raw_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            raw_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"Ingest stream failed: {exc}") from exc

        if total_bytes == 0:
            raw_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Empty video payload.")

        async def _run_auto_schedule() -> None:
            try:
                await auto_distributor.ingest_and_schedule(
                    source_path=raw_path,
                    title=title,
                    caption_hint=caption_hint,
                    source_label="Video Hub",
                )
            except Exception:
                logger.exception("Background Video Hub auto-schedule failed for %s", title)

        asyncio.create_task(_run_auto_schedule())
        return {
            "status": "accepted",
            "title": title,
            "bytes_received": total_bytes,
            "accounts_scheduled": len(accounts_config.accounts),
        }

    ingest_video_hub.__annotations__ = {
        "request": Request,
        "return": dict[str, Any],
    }
    app.post("/api/ingest/video-hub", status_code=202)(ingest_video_hub)

    def _list_account_vault_items(account_id: str) -> list[dict[str, Any]]:
        if vault_dir is None:
            return []
        acc_dir = vault_dir / account_id
        if not acc_dir.exists():
            return []
        items: list[dict[str, Any]] = []
        for mp4 in sorted(acc_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
            meta_file = mp4.with_suffix(".json")
            meta: dict[str, Any] = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            items.append(
                {
                    "job_id": meta.get("job_id") or mp4.stem,
                    "account_id": account_id,
                    "account_name": meta.get("account_name")
                    or (accounts_config.get(account_id).display_name if account_id in accounts_config.accounts else account_id),
                    "filename": mp4.name,
                    "title": meta.get("title") or mp4.stem,
                    "header_title": meta.get("header_title") or "",
                    "caption": meta.get("caption") or "",
                    "hashtags": meta.get("hashtags") or [],
                    "speed": meta.get("speed", 1.0),
                    "speed_label": meta.get("speed_label") or "normal (1.00x)",
                    "lighting_filter": meta.get("lighting_filter") or "",
                    "duration_sec": meta.get("duration_sec", 0.0),
                    "file_size_bytes": mp4.stat().st_size,
                    "scheduled_at": meta.get("scheduled_at") or "",
                    "pushed_to_drafts": bool(meta.get("pushed_to_drafts", False)),
                    "pushed_at": meta.get("pushed_at") or "",
                    "created_at": meta.get("created_at") or "",
                    "video_url": f"/vault/media/{account_id}/{mp4.name}",
                }
            )
        return items

    @app.get("/api/vault")
    async def api_list_all_vaults() -> dict[str, Any]:
        vaults = []
        for acc_id, prof in accounts_config.accounts.items():
            items = _list_account_vault_items(acc_id)
            vaults.append(
                {
                    "account_id": acc_id,
                    "display_name": prof.display_name,
                    "count": len(items),
                    "videos": items,
                }
            )
        return {"vaults": vaults}

    @app.get("/api/vault/{account_id}")
    async def api_list_account_vault(account_id: str) -> dict[str, Any]:
        if account_id not in accounts_config.accounts:
            raise HTTPException(status_code=404, detail="Unknown account_id")
        prof = accounts_config.get(account_id)
        items = _list_account_vault_items(account_id)
        return {
            "account_id": account_id,
            "display_name": prof.display_name,
            "count": len(items),
            "videos": items,
        }

    @app.get("/vault/media/{account_id}/{filename}")
    async def serve_vault_media(account_id: str, filename: str) -> FileResponse:
        if vault_dir is None or account_id not in accounts_config.accounts:
            raise HTTPException(status_code=404, detail="Vault not found")
        safe_name = Path(filename).name
        target = vault_dir / account_id / safe_name
        if not target.exists() or target.suffix.lower() != ".mp4":
            raise HTTPException(status_code=404, detail="Vault video not found")
        return FileResponse(path=str(target), media_type="video/mp4", filename=safe_name)

    @app.delete("/api/vault/{account_id}/{filename}")
    async def delete_vault_media(account_id: str, filename: str) -> dict[str, bool]:
        if vault_dir is None or account_id not in accounts_config.accounts:
            raise HTTPException(status_code=404, detail="Vault not found")
        safe_name = Path(filename).name
        target = vault_dir / account_id / safe_name
        if not target.exists():
            raise HTTPException(status_code=404, detail="Vault video not found")
        target.unlink(missing_ok=True)
        target.with_suffix(".json").unlink(missing_ok=True)
        return {"deleted": True}

    @app.get("/vault", response_class=HTMLResponse)
    async def vault_dashboard() -> HTMLResponse:
        sections: list[str] = []
        for acc_id, prof in accounts_config.accounts.items():
            items = _list_account_vault_items(acc_id)
            cards_html = ""
            if not items:
                cards_html = "<div class='empty'>No altered videos stored in this account vault yet.</div>"
            else:
                cards = []
                for it in items:
                    safe_title = html.escape(str(it["title"]))
                    safe_header = html.escape(str(it["header_title"]))
                    safe_cap = html.escape(str(it["caption"]))
                    safe_tags = html.escape(" ".join(it["hashtags"]))
                    safe_speed = html.escape(str(it["speed_label"]))
                    safe_filter = html.escape(str(it["lighting_filter"]))
                    vurl = html.escape(str(it["video_url"]))
                    dur = float(it.get("duration_sec") or 0.0)
                    mb = float(it.get("file_size_bytes") or 0) / (1024 * 1024)
                    status_badge = (
                        "<span class='b ok'>IN DRAFTS</span>"
                        if it.get("pushed_to_drafts")
                        else "<span class='b wait'>QUEUED (2M)</span>"
                    )
                    cards.append(
                        f"<div class='card'>"
                        f"<video src='{vurl}' controls playsinline preload='metadata'></video>"
                        f"<div class='meta'>"
                        f"<div class='badges'>{status_badge}<span class='b'>{safe_speed}</span>"
                        f"<span class='b'>{dur:.1f}s</span>"
                        f"<span class='b'>{safe_filter}</span></div>"
                        f"<h3>{safe_title}</h3>"
                        f"<div class='hdr'>Bubble: {safe_header}</div>"
                        f"<p>{safe_cap}</p>"
                        f"<div class='tags'>{safe_tags}</div>"
                        f"<div class='actions'><a href='{vurl}' download>Download MP4 ({mb:.1f} MB)</a></div>"
                        f"</div></div>"
                    )
                cards_html = f"<div class='grid'>{''.join(cards)}</div>"
            sections.append(
                f"<section><h2>{html.escape(prof.display_name)} <span>({html.escape(acc_id)} · {len(items)} videos)</span></h2>"
                f"{cards_html}</section>"
            )

        page = (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>GodSpeedVideo — Account Vaults</title>"
            "<style>"
            "body{margin:0;padding:28px 20px;font-family:system-ui,-apple-system,sans-serif;background:#070b14;color:#e2e8f0}"
            "h1{margin:0 0 6px;font-size:24px;color:#38bdf8} .sub{color:#94a3b8;margin:0 0 28px;font-size:14px}"
            "section{margin-bottom:36px} h2{font-size:18px;margin:0 0 14px;color:#f8fafc;border-bottom:1px solid #1e293b;padding-bottom:8px}"
            "h2 span{font-size:13px;color:#94a3b8;font-weight:500}"
            ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:16px}"
            ".card{background:#0f172a;border:1px solid #1e293b;border-radius:16px;overflow:hidden;display:flex;flex-direction:column}"
            "video{width:100%;aspect-ratio:9/16;background:#020617;object-fit:cover}"
            ".meta{padding:12px 14px;display:flex;flex-direction:column;gap:6px}"
            ".badges{display:flex;flex-wrap:wrap;gap:6px} .b{font-size:11px;background:#1e293b;color:#7dd3fc;padding:2px 8px;border-radius:999px} .b.ok{background:#10b98126;color:#34d399} .b.wait{background:#f59e0b26;color:#fbbf24}"
            "h3{margin:2px 0 0;font-size:14px;color:#f8fafc} .hdr{font-size:12px;color:#fbbf24}"
            "p{margin:0;font-size:12px;color:#cbd5e1;line-height:1.4} .tags{font-size:11px;color:#34d399;word-break:break-word}"
            ".actions a{display:inline-block;margin-top:6px;padding:7px 12px;border-radius:10px;background:#10b98122;color:#34d399;border:1px solid #10b98155;text-decoration:none;font-size:12px;font-weight:600}"
            ".empty{padding:20px;border-radius:12px;border:1px dashed #334155;color:#64748b;font-size:13px}"
            "</style></head><body>"
            "<h1>GodSpeedVideo — Per-Account Video Vaults</h1>"
            "<p class='sub'>Each TikTok account has its own persistent vault storing every slightly altered variant (unique speed, lighting filter, white-bubble header, caption &amp; hashtags).</p>"
            + "".join(sections)
            + "</body></html>"
        )
        return HTMLResponse(page)

    return app
