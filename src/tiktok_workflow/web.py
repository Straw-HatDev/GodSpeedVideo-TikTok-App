"""FastAPI web server providing legal pages, /health check, and TikTok OAuth v2 endpoints."""

from __future__ import annotations

import html
import secrets
from datetime import timedelta
from typing import Any

from tiktok_workflow.config import AccountsConfig
from tiktok_workflow.models import JobStatus, utc_now
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.tiktok_client import TikTokClient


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
) -> Any:
    """Create the FastAPI application (lazy-imports FastAPI for stdlib-safe tests)."""
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import HTMLResponse, RedirectResponse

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

    return app
