"""Tests for TikTok OAuth v2 token rotation, chunked Inbox upload, and OAuth state helpers."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

from tiktok_workflow.agents import AgentOrchestrator, RuleBasedAIProvider
from tiktok_workflow.config import load_accounts_config, load_settings
from tiktok_workflow.models import OAuthTokenRecord, utc_now
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.telegram_menus import MenuEngine, MenuResponse
from tiktok_workflow.tiktok_client import (
    DEFAULT_CHUNK_SIZE_BYTES,
    SINGLE_UPLOAD_LIMIT_BYTES,
    HttpResponse,
    TikTokAuthError,
    TikTokClient,
    compute_upload_chunks,
)
from tiktok_workflow.web import (
    build_home_html,
    build_privacy_html,
    build_terms_html,
    build_upload_page_html,
    complete_tiktok_oauth_callback,
    complete_web_video_upload,
    create_upload_link,
    sanitize_video_extension,
    start_tiktok_oauth_flow,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RecordingTransport:
    def __init__(self, responders: list[HttpResponse]) -> None:
        self.responders = list(responders)
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": headers,
                "data": data,
                "json_body": json_body,
                "content_len": len(content) if content is not None else None,
            }
        )
        return self.responders.pop(0)


class TikTokClientTests(unittest.IsolatedAsyncioTestCase):
    def test_compute_upload_chunks(self) -> None:
        # Under 64 MiB -> single chunk
        c_size, count, ranges = compute_upload_chunks(5_000_000)
        self.assertEqual(c_size, 5_000_000)
        self.assertEqual(count, 1)
        self.assertEqual(ranges, [(0, 4_999_999)])

        # Exact 64 MiB -> single chunk
        c_size, count, ranges = compute_upload_chunks(SINGLE_UPLOAD_LIMIT_BYTES)
        self.assertEqual(count, 1)

        # 65 MiB -> 6 chunks of 10 MiB with last chunk absorbing 15 MiB remainder
        size_65 = 65 * 1024 * 1024
        c_size, count, ranges = compute_upload_chunks(size_65)
        self.assertEqual(c_size, DEFAULT_CHUNK_SIZE_BYTES)
        self.assertEqual(count, 6)
        self.assertEqual(ranges[0], (0, 10 * 1024 * 1024 - 1))
        self.assertEqual(ranges[-1], (50 * 1024 * 1024, size_65 - 1))

    async def test_oauth_exchange_rotation_and_inbox_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                accounts_cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                video_file = Path(tmp) / "edit.mp4"
                video_bytes = b"0" * 4096
                video_file.write_bytes(video_bytes)

                transport = RecordingTransport(
                    [
                        # 1. OAuth exchange_code
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "open_id": "open_face_a",
                                    "access_token": "act_initial",
                                    "refresh_token": "rft_initial",
                                    "expires_in": 10,  # near expiry to force refresh
                                    "refresh_expires_in": 15552000,
                                    "scope": "video.upload",
                                }
                            ).encode(),
                        ),
                        # 2. Proactive refresh_access_token
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "access_token": "act_rotated",
                                    "refresh_token": "rft_rotated",
                                    "expires_in": 7200,
                                    "refresh_expires_in": 15552000,
                                    "scope": "video.upload",
                                }
                            ).encode(),
                        ),
                        # 3. Inbox init
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {
                                        "publish_id": "v_inbox_file~v2.999",
                                        "upload_url": "https://open-upload.tiktokapis.com/video/?upload_id=1",
                                    },
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                        # 4. Chunk PUT
                        HttpResponse(status_code=201, body=b""),
                        # 5. Status fetch -> PROCESSING_UPLOAD then SEND_TO_USER_INBOX
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {"status": "PROCESSING_UPLOAD"},
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {"status": "SEND_TO_USER_INBOX"},
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                    ]
                )

                client = TikTokClient(
                    client_key="my_client_key",
                    client_secret="my_client_secret",
                    redirect_uri="https://example.com/auth/tiktok/callback",
                    storage=storage,
                    transport=transport,
                    poll_interval_sec=0.01,
                    poll_timeout_sec=5.0,
                )

                # Start OAuth flow and complete callback
                auth_url = start_tiktok_oauth_flow(
                    account_id="face_a",
                    accounts_config=accounts_cfg,
                    storage=storage,
                    tiktok_client=client,
                )
                self.assertIn("client_key=my_client_key", auth_url)
                self.assertIn("scope=video.upload", auth_url)
                state_param = auth_url.split("state=")[1].split("&")[0]

                cb_res = await complete_tiktok_oauth_callback(
                    code="auth_code_123",
                    state=state_param,
                    storage=storage,
                    tiktok_client=client,
                )
                self.assertEqual(cb_res["account_id"], "face_a")

                # Force expires_at into imminent window to guarantee refresh rotation path
                rec = storage.get_oauth_token("face_a")
                rec.expires_at = (utc_now() + timedelta(seconds=30)).isoformat()
                storage.save_oauth_token(rec)

                publish_id = await client.upload_video_to_inbox("face_a", video_file)
                self.assertEqual(publish_id, "v_inbox_file~v2.999")

                # Verify rotated refresh_token overwritten in SQLite
                rotated = storage.get_oauth_token("face_a")
                self.assertEqual(rotated.access_token, "act_rotated")
                self.assertEqual(rotated.refresh_token, "rft_rotated")

                # Verify Inbox init payload contains source_info ONLY (no caption/title)
                init_call = transport.calls[2]
                self.assertIn("/v2/post/publish/inbox/video/init/", init_call["url"])
                self.assertEqual(
                    init_call["json_body"],
                    {
                        "source_info": {
                            "source": "FILE_UPLOAD",
                            "video_size": 4096,
                            "chunk_size": 4096,
                            "total_chunk_count": 1,
                        }
                    },
                )

                # Verify PUT header Content-Range
                put_call = transport.calls[3]
                self.assertEqual(put_call["method"], "PUT")
                self.assertEqual(put_call["headers"]["Content-Range"], "bytes 0-4095/4096")
                self.assertEqual(put_call["headers"]["Content-Type"], "video/mp4")

                # Verify OAuth requests used client_key (never client_id)
                self.assertEqual(transport.calls[0]["data"]["client_key"], "my_client_key")
                self.assertNotIn("client_id", transport.calls[0]["data"])
            finally:
                storage.close()

    def test_web_legal_and_home_pages(self) -> None:
        home = build_home_html()
        privacy = build_privacy_html()
        terms = build_terms_html()

        self.assertIn("TikTok Multi-Agent Drafts Workflow", home)
        self.assertIn("/privacy", home)
        self.assertIn("/terms", home)

        self.assertIn("Privacy Policy", privacy)
        self.assertIn("video.upload", privacy)
        self.assertIn("TikTok Inbox", privacy)

        self.assertIn("Terms of Service", terms)
        self.assertIn("TikTok", terms)

    async def test_direct_post_creator_info_init_and_scope_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                video_file = Path(tmp) / "direct.mp4"
                video_file.write_bytes(b"1" * 2048)

                # 1. Token without video.publish scope raises TikTokAuthError
                storage.save_oauth_token(
                    OAuthTokenRecord(
                        account_id="face_a",
                        open_id="open_a",
                        access_token="act_draft_only",
                        refresh_token="rft",
                        expires_at=(utc_now() + timedelta(hours=2)).isoformat(),
                        refresh_expires_at=(utc_now() + timedelta(days=30)).isoformat(),
                        scope="video.upload",
                    )
                )
                client_guard = TikTokClient(
                    client_key="ck",
                    client_secret="cs",
                    redirect_uri="https://example.com/cb",
                    storage=storage,
                    transport=RecordingTransport([]),
                    oauth_scope="video.upload,video.publish",
                )
                self.assertIn("video.publish", client_guard.build_authorize_url("s1"))
                with self.assertRaises(TikTokAuthError):
                    await client_guard.upload_video_direct("face_a", video_file, title="Hello")

                # 2. Token with video.publish executes creator_info -> video/init -> PUT -> status
                storage.save_oauth_token(
                    OAuthTokenRecord(
                        account_id="face_b",
                        open_id="open_b",
                        access_token="act_pub",
                        refresh_token="rft",
                        expires_at=(utc_now() + timedelta(hours=2)).isoformat(),
                        refresh_expires_at=(utc_now() + timedelta(days=30)).isoformat(),
                        scope="video.upload,video.publish",
                    )
                )
                transport = RecordingTransport(
                    [
                        # creator_info/query (unaudited fallback: only SELF_ONLY)
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {
                                        "privacy_level_options": ["SELF_ONLY"],
                                        "comment_disabled": False,
                                        "duet_disabled": True,
                                        "stitch_disabled": False,
                                    },
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                        # direct video/init
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {
                                        "publish_id": "v_pub_file~v2.123",
                                        "upload_url": "https://open-upload.tiktokapis.com/direct/1",
                                    },
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                        HttpResponse(status_code=201, body=b""),
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {"status": "PUBLISH_COMPLETE"},
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                    ]
                )
                client = TikTokClient(
                    client_key="ck",
                    client_secret="cs",
                    redirect_uri="https://example.com/cb",
                    storage=storage,
                    transport=transport,
                    poll_interval_sec=0.01,
                    oauth_scope="video.upload,video.publish",
                )
                pub_id = await client.upload_video_direct(
                    "face_b",
                    video_file,
                    title="My direct TikTok post #fyp",
                    preferred_privacy="PUBLIC_TO_EVERYONE",
                )
                self.assertEqual(pub_id, "v_pub_file~v2.123")
                self.assertIn("/v2/post/publish/creator_info/query/", transport.calls[0]["url"])
                init_call = transport.calls[1]
                self.assertIn("/v2/post/publish/video/init/", init_call["url"])
                self.assertEqual(init_call["json_body"]["post_info"]["title"], "My direct TikTok post #fyp")
                self.assertEqual(init_call["json_body"]["post_info"]["privacy_level"], "SELF_ONLY")
                self.assertTrue(init_call["json_body"]["post_info"]["disable_duet"])
            finally:
                storage.close()

    async def test_direct_post_unaudited_privacy_fallback_and_401_refresh_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                video_file = Path(tmp) / "clip.mp4"
                video_file.write_bytes(b"2" * 2048)

                storage.save_oauth_token(
                    OAuthTokenRecord(
                        account_id="face_a",
                        open_id="open_a",
                        access_token="act_stale",
                        refresh_token="rft_a",
                        expires_at=(utc_now() + timedelta(hours=2)).isoformat(),
                        refresh_expires_at=(utc_now() + timedelta(days=30)).isoformat(),
                        scope="video.upload,video.publish",
                    )
                )

                transport = RecordingTransport(
                    [
                        # 1. creator_info returns 401 access_token_invalid
                        HttpResponse(
                            status_code=401,
                            body=json.dumps(
                                {"error": {"code": "access_token_invalid", "message": "Invalid token"}}
                            ).encode(),
                        ),
                        # 2. refresh_access_token succeeds
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "access_token": "act_fresh",
                                    "refresh_token": "rft_fresh",
                                    "expires_in": 7200,
                                    "refresh_expires_in": 15552000,
                                    "scope": "video.upload,video.publish",
                                }
                            ).encode(),
                        ),
                        # 3. creator_info retry succeeds with PUBLIC_TO_EVERYONE
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {"privacy_level_options": ["PUBLIC_TO_EVERYONE", "SELF_ONLY"]},
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                        # 4. direct init rejected with unaudited_client_can_only_post_to_private_accounts
                        HttpResponse(
                            status_code=403,
                            body=json.dumps(
                                {
                                    "error": {
                                        "code": "unaudited_client_can_only_post_to_private_accounts",
                                        "message": "Unaudited client can only post to private accounts",
                                    }
                                }
                            ).encode(),
                        ),
                        # 5. direct init automatic retry with SELF_ONLY succeeds
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {
                                        "publish_id": "v_pub_self~v2.456",
                                        "upload_url": "https://open-upload.tiktokapis.com/direct/2",
                                    },
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                        HttpResponse(status_code=201, body=b""),
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {"status": "PUBLISH_COMPLETE"},
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                    ]
                )
                client = TikTokClient(
                    client_key="ck",
                    client_secret="cs",
                    redirect_uri="https://example.com/cb",
                    storage=storage,
                    transport=transport,
                    poll_interval_sec=0.01,
                    oauth_scope="video.upload,video.publish",
                )
                pub_id = await client.upload_video_direct(
                    "face_a",
                    video_file,
                    title="Auto fallback post",
                    preferred_privacy="PUBLIC_TO_EVERYONE",
                )
                self.assertEqual(pub_id, "v_pub_self~v2.456")
                self.assertEqual(client.last_direct_privacy_level, "SELF_ONLY")
                self.assertEqual(storage.get_oauth_token("face_a").access_token, "act_fresh")
                self.assertEqual(transport.calls[3]["json_body"]["post_info"]["privacy_level"], "PUBLIC_TO_EVERYONE")
                self.assertEqual(transport.calls[4]["json_body"]["post_info"]["privacy_level"], "SELF_ONLY")
            finally:
                storage.close()

    def test_oauth_scope_normalization_literal_commas_and_default_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                accounts_cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                client = TikTokClient(
                    client_key="ck_test",
                    client_secret="cs_test",
                    redirect_uri="https://example.com/auth/tiktok/callback",
                    storage=storage,
                    transport=RecordingTransport([]),
                )

                # 1. Whitespace-trimmed scopes keep literal comma (no %2C)
                custom_url = client.build_authorize_url(
                    "state_123",
                    scope="video.upload, video.publish ",
                )
                self.assertIn("scope=video.upload,video.publish&", custom_url)
                self.assertNotIn("%2C", custom_url.split("redirect_uri=")[0])

                # 2. start_tiktok_oauth_flow defaults to video.upload (Drafts), direct=True adds video.publish
                default_url = start_tiktok_oauth_flow(
                    account_id="face_a",
                    accounts_config=accounts_cfg,
                    storage=storage,
                    tiktok_client=client,
                )
                self.assertIn("scope=video.upload&", default_url)
                self.assertNotIn("video.publish", default_url)

                direct_url = start_tiktok_oauth_flow(
                    account_id="face_a",
                    accounts_config=accounts_cfg,
                    storage=storage,
                    tiktok_client=client,
                    direct=True,
                )
                self.assertIn("scope=video.upload,video.publish&", direct_url)
                self.assertNotIn("%2C", direct_url.split("redirect_uri=")[0])

                # 3. load_settings defaults tiktok_oauth_scope to video.upload when unset
                env_without_scope = {
                    k: v for k, v in os.environ.items() if k != "TIKTOK_OAUTH_SCOPE"
                }
                with patch.dict(os.environ, env_without_scope, clear=True):
                    settings = load_settings(PROJECT_ROOT / "config" / "accounts.json")
                    self.assertEqual(settings.tiktok_oauth_scope, "video.upload")
            finally:
                storage.close()

    async def test_web_upload_token_lifecycle_and_session_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            storage = WorkflowStorage(tmp_path / "workflow.db")
            try:
                cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                orchestrator = AgentOrchestrator(
                    accounts_config=cfg,
                    ai_provider=RuleBasedAIProvider(),
                    storage=storage,
                    rendered_dir=tmp_path / "rendered",
                )
                menu = MenuEngine(
                    storage=storage,
                    accounts_config=cfg,
                    orchestrator=orchestrator,
                )

                # 1. Extension sanitization allowlist
                self.assertEqual(sanitize_video_extension("My Clip.MOV"), ".mov")
                self.assertEqual(sanitize_video_extension("bad/path/virus.exe"), ".mp4")
                self.assertEqual(sanitize_video_extension(None), ".mp4")

                # 2. Generate private link and verify HTML contains token & upload endpoint
                link = create_upload_link(
                    chat_id=9988,
                    user_id=7766,
                    storage=storage,
                    public_base_url="https://bot.example.com",
                    ttl_minutes=30,
                )
                self.assertTrue(link.startswith("https://bot.example.com/upload/"))
                token = link.rsplit("/", 1)[-1]
                self.assertEqual(storage.get_upload_token(token), (9988, 7766))
                # Non-destructive check preserves token for browser reloads
                self.assertEqual(storage.get_upload_token(token), (9988, 7766))

                page_html = build_upload_page_html(token, max_mb=250)
                self.assertIn(token, page_html)
                self.assertIn("250 MB", page_html)
                self.assertIn("Array.isArray(parsed.detail)", page_html)
                import tiktok_workflow.web as web_mod
                self.assertTrue(hasattr(web_mod, "FastAPIRequest"))

                # 3. Completing upload consumes token once, creates TelegramSession, pushes menu
                raw_file = tmp_path / "large_clip.mp4"
                raw_file.write_bytes(b"fake-video-bytes")
                sent_menus: list[tuple[int, MenuResponse]] = []

                async def capture_menu(chat_id: int, resp: MenuResponse) -> None:
                    sent_menus.append((chat_id, resp))

                result = await complete_web_video_upload(
                    token=token,
                    raw_path=raw_file,
                    storage=storage,
                    menu_engine=menu,
                    send_menu_callback=capture_menu,
                    probe_duration=lambda _p: 42.5,
                )
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["duration_sec"], 42.5)
                self.assertIsNone(storage.get_upload_token(token))
                self.assertEqual(len(sent_menus), 1)
                self.assertEqual(sent_menus[0][0], 9988)
                self.assertTrue(len(sent_menus[0][1].buttons) > 0)

                sess = storage.get_session(result["session_id"])
                self.assertIsNotNone(sess)
                self.assertEqual(sess.source_video_path, str(raw_file))
                self.assertEqual(sess.video_duration_sec, 42.5)

                # 4. Replaying same token fails and cleans up duplicate file
                replay_file = tmp_path / "replay.mp4"
                replay_file.write_bytes(b"dup")
                with self.assertRaises(ValueError):
                    await complete_web_video_upload(
                        token=token,
                        raw_path=replay_file,
                        storage=storage,
                        menu_engine=menu,
                        send_menu_callback=capture_menu,
                        probe_duration=lambda _p: 10.0,
                    )
                self.assertFalse(replay_file.exists())

                # 5. Expired token is rejected
                expired_at = (utc_now() - timedelta(minutes=1)).isoformat()
                storage.save_upload_token("expired_tok", 1, 2, expired_at)
                self.assertIsNone(storage.get_upload_token("expired_tok"))
                self.assertIsNone(storage.consume_upload_token("expired_tok"))
            finally:
                storage.close()


if __name__ == "__main__":
    unittest.main()
