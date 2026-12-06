"""Tests for the 24/7 DraftScheduler dispatch loop, retries, and Telegram notifications."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from tiktok_workflow.config import load_accounts_config
from tiktok_workflow.models import JobStatus, OAuthTokenRecord, PublishTarget, VideoJob, utc_now
from tiktok_workflow.scheduler import DraftScheduler, format_inbox_ready_notification
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.tiktok_client import HttpResponse, TikTokAPIError, TikTokClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ScriptedTransport:
    def __init__(self, responses: list[HttpResponse]) -> None:
        self.responses = list(responses)

    async def request(self, method: str, url: str, **kwargs: object) -> HttpResponse:
        return self.responses.pop(0)


class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    async def test_scheduler_uploads_due_job_and_sends_copyable_caption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                now = utc_now()
                storage.save_oauth_token(
                    OAuthTokenRecord(
                        account_id="face_a",
                        open_id="open_a",
                        access_token="act_valid",
                        refresh_token="rft_valid",
                        expires_at=(now + timedelta(hours=2)).isoformat(),
                        refresh_expires_at=(now + timedelta(days=30)).isoformat(),
                        scope="video.upload",
                    )
                )

                rendered_file = Path(tmp) / "rendered_a.mp4"
                rendered_file.write_bytes(b"mp4bytes")

                due_job = VideoJob(
                    job_id="job_1",
                    batch_id="b1",
                    chat_id=999,
                    user_id=888,
                    account_id="face_a",
                    source_video_path="raw.mp4",
                    rendered_video_path=str(rendered_file),
                    theme_id="warm_cinematic",
                    edit_plan_json="{}",
                    caption="My ready-to-copy caption!",
                    hashtags=["#storytime", "#realtalk"],
                    status=JobStatus.APPROVED,
                    scheduled_at=(now - timedelta(seconds=10)).isoformat(),
                )
                storage.save_job(due_job)

                transport = ScriptedTransport(
                    [
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {
                                        "publish_id": "pub_inbox_1",
                                        "upload_url": "https://upload.example/1",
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
                                    "data": {"status": "SEND_TO_USER_INBOX"},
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
                )

                notifications: list[tuple[int, str]] = []

                async def notify(chat_id: int, text: str) -> None:
                    notifications.append((chat_id, text))

                scheduler = DraftScheduler(
                    storage=storage,
                    accounts_config=cfg,
                    tiktok_client=client,
                    notify_callback=notify,
                    max_retries=2,
                )
                processed = await scheduler.run_once(now=now)
                self.assertEqual(len(processed), 1)
                self.assertEqual(processed[0].status, JobStatus.SENT_TO_INBOX)
                self.assertEqual(processed[0].publish_id, "pub_inbox_1")

                self.assertEqual(len(notifications), 1)
                chat_id, msg = notifications[0]
                self.assertEqual(chat_id, 999)
                self.assertIn("<pre><code>My ready-to-copy caption!", msg)
                self.assertIn("#storytime #realtalk", msg)
                self.assertIn("trending sound", msg)
                self.assertFalse(rendered_file.exists())
            finally:
                storage.close()

    async def test_notification_html_escaping_and_shared_source_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                now = utc_now()
                for acc in ("face_a", "face_b"):
                    storage.save_oauth_token(
                        OAuthTokenRecord(
                            account_id=acc,
                            open_id=f"open_{acc}",
                            access_token="act_valid",
                            refresh_token="rft_valid",
                            expires_at=(now + timedelta(hours=2)).isoformat(),
                            refresh_expires_at=(now + timedelta(days=30)).isoformat(),
                            scope="video.upload",
                        )
                    )

                shared_src = Path(tmp) / "raw_shared.mp4"
                shared_src.write_bytes(b"rawbytes")
                music_file = Path(tmp) / "music" / "Midnight_Lofi.mp3"
                music_file.parent.mkdir(parents=True, exist_ok=True)
                music_file.write_bytes(b"mp3bytes")
                rendered_a = Path(tmp) / "rendered_a.mp4"
                rendered_a.write_bytes(b"a")
                ass_a = rendered_a.with_suffix(".ass")
                ass_a.write_text("ass", encoding="utf-8")
                rendered_b = Path(tmp) / "rendered_b.mp4"
                rendered_b.write_bytes(b"b")

                job_a = VideoJob(
                    job_id="job_a",
                    batch_id="b_shared",
                    chat_id=101,
                    user_id=202,
                    account_id="face_a",
                    source_video_path=str(shared_src),
                    rendered_video_path=str(rendered_a),
                    theme_id="warm_cinematic",
                    edit_plan_json="{}",
                    caption="Angle <1> & special_test",
                    hashtags=["#storytime"],
                    status=JobStatus.APPROVED,
                    scheduled_at=(now - timedelta(seconds=10)).isoformat(),
                    music_path=str(music_file),
                )
                job_b = VideoJob(
                    job_id="job_b",
                    batch_id="b_shared",
                    chat_id=101,
                    user_id=202,
                    account_id="face_b",
                    source_video_path=str(shared_src),
                    rendered_video_path=str(rendered_b),
                    theme_id="cool_editorial",
                    edit_plan_json="{}",
                    caption="Second angle",
                    hashtags=["#hottake"],
                    status=JobStatus.APPROVED,
                    scheduled_at=(now + timedelta(hours=3)).isoformat(),
                )
                storage.save_job(job_a)
                storage.save_job(job_b)

                html_msg = format_inbox_ready_notification(job_a, cfg.get("face_a"))
                self.assertIn("<code>warm_cinematic</code>", html_msg)
                self.assertIn("<b>Music:</b> <code>Midnight Lofi</code>", html_msg)
                self.assertIn("Review your mixed audio", html_msg)
                self.assertIn("Angle &lt;1&gt; &amp; special_test", html_msg)

                html_msg_no_music = format_inbox_ready_notification(job_b, cfg.get("face_b"))
                self.assertNotIn("<b>Music:</b>", html_msg_no_music)
                self.assertIn("Pick your trending sound manually", html_msg_no_music)

                def _ok_seq(pub_id: str) -> list[HttpResponse]:
                    return [
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {"publish_id": pub_id, "upload_url": "https://up.example"},
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                        HttpResponse(status_code=201, body=b""),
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

                client = TikTokClient(
                    client_key="ck",
                    client_secret="cs",
                    redirect_uri="https://example.com/cb",
                    storage=storage,
                    transport=ScriptedTransport(_ok_seq("pub_a") + _ok_seq("pub_b")),
                    poll_interval_sec=0.01,
                )
                scheduler = DraftScheduler(
                    storage=storage,
                    accounts_config=cfg,
                    tiktok_client=client,
                )

                # First upload deletes job_a rendered files, keeps shared_src while job_b is APPROVED
                await scheduler.run_once(now=now)
                self.assertFalse(rendered_a.exists())
                self.assertFalse(ass_a.exists())
                self.assertTrue(shared_src.exists())

                # Second upload deletes job_b rendered file AND shared_src, but preserves reusable music file
                await scheduler.run_once(now=now + timedelta(hours=4))
                self.assertFalse(rendered_b.exists())
                self.assertFalse(shared_src.exists())
                self.assertTrue(music_file.exists())
            finally:
                storage.close()

    async def test_scheduler_auth_error_fails_fast_and_transient_error_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                now = utc_now()
                # Missing OAuth token triggers TikTokAuthError -> fail fast immediately with OAuth URL
                rendered_file = Path(tmp) / "rendered_b.mp4"
                rendered_file.write_bytes(b"mp4bytes")

                job = VideoJob(
                    job_id="job_fail_auth",
                    batch_id="b2",
                    chat_id=999,
                    user_id=888,
                    account_id="face_b",
                    source_video_path="raw.mp4",
                    rendered_video_path=str(rendered_file),
                    theme_id="bold_pop",
                    edit_plan_json="{}",
                    caption="Test auth fail",
                    hashtags=["#fyp"],
                    status=JobStatus.APPROVED,
                    scheduled_at=(now - timedelta(seconds=5)).isoformat(),
                )
                storage.save_job(job)

                client = TikTokClient(
                    client_key="ck",
                    client_secret="cs",
                    redirect_uri="https://example.com/cb",
                    storage=storage,
                    transport=ScriptedTransport([]),
                )
                alerts: list[str] = []

                async def notify(chat_id: int, text: str) -> None:
                    alerts.append(text)

                scheduler = DraftScheduler(
                    storage=storage,
                    accounts_config=cfg,
                    tiktok_client=client,
                    notify_callback=notify,
                    max_retries=2,
                    public_base_url="https://bot.example.com",
                )

                res_auth = await scheduler.run_once(now=now)
                self.assertEqual(res_auth[0].status, JobStatus.FAILED)
                self.assertEqual(res_auth[0].retry_count, 1)
                self.assertEqual(len(alerts), 1)
                self.assertIn("Failed", alerts[0])
                self.assertIn("https://bot.example.com/auth/tiktok/start/face_b", alerts[0])

                # Transient TikTokAPIError (HTTP 500) retries up to max_retries then marks FAILED
                storage.save_oauth_token(
                    OAuthTokenRecord(
                        account_id="face_a",
                        open_id="open_a",
                        access_token="act_ok",
                        refresh_token="rft_ok",
                        expires_at=(now + timedelta(hours=2)).isoformat(),
                        refresh_expires_at=(now + timedelta(days=30)).isoformat(),
                        scope="video.upload",
                    )
                )
                rendered_a = Path(tmp) / "rendered_a.mp4"
                rendered_a.write_bytes(b"mp4bytes")
                job_api = VideoJob(
                    job_id="job_fail_api",
                    batch_id="b3",
                    chat_id=999,
                    user_id=888,
                    account_id="face_a",
                    source_video_path="raw_a.mp4",
                    rendered_video_path=str(rendered_a),
                    theme_id="warm_cinematic",
                    edit_plan_json="{}",
                    caption="Test transient fail",
                    hashtags=["#storytime"],
                    status=JobStatus.APPROVED,
                    scheduled_at=(now - timedelta(seconds=5)).isoformat(),
                )
                storage.save_job(job_api)

                err_transport = ScriptedTransport(
                    [
                        HttpResponse(
                            status_code=500,
                            body=json.dumps({"error": {"code": "internal_error", "message": "Temporary"}}).encode(),
                        ),
                        HttpResponse(
                            status_code=500,
                            body=json.dumps({"error": {"code": "internal_error", "message": "Temporary"}}).encode(),
                        ),
                    ]
                )
                scheduler.tiktok_client = TikTokClient(
                    client_key="ck",
                    client_secret="cs",
                    redirect_uri="https://example.com/cb",
                    storage=storage,
                    transport=err_transport,
                )

                alerts.clear()
                res1 = await scheduler.run_once(now=now)
                self.assertEqual(res1[0].status, JobStatus.APPROVED)
                self.assertEqual(res1[0].retry_count, 1)
                self.assertEqual(alerts, [])

                res2 = await scheduler.run_once(now=now + timedelta(minutes=10))
                self.assertEqual(res2[0].status, JobStatus.FAILED)
                self.assertEqual(res2[0].retry_count, 2)
                self.assertEqual(len(alerts), 1)
                self.assertIn("Failed", alerts[0])
            finally:
                storage.close()

    async def test_direct_without_publish_scope_falls_back_to_inbox_and_lock_prevents_double_run(self) -> None:
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                now = utc_now()
                storage.save_oauth_token(
                    OAuthTokenRecord(
                        account_id="account_c",
                        open_id="open_c",
                        access_token="act_up",
                        refresh_token="rft_up",
                        expires_at=(now + timedelta(hours=2)).isoformat(),
                        refresh_expires_at=(now + timedelta(days=30)).isoformat(),
                        scope="video.upload",  # no video.publish
                    )
                )
                rendered = Path(tmp) / "c.mp4"
                rendered.write_bytes(b"mp4bytes")
                job = VideoJob(
                    job_id="job_fb_1",
                    batch_id="b_fb",
                    chat_id=321,
                    user_id=654,
                    account_id="account_c",
                    source_video_path="raw_c.mp4",
                    rendered_video_path=str(rendered),
                    theme_id="cool_editorial",
                    edit_plan_json="{}",
                    caption="Fallback test",
                    hashtags=["#tech"],
                    status=JobStatus.APPROVED,
                    scheduled_at=(now - timedelta(seconds=5)).isoformat(),
                    publish_target=PublishTarget.DIRECT,
                    edit_style="edit",
                )
                storage.save_job(job)

                transport = ScriptedTransport(
                    [
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {"publish_id": "pub_inbox_fb", "upload_url": "https://up.example/fb"},
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                        HttpResponse(status_code=201, body=b""),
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
                    client_key="ck",
                    client_secret="cs",
                    redirect_uri="https://example.com/cb",
                    storage=storage,
                    transport=transport,
                    poll_interval_sec=0.01,
                )
                notes: list[str] = []

                async def notify(chat_id: int, text: str) -> None:
                    notes.append(text)

                scheduler = DraftScheduler(
                    storage=storage,
                    accounts_config=cfg,
                    tiktok_client=client,
                    notify_callback=notify,
                    public_base_url="https://bot.example.com",
                )

                r1, r2 = await asyncio.gather(
                    scheduler.run_once(now=now),
                    scheduler.run_once(now=now),
                )
                total_processed = r1 + r2
                self.assertEqual(len(total_processed), 1)
                self.assertEqual(total_processed[0].status, JobStatus.SENT_TO_INBOX)
                self.assertEqual(total_processed[0].publish_id, "pub_inbox_fb")
                self.assertEqual(len(notes), 1)
                self.assertIn("lacks 'video.publish'", notes[0])
                self.assertIn("https://bot.example.com/auth/tiktok/start/account_c", notes[0])
            finally:
                storage.close()

    async def test_scheduler_dispatches_direct_post_and_notifies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                now = utc_now()
                storage.save_oauth_token(
                    OAuthTokenRecord(
                        account_id="face_b",
                        open_id="open_b",
                        access_token="act_pub",
                        refresh_token="rft_pub",
                        expires_at=(now + timedelta(hours=2)).isoformat(),
                        refresh_expires_at=(now + timedelta(days=30)).isoformat(),
                        scope="video.upload,video.publish",
                    )
                )

                rendered_file = Path(tmp) / "direct_b.mp4"
                rendered_file.write_bytes(b"mp4bytes")
                job = VideoJob(
                    job_id="job_direct_1",
                    batch_id="b_direct",
                    chat_id=555,
                    user_id=666,
                    account_id="face_b",
                    source_video_path="raw_d.mp4",
                    rendered_video_path=str(rendered_file),
                    theme_id="bold_pop",
                    edit_plan_json="{}",
                    caption="Direct post straight to account!",
                    hashtags=["#fyp"],
                    status=JobStatus.APPROVED,
                    scheduled_at=(now - timedelta(seconds=5)).isoformat(),
                    publish_target=PublishTarget.DIRECT,
                )
                storage.save_job(job)

                transport = ScriptedTransport(
                    [
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {"privacy_level_options": ["PUBLIC_TO_EVERYONE"]},
                                    "error": {"code": "ok", "message": ""},
                                }
                            ).encode(),
                        ),
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {
                                        "publish_id": "pub_direct_99",
                                        "upload_url": "https://upload.example/direct",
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
                notifications: list[tuple[int, str]] = []

                async def notify(chat_id: int, text: str) -> None:
                    notifications.append((chat_id, text))

                scheduler = DraftScheduler(
                    storage=storage,
                    accounts_config=cfg,
                    tiktok_client=client,
                    notify_callback=notify,
                )
                processed = await scheduler.run_once(now=now)
                self.assertEqual(len(processed), 1)
                self.assertEqual(processed[0].status, JobStatus.PUBLISHED)
                self.assertEqual(processed[0].publish_id, "pub_direct_99")
                self.assertFalse(rendered_file.exists())
                self.assertEqual(len(notifications), 1)
                self.assertIn("Posted Directly to TikTok!", notifications[0][1])
                self.assertIn("Direct post straight to account!", notifications[0][1])
            finally:
                storage.close()


if __name__ == "__main__":
    unittest.main()
