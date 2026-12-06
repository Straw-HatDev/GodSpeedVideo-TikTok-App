"""Tests for accounts config loading and SQLite WorkflowStorage."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from tiktok_workflow.config import AppSettings, load_accounts_config
from tiktok_workflow.models import (
    JobStatus,
    OAuthTokenRecord,
    PublishTarget,
    SessionStep,
    TelegramSession,
    TextMode,
    VideoJob,
    utc_now,
)
from tiktok_workflow.storage import WorkflowStorage


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigAndStorageTests(unittest.TestCase):
    def test_load_default_accounts_config(self) -> None:
        cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
        self.assertEqual(cfg.min_stagger_hours, 3)
        self.assertEqual(set(cfg.accounts.keys()), {"face_a", "face_b", "account_c"})

        self.assertEqual(cfg.get("face_a").short_label, "SimulaCode")
        self.assertEqual(cfg.get("face_a").text_mode, TextMode.SUBTITLES_ONLY)
        self.assertFalse(cfg.get("face_a").creative_mode)

        self.assertEqual(cfg.get("account_c").short_label, "StrawHat-dev")
        self.assertEqual(cfg.get("account_c").text_mode, TextMode.SUBTITLES_ONLY)
        self.assertFalse(cfg.get("account_c").creative_mode)

        self.assertEqual(cfg.get("face_b").short_label, "Quantum Carrot")
        self.assertEqual(cfg.get("face_b").text_mode, TextMode.SUBTITLES_ONLY)
        self.assertFalse(cfg.get("face_b").creative_mode)
        self.assertEqual(len(cfg.get("face_b").visual_theme_pool), 3)

        # Ensure all 3 accounts have disjoint visual theme pools
        pool_a = set(cfg.get("face_a").visual_theme_pool)
        pool_b = set(cfg.get("face_b").visual_theme_pool)
        pool_c = set(cfg.get("account_c").visual_theme_pool)
        self.assertEqual(pool_a & pool_c, set())
        self.assertEqual(pool_a & pool_b, set())
        self.assertEqual(pool_b & pool_c, set())

    def test_uniform_per_account_directories_created(self) -> None:
        cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
        with tempfile.TemporaryDirectory() as tmp:
            settings = AppSettings(data_dir=Path(tmp), accounts_config=cfg)
            settings.ensure_directories()
            for acc_id in ("face_a", "face_b", "account_c"):
                self.assertTrue((Path(tmp) / "rendered" / acc_id).is_dir())
                self.assertEqual(settings.account_rendered_dir(acc_id), Path(tmp) / "rendered" / acc_id)

    def test_invalid_default_theme_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "accounts.json"
            bad_data = {
                "accounts": {
                    "face_a": {
                        "account_id": "face_a",
                        "display_name": "Face A",
                        "text_mode": "caption_only",
                        "persona": "p",
                        "tone": "t",
                        "visual_theme_pool": ["warm_cinematic"],
                        "default_theme_id": "non_existent",
                        "hashtag_pool": ["#one"],
                    }
                }
            }
            bad_path.write_text(json.dumps(bad_data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_accounts_config(bad_path)

    def test_storage_token_rotation_and_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                now = utc_now()
                token1 = OAuthTokenRecord(
                    account_id="face_a",
                    open_id="open_1",
                    access_token="act_1",
                    refresh_token="rft_1",
                    expires_at=(now + timedelta(hours=2)).isoformat(),
                    refresh_expires_at=(now + timedelta(days=30)).isoformat(),
                    scope="video.upload",
                )
                storage.save_oauth_token(token1)
                self.assertEqual(storage.get_oauth_token("face_a").refresh_token, "rft_1")

                # Rotate refresh token
                token2 = OAuthTokenRecord(
                    account_id="face_a",
                    open_id="open_1",
                    access_token="act_2",
                    refresh_token="rft_2",
                    expires_at=(now + timedelta(hours=2)).isoformat(),
                    refresh_expires_at=(now + timedelta(days=30)).isoformat(),
                    scope="video.upload",
                )
                storage.save_oauth_token(token2)
                loaded = storage.get_oauth_token("face_a")
                self.assertEqual(loaded.access_token, "act_2")
                self.assertEqual(loaded.refresh_token, "rft_2")
                self.assertEqual(storage.list_connected_accounts(), ["face_a"])

                # OAuth state CSRF single-use
                storage.save_oauth_state(
                    "state_abc",
                    "face_b",
                    (now + timedelta(minutes=10)).isoformat(),
                )
                self.assertEqual(storage.consume_oauth_state("state_abc"), "face_b")
                self.assertIsNone(storage.consume_oauth_state("state_abc"))

                # Jobs due query
                due_job = VideoJob(
                    job_id="job_due",
                    batch_id="batch_1",
                    chat_id=100,
                    user_id=200,
                    account_id="face_a",
                    source_video_path="/tmp/in.mp4",
                    rendered_video_path="/tmp/out.mp4",
                    theme_id="warm_cinematic",
                    edit_plan_json="{}",
                    caption="Hello",
                    hashtags=["#storytime"],
                    status=JobStatus.APPROVED,
                    scheduled_at=(now - timedelta(minutes=1)).isoformat(),
                )
                future_job = VideoJob(
                    job_id="job_future",
                    batch_id="batch_1",
                    chat_id=100,
                    user_id=200,
                    account_id="face_b",
                    source_video_path="/tmp/in.mp4",
                    rendered_video_path="/tmp/out2.mp4",
                    theme_id="cool_editorial",
                    edit_plan_json="{}",
                    caption="World",
                    hashtags=["#hottake"],
                    status=JobStatus.APPROVED,
                    scheduled_at=(now + timedelta(hours=3)).isoformat(),
                )
                storage.save_job(due_job)
                storage.save_job(future_job)
                due = storage.get_due_jobs(now_iso=now.isoformat())
                self.assertEqual([j.job_id for j in due], ["job_due"])

                # Session persistence
                sess = TelegramSession(
                    session_id="sess1",
                    chat_id=100,
                    user_id=200,
                    source_video_path="/tmp/in.mp4",
                    state=SessionStep.SELECT_ACCOUNT,
                )
                storage.save_session(sess)
                self.assertEqual(storage.get_latest_session_for_chat(100).session_id, "sess1")
            finally:
                storage.close()

    def test_reclaim_stale_uploading_and_source_active_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                now = utc_now()
                shared_src = "/tmp/shared_clip.mp4"
                uploading_job = VideoJob(
                    job_id="job_up",
                    batch_id="batch_r",
                    chat_id=1,
                    user_id=2,
                    account_id="face_a",
                    source_video_path=shared_src,
                    rendered_video_path="/tmp/r1.mp4",
                    theme_id="warm_cinematic",
                    edit_plan_json="{}",
                    caption="Cap 1",
                    hashtags=["#one"],
                    status=JobStatus.UPLOADING,
                    scheduled_at=now.isoformat(),
                )
                sent_job = VideoJob(
                    job_id="job_sent",
                    batch_id="batch_r",
                    chat_id=1,
                    user_id=2,
                    account_id="face_b",
                    source_video_path=shared_src,
                    rendered_video_path="/tmp/r2.mp4",
                    theme_id="cool_editorial",
                    edit_plan_json="{}",
                    caption="Cap 2",
                    hashtags=["#two"],
                    status=JobStatus.SENT_TO_INBOX,
                    scheduled_at=now.isoformat(),
                )
                storage.save_job(uploading_job)
                storage.save_job(sent_job)

                self.assertTrue(storage.has_active_jobs_for_source(shared_src))
                reclaimed = storage.reclaim_stale_uploading_jobs()
                self.assertEqual(reclaimed, 1)
                self.assertEqual(storage.get_job("job_up").status, JobStatus.APPROVED)
                self.assertEqual(storage.get_job("job_sent").status, JobStatus.SENT_TO_INBOX)

                storage.update_job_status("job_up", JobStatus.SENT_TO_INBOX)
                self.assertFalse(storage.has_active_jobs_for_source(shared_src))
            finally:
                storage.close()

    def test_sqlite_migration_adds_music_columns_and_roundtrips(self) -> None:
        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            # Simulate pre-music SQLite schema without music_path / selected_music_path
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE video_jobs (
                    job_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    account_id TEXT NOT NULL,
                    source_video_path TEXT NOT NULL,
                    rendered_video_path TEXT NOT NULL,
                    theme_id TEXT NOT NULL,
                    edit_plan_json TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    hashtags_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    scheduled_at TEXT NOT NULL,
                    publish_id TEXT,
                    error_message TEXT,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE telegram_sessions (
                    session_id TEXT PRIMARY KEY,
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    source_video_path TEXT NOT NULL,
                    video_duration_sec REAL NOT NULL,
                    target_selection TEXT NOT NULL,
                    selected_theme_override TEXT,
                    scheduled_at_iso TEXT,
                    state TEXT NOT NULL,
                    active_job_ids_json TEXT NOT NULL,
                    editing_job_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.close()

            storage = WorkflowStorage(db_path)
            try:
                sess = TelegramSession(
                    session_id="sess_mig",
                    chat_id=10,
                    user_id=20,
                    source_video_path="/tmp/in.mp4",
                    edit_style="edit",
                    selected_music_path="/tmp/music/lofi.mp3",
                    state=SessionStep.SELECT_MUSIC,
                )
                storage.save_session(sess)
                loaded_sess = storage.get_session("sess_mig")
                self.assertIsNotNone(loaded_sess)
                assert loaded_sess is not None
                self.assertEqual(loaded_sess.selected_music_path, "/tmp/music/lofi.mp3")
                self.assertEqual(loaded_sess.edit_style, "edit")

                job = VideoJob(
                    job_id="job_mig",
                    batch_id="sess_mig",
                    chat_id=10,
                    user_id=20,
                    account_id="face_a",
                    source_video_path="/tmp/in.mp4",
                    rendered_video_path="/tmp/out.mp4",
                    theme_id="warm_cinematic",
                    edit_plan_json="{}",
                    caption="Migrated",
                    hashtags=["#storytime"],
                    status=JobStatus.AWAITING_REVIEW,
                    scheduled_at=utc_now().isoformat(),
                    music_path="/tmp/music/lofi.mp3",
                    publish_target=PublishTarget.DIRECT,
                    edit_style="edit",
                )
                storage.save_job(job)
                loaded_job = storage.get_job("job_mig")
                self.assertIsNotNone(loaded_job)
                assert loaded_job is not None
                self.assertEqual(loaded_job.music_path, "/tmp/music/lofi.mp3")
                self.assertEqual(loaded_job.publish_target, PublishTarget.DIRECT)
                self.assertEqual(loaded_job.edit_style, "edit")
            finally:
                storage.close()


if __name__ == "__main__":
    unittest.main()
