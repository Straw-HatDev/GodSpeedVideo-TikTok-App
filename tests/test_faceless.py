"""Tests for Quantum Carrot faceless narrated clip generation, FFmpeg composition, and menus."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from tiktok_workflow.agents import AgentOrchestrator, RuleBasedAIProvider
from tiktok_workflow.config import load_accounts_config
from tiktok_workflow.faceless import (
    TRENDING_HOOK_FORMATS,
    FacelessPlan,
    FacelessScene,
    RuleBasedFacelessGenerator,
    build_faceless_ffmpeg_command,
    build_scene_subtitles_and_overlays,
    read_wav_duration,
    write_silent_wav,
    write_solid_png,
    write_wav_bytes,
)
from tiktok_workflow.models import JobStatus, OAuthTokenRecord, SessionStep, TelegramSession, VideoJob, utc_now
from tiktok_workflow.music import MusicLibrary
from tiktok_workflow.scheduler import DraftScheduler
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.telegram_menus import MenuEngine
from tiktok_workflow.tiktok_client import HttpResponse, TikTokClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ScriptedTransport:
    def __init__(self, responses: list[HttpResponse]) -> None:
        self.responses = list(responses)

    async def request(self, method: str, url: str, **kwargs: object) -> HttpResponse:
        return self.responses.pop(0)


class FacelessSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")

    def test_wav_helpers_and_scene_cues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pcm_wav = tmp_path / "pcm.wav"
            # 1 second of 24kHz mono 16-bit PCM = 48000 bytes
            write_wav_bytes(b"\x00\x00" * 24000, pcm_wav, sample_rate=24000)
            self.assertAlmostEqual(read_wav_duration(pcm_wav), 1.0, places=2)

            # RIFF header preserved directly
            riff_copy = tmp_path / "riff.wav"
            write_wav_bytes(pcm_wav.read_bytes(), riff_copy)
            self.assertEqual(riff_copy.read_bytes()[:4], b"RIFF")
            self.assertAlmostEqual(read_wav_duration(riff_copy), 1.0, places=2)

            # Solid PNG writer produces valid PNG signature
            png_path = write_solid_png(tmp_path / "frame.png")
            self.assertEqual(png_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

        scenes = [
            FacelessScene(
                narration="Most advice about focus is completely backwards right now.",
                visual_prompt="Vertical moody studio, no text",
                motion="zoom_in",
                overlay_text="STOP DOING THIS",
                overlay_position="top_hook",
                duration_sec=3.0,
            ),
            FacelessScene(
                narration="Flip one tiny lever early and everything compounds.",
                visual_prompt="Vertical golden light, no text",
                motion="pan_left",
                duration_sec=3.0,
            ),
        ]
        overlays, subtitles = build_scene_subtitles_and_overlays(scenes)
        self.assertEqual(len(overlays), 1)
        self.assertEqual(overlays[0].text, "STOP DOING THIS")
        self.assertAlmostEqual(overlays[0].start_sec, 0.0)
        self.assertGreaterEqual(len(subtitles), 3)
        self.assertAlmostEqual(subtitles[0].start_sec, 0.0)
        self.assertAlmostEqual(subtitles[-1].end_sec, 6.0)

    def test_build_faceless_ffmpeg_command_motions_and_music_mix(self) -> None:
        scenes = [
            FacelessScene(
                narration="Beat 1",
                visual_prompt="p1",
                motion="zoom_in",
                effect="vibrant_pop",
                image_path="scene_0.png",
                audio_path="scene_0.wav",
                duration_sec=2.5,
            ),
            FacelessScene(
                narration="Beat 2",
                visual_prompt="p2",
                motion="zoom_out",
                image_path="scene_1.png",
                audio_path="scene_1.wav",
                duration_sec=2.5,
            ),
            FacelessScene(
                narration="Beat 3",
                visual_prompt="p3",
                motion="pan_left",
                image_path="scene_2.png",
                audio_path="scene_2.wav",
                duration_sec=2.5,
            ),
            FacelessScene(
                narration="Beat 4",
                visual_prompt="p4",
                motion="pan_right",
                image_path="scene_3.png",
                audio_path="scene_3.wav",
                duration_sec=2.5,
            ),
            FacelessScene(
                narration="Beat 5",
                visual_prompt="p5",
                motion="drift_up",
                image_path="scene_4.png",
                audio_path="scene_4.wav",
                duration_sec=2.5,
            ),
        ]
        plan = FacelessPlan(
            account_id="face_b",
            theme_id="bold_pop",
            title="Test",
            hook_style="anti_guru",
            voice_name="Fenrir",
            scenes=scenes,
            caption="Test caption",
            hashtags=["#fyp"],
        )

        # Without music: standard loudnorm on concatenated TTS audio
        cmd_no_music = build_faceless_ffmpeg_command(plan, "out.mp4", ass_path=Path("sub.ass"))
        fc_no_music = cmd_no_music[cmd_no_music.index("-filter_complex") + 1]
        self.assertIn("concat=n=5:v=1:a=1[v_cat][a_cat]", fc_no_music)
        self.assertIn("zoompan=z='min(1.0+0.0012*on,1.18)", fc_no_music)
        self.assertIn("zoompan=z='max(1.18-0.0012*on,1.0)", fc_no_music)
        self.assertIn("crop=1080:1920:x='max(0,min(216,216*(1-t/2.500)))'", fc_no_music)
        self.assertIn("crop=1080:1920:x='max(0,min(216,216*(t/2.500)))'", fc_no_music)
        self.assertIn("crop=1080:1920:x=108:y='max(0,min(384,384*(1-t/2.500)))'", fc_no_music)
        self.assertIn("[a_cat]loudnorm=I=-14:TP=-1.5:LRA=11[aout]", fc_no_music)
        self.assertEqual(cmd_no_music[cmd_no_music.index("-filter_threads") + 1], "2")

        # With music: input index 2*5 == 10, vocal boost + afftdn + sidechain ducking
        cmd_music = build_faceless_ffmpeg_command(
            plan,
            "out_music.mp4",
            ass_path=Path("sub.ass"),
            music_path="data/music/bed.mp3",
        )
        fc_music = cmd_music[cmd_music.index("-filter_complex") + 1]
        self.assertIn("-stream_loop", cmd_music)
        self.assertIn("data/music/bed.mp3", cmd_music)
        self.assertIn("afftdn=nf=-25:tn=1", fc_music)
        self.assertIn("equalizer=f=3000:t=q:w=1.2:g=3.5", fc_music)
        self.assertIn("[10:a]aformat=sample_rates=44100:channel_layouts=stereo", fc_music)
        self.assertIn("sidechaincompress=", fc_music)
        self.assertIn("amix=inputs=2:duration=first:dropout_transition=2:normalize=0", fc_music)

    def test_sqlite_migration_adds_faceless_session_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_pre_faceless.db"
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
                    music_path TEXT,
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
                    selected_music_path TEXT,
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
                    session_id="sess_fl",
                    chat_id=10,
                    user_id=20,
                    source_video_path="",
                    target_selection="face_b",
                    state=SessionStep.SELECT_FACELESS_STYLE,
                    session_mode="faceless",
                    faceless_topic="focus traps",
                    faceless_hook_style="anti_guru",
                )
                storage.save_session(sess)
                loaded = storage.get_session("sess_fl")
                assert loaded is not None
                self.assertEqual(loaded.session_mode, "faceless")
                self.assertEqual(loaded.faceless_topic, "focus traps")
                self.assertEqual(loaded.faceless_hook_style, "anti_guru")
            finally:
                storage.close()


class FacelessAsyncTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")

    async def test_rule_based_faceless_generator_and_orchestrator_rerenders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            storage = WorkflowStorage(tmp_path / "workflow.db")
            try:
                gen = RuleBasedFacelessGenerator(voice_name="Aoede")
                assets_dir = tmp_path / "assets"
                plan = await gen.generate_plan(
                    account=self.cfg.get("face_b"),
                    assets_dir=assets_dir,
                    hook_style="shock_stat",
                    topic="deep work habits",
                    theme_override="neon_highlight",
                    synthesize_assets=True,
                )
                self.assertEqual(plan.mode, "faceless")
                self.assertEqual(plan.theme_id, "neon_highlight")
                self.assertEqual(plan.voice_name, "Aoede")
                self.assertEqual(len(plan.scenes), 4)
                for scene in plan.scenes:
                    self.assertTrue(Path(scene.image_path).exists())
                    self.assertTrue(Path(scene.audio_path).exists())

                orch = AgentOrchestrator(
                    accounts_config=self.cfg,
                    ai_provider=RuleBasedAIProvider(),
                    storage=storage,
                    rendered_dir=tmp_path / "rendered",
                    faceless_generator=gen,
                    faceless_dir=tmp_path / "faceless",
                )
                job = await orch.create_and_render_faceless_job(
                    batch_id="batch_fl",
                    chat_id=1,
                    user_id=2,
                    hook_style="anti_guru",
                    topic="burnout myths",
                    music_path=str(tmp_path / "music.mp3"),
                    render=False,
                )
                self.assertEqual(job.account_id, "face_b")
                payload = json.loads(job.edit_plan_json)
                self.assertEqual(payload["mode"], "faceless")
                self.assertEqual(payload["music_path"], str(tmp_path / "music.mp3"))

                # Re-theme preserves faceless mode
                await orch.rerender_job_with_theme(job, "moody_contrast", render=False)
                self.assertEqual(storage.get_job(job.job_id).theme_id, "moody_contrast")
                self.assertEqual(json.loads(storage.get_job(job.job_id).edit_plan_json)["mode"], "faceless")

                # Re-music preserves faceless mode
                await orch.rerender_job_with_music(job, None, render=False)
                self.assertIsNone(storage.get_job(job.job_id).music_path)
                self.assertEqual(json.loads(storage.get_job(job.job_id).edit_plan_json)["mode"], "faceless")
            finally:
                storage.close()

    async def test_faceless_telegram_menu_flows_and_scheduler_dir_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            storage = WorkflowStorage(tmp_path / "workflow.db")
            try:
                music_lib = MusicLibrary(tmp_path / "music")
                music_lib.ensure_dir()
                track_path = tmp_path / "music" / "Synth_Pulse.mp3"
                track_path.write_bytes(b"mp3")
                track = music_lib.track_from_path(track_path)

                orch = AgentOrchestrator(
                    accounts_config=self.cfg,
                    ai_provider=RuleBasedAIProvider(),
                    storage=storage,
                    rendered_dir=tmp_path / "rendered",
                    faceless_generator=RuleBasedFacelessGenerator(),
                    faceless_dir=tmp_path / "faceless",
                )
                engine = MenuEngine(
                    storage=storage,
                    accounts_config=self.cfg,
                    orchestrator=orch,
                    timezone_name="UTC",
                    music_library=music_lib,
                )

                # Flow 1: /faceless without topic -> pick trending_auto -> theme -> music -> schedule -> review
                sess, style_menu = engine.start_faceless_session(chat_id=10, user_id=20)
                self.assertEqual(sess.state, SessionStep.SELECT_FACELESS_STYLE)
                self.assertIn("Faceless Narrated Clip Studio", style_menu.text)
                for row in style_menu.buttons:
                    for btn in row:
                        self.assertLessEqual(len(btn.callback_data.encode("utf-8")), 64)
                for style_id in TRENDING_HOOK_FORMATS:
                    self.assertTrue(
                        any(btn.callback_data == f"fls:{sess.session_id}:{style_id}" for row in style_menu.buttons for btn in row)
                    )

                theme_menu = await engine.handle_callback(f"fls:{sess.session_id}:trending_auto", render=False)
                self.assertIn("Faceless Narrated Clip", theme_menu.text)

                music_menu = await engine.handle_callback(f"theme:{sess.session_id}:auto", render=False)
                self.assertIn("Background Music", music_menu.text)

                sched_menu = await engine.handle_callback(f"mus:{sess.session_id}:{track.track_id}", render=False)
                self.assertIn("Synth Pulse", sched_menu.text)

                review = await engine.handle_callback(f"sched:{sess.session_id}:now", render=False)
                self.assertEqual(len(review.jobs), 1)
                job = review.jobs[0]
                self.assertEqual(job.account_id, "face_b")
                self.assertEqual(job.music_path, str(track_path))
                self.assertIn("Quantum Carrot", review.text)

                # Flow 2: Custom topic via button + text input
                sess2, _ = engine.start_faceless_session(chat_id=11, user_id=21)
                prompt_topic = await engine.handle_callback(f"fls:{sess2.session_id}:custom", render=False)
                self.assertIn("Send your topic", prompt_topic.text)
                theme_menu2 = await engine.handle_text_input(
                    chat_id=11,
                    text="why silent habits beat motivation",
                    render=False,
                )
                self.assertIsNotNone(theme_menu2)
                assert theme_menu2 is not None
                self.assertIn("why silent habits beat motivation", theme_menu2.text)

                # Flow 3: /faceless <topic> skips directly to Theme picker
                sess3, theme_menu3 = engine.start_faceless_session(
                    chat_id=12,
                    user_id=22,
                    topic="3 weird coding tricks",
                )
                self.assertEqual(sess3.state, SessionStep.SELECT_THEME)
                self.assertIn("3 weird coding tricks", theme_menu3.text)

                # Scheduler cleanup removes faceless asset dir but preserves reusable music track
                now = utc_now()
                storage.save_oauth_token(
                    OAuthTokenRecord(
                        account_id="face_b",
                        open_id="open_b",
                        access_token="act",
                        refresh_token="ref",
                        expires_at=(now + timedelta(hours=2)).isoformat(),
                        refresh_expires_at=(now + timedelta(days=30)).isoformat(),
                        scope="video.upload",
                    )
                )
                assets_dir = Path(job.source_video_path)
                assets_dir.mkdir(parents=True, exist_ok=True)
                write_silent_wav(assets_dir / "scene_0.wav", duration_sec=1.5)
                rendered_file = Path(job.rendered_video_path)
                rendered_file.parent.mkdir(parents=True, exist_ok=True)
                rendered_file.write_bytes(b"mp4bytes")
                job.scheduled_at = (now - timedelta(seconds=5)).isoformat()
                job.status = JobStatus.APPROVED
                storage.save_job(job)

                transport = ScriptedTransport(
                    [
                        HttpResponse(
                            status_code=200,
                            body=json.dumps(
                                {
                                    "data": {"publish_id": "pub_fl", "upload_url": "https://up.example"},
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
                scheduler = DraftScheduler(
                    storage=storage,
                    accounts_config=self.cfg,
                    tiktok_client=client,
                )
                processed = await scheduler.run_once(now=now)
                self.assertEqual(len(processed), 1)
                self.assertEqual(processed[0].status, JobStatus.SENT_TO_INBOX)
                self.assertFalse(assets_dir.exists())
                self.assertFalse(rendered_file.exists())
                self.assertTrue(track_path.exists())
            finally:
                storage.close()


if __name__ == "__main__":
    unittest.main()
