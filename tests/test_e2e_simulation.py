"""Complete end-to-end workflow simulation covering Standard & Edit modes, music mixing, subtitles, and TikTok delivery."""

from __future__ import annotations

import array
import asyncio
import json
import math
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from tiktok_workflow.agents import AgentOrchestrator, RuleBasedAIProvider
from tiktok_workflow.config import AppSettings, load_accounts_config
from tiktok_workflow.models import (
    EditPlan,
    JobStatus,
    OAuthTokenRecord,
    PublishTarget,
    SessionStep,
    utc_now,
)
from tiktok_workflow.music import MusicBeatAnalysis, MusicLibrary, analyze_pcm_beats
from tiktok_workflow.scheduler import DraftScheduler
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.telegram_menus import MenuEngine
from tiktok_workflow.themes import get_theme
from tiktok_workflow.tiktok_client import HttpResponse, TikTokClient
from tiktok_workflow.video_editor import build_ffmpeg_command, prepare_ass_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _synth_beat_analysis(duration_sec: float = 12.0) -> MusicBeatAnalysis:
    sr = 8000
    total_samples = int(sr * duration_sec)
    samples = array.array("h", [0] * total_samples)
    for i in range(total_samples):
        t = i / sr
        if t < 3.2:
            val = 0.04 * math.sin(2 * math.pi * 220 * t)
        else:
            beat_pos = (t - 3.2) % 0.70
            kick = math.exp(-beat_pos * 18.0) * math.sin(2 * math.pi * 72 * t)
            pad = 0.22 * math.sin(2 * math.pi * 110 * t)
            val = 0.85 * kick + pad
        samples[i] = max(-32767, min(32767, int(val * 32767)))

    analysis = analyze_pcm_beats(
        samples.tobytes(),
        sample_rate=sr,
        min_cut_interval_sec=0.55,
        target_duration_sec=duration_sec,
    )
    assert analysis is not None
    return analysis


class SimTransport:
    """Mock TikTok HTTP transport routing requests by URL for multi-scenario simulation."""

    def __init__(self, *, force_unaudited_public_reject: bool = False) -> None:
        self.force_unaudited_public_reject = force_unaudited_public_reject
        self.calls: list[dict[str, object]] = []
        self._rejected_public_once = False

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: dict[str, str] | None = None,
        json_body: dict[str, object] | None = None,
        content: bytes | None = None,
    ) -> HttpResponse:
        self.calls.append({"method": method, "url": url, "json_body": json_body, "data": data})

        if "oauth/token" in url:
            return HttpResponse(
                status_code=200,
                body=json.dumps(
                    {
                        "access_token": "act_refreshed_sim",
                        "refresh_token": "rft_refreshed_sim",
                        "expires_in": 7200,
                        "refresh_expires_in": 15552000,
                        "scope": "video.upload,video.publish",
                    }
                ).encode(),
            )
        if "creator_info/query" in url:
            return HttpResponse(
                status_code=200,
                body=json.dumps(
                    {
                        "data": {"privacy_level_options": ["PUBLIC_TO_EVERYONE", "SELF_ONLY"]},
                        "error": {"code": "ok", "message": ""},
                    }
                ).encode(),
            )
        if "inbox/video/init" in url:
            return HttpResponse(
                status_code=200,
                body=json.dumps(
                    {
                        "data": {
                            "publish_id": f"sim_inbox_{len(self.calls)}",
                            "upload_url": "https://upload.tiktok.example/inbox",
                        },
                        "error": {"code": "ok", "message": ""},
                    }
                ).encode(),
            )
        if "publish/video/init" in url:
            post_info = (json_body or {}).get("post_info", {})
            priv = post_info.get("privacy_level") if isinstance(post_info, dict) else None
            if (
                self.force_unaudited_public_reject
                and priv == "PUBLIC_TO_EVERYONE"
                and not self._rejected_public_once
            ):
                self._rejected_public_once = True
                return HttpResponse(
                    status_code=403,
                    body=json.dumps(
                        {
                            "error": {
                                "code": "unaudited_client_can_only_post_to_private_accounts",
                                "message": "Unaudited client can only post to private accounts",
                            }
                        }
                    ).encode(),
                )
            return HttpResponse(
                status_code=200,
                body=json.dumps(
                    {
                        "data": {
                            "publish_id": f"sim_direct_{len(self.calls)}",
                            "upload_url": "https://upload.tiktok.example/direct",
                        },
                        "error": {"code": "ok", "message": ""},
                    }
                ).encode(),
            )
        if "upload.tiktok.example" in url:
            return HttpResponse(status_code=201, body=b"")
        if "status/fetch" in url:
            pub_id = str((json_body or {}).get("publish_id", ""))
            st = "PUBLISH_COMPLETE" if "direct" in pub_id else "SEND_TO_USER_INBOX"
            return HttpResponse(
                status_code=200,
                body=json.dumps({"data": {"status": st}, "error": {"code": "ok", "message": ""}}).encode(),
            )
        raise AssertionError(f"Unexpected URL: {url}")


class EndToEndSimulationTests(unittest.IsolatedAsyncioTestCase):
    async def test_complete_workflow_simulation_standard_edit_music_and_delivery(self) -> None:
        beat_analysis = _synth_beat_analysis(12.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
            settings = AppSettings(
                data_dir=tmp_path,
                accounts_config=cfg,
                public_base_url="https://sim.example.com",
            )
            settings.ensure_directories()

            storage = WorkflowStorage(settings.db_path)
            try:
                music_lib = MusicLibrary(settings.music_dir)
                track_a_path = music_lib.allocate_upload_path(original_filename="hype_beat.mp3")
                track_a_path.write_bytes(b"fake-mp3-hype")
                track_a = music_lib.track_from_path(track_a_path)

                track_b_path = music_lib.allocate_upload_path(original_filename="chill_vibe.mp3")
                track_b_path.write_bytes(b"fake-mp3-chill")
                track_b = music_lib.track_from_path(track_b_path)

                raw_video = settings.raw_uploads_dir / "raw_clip.mp4"
                raw_video.write_bytes(b"fake-mp4-source")

                # Connect accounts:
                # - face_a: Drafts + Direct Post (video.upload,video.publish)
                # - account_c: Drafts only (video.upload) -> verifies automatic Drafts fallback on Direct Post
                # - face_b: Unconnected -> verifies fail-fast OAuth link alert
                now = utc_now()
                storage.save_oauth_token(
                    OAuthTokenRecord(
                        account_id="face_a",
                        open_id="open_a",
                        access_token="act_a",
                        refresh_token="rft_a",
                        expires_at=(now + timedelta(hours=2)).isoformat(),
                        refresh_expires_at=(now + timedelta(days=30)).isoformat(),
                        scope="video.upload,video.publish",
                    )
                )
                storage.save_oauth_token(
                    OAuthTokenRecord(
                        account_id="account_c",
                        open_id="open_c",
                        access_token="act_c",
                        refresh_token="rft_c",
                        expires_at=(now + timedelta(hours=2)).isoformat(),
                        refresh_expires_at=(now + timedelta(days=30)).isoformat(),
                        scope="video.upload",
                    )
                )

                orchestrator = AgentOrchestrator(
                    accounts_config=cfg,
                    ai_provider=RuleBasedAIProvider(),
                    storage=storage,
                    rendered_dir=settings.rendered_dir,
                )
                menu = MenuEngine(
                    storage=storage,
                    accounts_config=cfg,
                    orchestrator=orchestrator,
                    music_library=music_lib,
                    public_base_url=settings.public_base_url,
                )

                # ================================================================
                # SCENARIO 1: Standard mode across All 3 Accounts + Music + Drafts
                # ================================================================
                sess_std, m1 = menu.start_video_session(
                    chat_id=1001,
                    user_id=2002,
                    source_video_path=raw_video,
                    video_duration_sec=14.0,
                )
                self.assertEqual(sess_std.state, SessionStep.SELECT_ACCOUNT)
                self.assertNotIn("Unlimited Creative", m1.text)

                m2 = await menu.handle_callback(f"acct:{sess_std.session_id}:all_accounts", render=False)
                self.assertIn("Standard", m2.buttons[0][0].text)
                self.assertIn("Edit", m2.buttons[1][0].text)
                # Theme picker is completely removed
                self.assertNotIn("theme:", json.dumps([[b.callback_data for b in r] for r in m2.buttons]))

                m3 = await menu.handle_callback(f"style:{sess_std.session_id}:standard", render=False)
                self.assertIn("Background Music", m3.text)

                m4 = await menu.handle_callback(f"mus:{sess_std.session_id}:{track_a.track_id}", render=False)
                self.assertIn("Where and when should this be posted?", m4.text)

                with patch("tiktok_workflow.agents.orchestrator.analyze_music_beats", return_value=beat_analysis):
                    rev_std = await menu.handle_callback(f"sched:{sess_std.session_id}:draft", render=False)

                self.assertEqual(len(rev_std.jobs), 3)
                # AI picked 3 distinct themes, 0% hashtag overlap, uniform per-account directories
                self.assertEqual(len({j.theme_id for j in rev_std.jobs}), 3)
                tag_sets = [{t.lower() for t in j.hashtags} for j in rev_std.jobs]
                self.assertEqual(tag_sets[0] & tag_sets[1], set())
                self.assertEqual(tag_sets[0] & tag_sets[2], set())
                self.assertEqual(tag_sets[1] & tag_sets[2], set())

                for job in rev_std.jobs:
                    self.assertEqual(job.edit_style, "standard")
                    self.assertEqual(job.music_path, str(track_a_path))
                    self.assertEqual(Path(job.rendered_video_path).parent, settings.account_rendered_dir(job.account_id))
                    plan = EditPlan.from_dict(json.loads(job.edit_plan_json))
                    self.assertEqual(plan.edit_style, "standard")
                    # Standard mode does NOT apply beat-drop cuts
                    self.assertFalse(any("Beat drop hit" in s.reason for s in plan.segments))
                    self.assertGreater(len(plan.subtitles), 0)
                    self.assertEqual(plan.overlays, [])

                    # Verify ASS subtitle uses bottom black box + yellow spoken highlight
                    ass_file = tmp_path / f"sim_std_{job.account_id}.ass"
                    res_ass = prepare_ass_file(
                        plan,
                        get_theme(plan.theme_id),
                        ass_file,
                        cfg.get(job.account_id),
                        has_audio=True,
                    )
                    self.assertIsNotNone(res_ass)
                    ass_txt = ass_file.read_text(encoding="utf-8")
                    self.assertIn("Style: KaraokeSubtitle", ass_txt)
                    self.assertIn("&H0000E5FF,&H00FFFFFF,&HC0000000", ass_txt)
                    self.assertIn(r"\kf", ass_txt)

                    # Verify FFmpeg command mixes normalized music + vocals + ASS subtitles
                    cmd = build_ffmpeg_command(
                        source_path=raw_video,
                        output_path=job.rendered_video_path,
                        edit_plan=plan,
                        theme=get_theme(plan.theme_id),
                        ass_path=res_ass,
                        account_profile=cfg.get(job.account_id),
                        has_audio=True,
                        music_path=track_a_path,
                    )
                    fc = cmd[cmd.index("-filter_complex") + 1]
                    self.assertIn("volume=0.38", fc)
                    self.assertIn("aresample=44100", fc)
                    self.assertIn("ass='", fc)

                # Changing music in Standard mode keeps original non-beat segments intact
                std_job_a = rev_std.jobs[0]
                segs_before = json.loads(std_job_a.edit_plan_json)["segments"]
                with patch("tiktok_workflow.agents.orchestrator.analyze_music_beats", return_value=beat_analysis):
                    await menu.handle_callback(
                        f"setmus:{sess_std.session_id}:{std_job_a.job_id}:{track_b.track_id}",
                        render=False,
                    )
                reloaded_std_a = storage.get_job(std_job_a.job_id)
                assert reloaded_std_a is not None
                self.assertEqual(reloaded_std_a.music_path, str(track_b_path))
                self.assertEqual(json.loads(reloaded_std_a.edit_plan_json)["segments"], segs_before)

                # Simulate rendered files present on disk and approve Standard batch
                for j in menu._load_session_jobs(storage.get_session(sess_std.session_id)):  # type: ignore[arg-type]
                    Path(j.rendered_video_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(j.rendered_video_path).write_bytes(b"rendered-mp4-std")
                await menu.handle_callback(f"rev:{sess_std.session_id}:approve", render=False)

                # ================================================================
                # SCENARIO 2: Edit (Mixtape Beat-Sync) mode + Direct Post
                # ================================================================
                sess_edit, _ = menu.start_video_session(
                    chat_id=1001,
                    user_id=2002,
                    source_video_path=raw_video,
                    video_duration_sec=12.0,
                )
                await menu.handle_callback(f"acct:{sess_edit.session_id}:both_faces", render=False)
                edit_mus_menu = await menu.handle_callback(f"style:{sess_edit.session_id}:edit", render=False)
                self.assertIn("Mixtape Soundtrack", edit_mus_menu.text)
                await menu.handle_callback(f"mus:{sess_edit.session_id}:{track_a.track_id}", render=False)

                with patch("tiktok_workflow.agents.orchestrator.analyze_music_beats", return_value=beat_analysis):
                    rev_edit = await menu.handle_callback(f"sched:{sess_edit.session_id}:direct", render=False)

                self.assertEqual(len(rev_edit.jobs), 2)
                for job in rev_edit.jobs:
                    self.assertEqual(job.edit_style, "edit")
                    self.assertEqual(job.publish_target, PublishTarget.DIRECT)
                    plan = EditPlan.from_dict(json.loads(job.edit_plan_json))
                    self.assertEqual(plan.subtitles, [])
                    self.assertEqual(plan.overlays, [])
                    # Beat-synced monotonic mixtape cuts
                    self.assertGreaterEqual(len(plan.segments), 3)
                    for idx in range(1, len(plan.segments)):
                        self.assertGreaterEqual(plan.segments[idx].start_sec, plan.segments[idx - 1].end_sec)
                    self.assertTrue(any("Beat" in s.reason for s in plan.segments))

                    # Verify FFmpeg uses single-decoder low-RAM mode + mixtape music mix + no ASS
                    cmd = build_ffmpeg_command(
                        source_path=raw_video,
                        output_path=job.rendered_video_path,
                        edit_plan=plan,
                        theme=get_theme(plan.theme_id),
                        ass_path=None,
                        account_profile=cfg.get(job.account_id),
                        has_audio=True,
                        music_path=track_a_path,
                    )
                    fc = cmd[cmd.index("-filter_complex") + 1]
                    self.assertIn("trim=start=", fc)
                    self.assertIn("volume=0.92", fc)
                    self.assertIn("volume=0.18[orig_subtle]", fc)
                    self.assertNotIn("ass='", fc)

                    Path(job.rendered_video_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(job.rendered_video_path).write_bytes(b"rendered-mp4-edit")

                await menu.handle_callback(f"rev:{sess_edit.session_id}:approve", render=False)

                # ================================================================
                # SCENARIO 3: Scheduler + TikTok Delivery Verification
                # ================================================================
                transport = SimTransport(force_unaudited_public_reject=True)
                client = TikTokClient(
                    client_key="sim_key",
                    client_secret="sim_secret",
                    redirect_uri="https://sim.example.com/auth/tiktok/callback",
                    storage=storage,
                    transport=transport,
                    poll_interval_sec=0.01,
                    oauth_scope="video.upload,video.publish",
                )
                sent_notifications: list[tuple[int, str]] = []

                async def capture_notify(chat_id: int, text: str) -> None:
                    sent_notifications.append((chat_id, text))

                scheduler = DraftScheduler(
                    storage=storage,
                    accounts_config=cfg,
                    tiktok_client=client,
                    notify_callback=capture_notify,
                    poll_interval_seconds=1,
                    max_retries=3,
                    preferred_privacy="PUBLIC_TO_EVERYONE",
                    public_base_url="https://sim.example.com",
                )

                # Concurrent run_once() calls must not double-upload any job
                r1, r2 = await asyncio.gather(
                    scheduler.run_once(now=utc_now() + timedelta(seconds=5)),
                    scheduler.run_once(now=utc_now() + timedelta(seconds=5)),
                )
                all_processed = r1 + r2
                self.assertEqual(len(all_processed), 5)

                by_acc_and_style = {(j.account_id, j.edit_style): j for j in all_processed}
                # Standard Drafts: face_a & account_c delivered to TikTok Inbox; face_b failed fast with OAuth link
                self.assertEqual(by_acc_and_style[("face_a", "standard")].status, JobStatus.SENT_TO_INBOX)
                self.assertEqual(by_acc_and_style[("account_c", "standard")].status, JobStatus.SENT_TO_INBOX)
                self.assertEqual(by_acc_and_style[("face_b", "standard")].status, JobStatus.FAILED)

                # Edit Direct Post: face_a published via SELF_ONLY fallback; account_c fell back to Inbox Drafts
                self.assertEqual(by_acc_and_style[("face_a", "edit")].status, JobStatus.PUBLISHED)
                self.assertEqual(by_acc_and_style[("account_c", "edit")].status, JobStatus.SENT_TO_INBOX)

                self.assertEqual(len(sent_notifications), 5)
                joined_notes = "\n".join(msg for _, msg in sent_notifications)
                self.assertIn("Draft Ready in TikTok Inbox!", joined_notes)
                self.assertIn("Posted Directly to TikTok!", joined_notes)
                self.assertIn("SELF_ONLY", joined_notes)
                self.assertIn("https://sim.example.com/auth/tiktok/start/face_b", joined_notes)
                self.assertIn("https://sim.example.com/auth/tiktok/start/account_c", joined_notes)
            finally:
                storage.close()

    def test_telegram_bot_build_application_registers_handlers(self) -> None:
        try:
            import telegram  # noqa: F401
        except ImportError:
            self.skipTest("python-telegram-bot not installed")

        from tiktok_workflow.telegram_bot import TelegramWorkflowBot

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
            settings = AppSettings(
                data_dir=tmp_path,
                accounts_config=cfg,
                telegram_bot_token="123456:TESTTOKEN",
                telegram_allowed_user_ids={1},
            )
            storage = WorkflowStorage(settings.db_path)
            try:
                orchestrator = AgentOrchestrator(
                    accounts_config=cfg,
                    ai_provider=RuleBasedAIProvider(),
                    storage=storage,
                    rendered_dir=settings.rendered_dir,
                )
                menu = MenuEngine(
                    storage=storage,
                    accounts_config=cfg,
                    orchestrator=orchestrator,
                )
                bot = TelegramWorkflowBot(
                    settings=settings,
                    storage=storage,
                    menu_engine=menu,
                )
                app = bot.build_application()
                self.assertGreater(len(app.handlers.get(0, [])), 5)
            finally:
                storage.close()


if __name__ == "__main__":
    unittest.main()
