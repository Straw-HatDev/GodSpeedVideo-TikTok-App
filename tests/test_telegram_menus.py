"""Tests for interactive Telegram menu state machine and schedule/caption parsers."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from tiktok_workflow.agents import AgentOrchestrator, RuleBasedAIProvider
from tiktok_workflow.config import load_accounts_config
from tiktok_workflow.models import EditPlan, JobStatus, PublishTarget, SessionStep, resolve_timezone
from tiktok_workflow.music import MusicLibrary, build_audio_preview_command
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.telegram_menus import (
    MenuEngine,
    parse_caption_and_hashtags,
    parse_custom_datetime,
    parse_schedule_choice,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TelegramMenusTests(unittest.IsolatedAsyncioTestCase):
    def test_schedule_and_caption_parsers(self) -> None:
        fixed_now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
        tz = resolve_timezone("UTC")

        self.assertEqual(parse_schedule_choice("now", now_utc=fixed_now, tz=tz), fixed_now)
        self.assertEqual(parse_schedule_choice("draft", now_utc=fixed_now, tz=tz), fixed_now)
        self.assertEqual(parse_schedule_choice("direct", now_utc=fixed_now, tz=tz), fixed_now)
        self.assertEqual(
            parse_schedule_choice("direct_4h", now_utc=fixed_now, tz=tz),
            datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_schedule_choice("direct_8h", now_utc=fixed_now, tz=tz),
            datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_schedule_choice("1h", now_utc=fixed_now, tz=tz),
            datetime(2026, 12, 5, 11, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_schedule_choice("today19", now_utc=fixed_now, tz=tz),
            datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_schedule_choice("auto", now_utc=fixed_now, tz=tz, preferred_hours=[11, 17]),
            datetime(2026, 12, 5, 11, 0, tzinfo=timezone.utc),
        )

        self.assertEqual(
            parse_custom_datetime("2026-12-06 18:30", tz=tz, now_utc=fixed_now),
            datetime(2026, 12, 6, 18, 30, tzinfo=timezone.utc),
        )
        self.assertEqual(
            parse_custom_datetime("in 2h", tz=tz, now_utc=fixed_now),
            datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
        )

        cap, tags = parse_caption_and_hashtags("New edit here!\n#fyp #edit #fyp")
        self.assertEqual(cap, "New edit here!")
        self.assertEqual(tags, ["#fyp", "#edit"])

    async def test_full_interactive_menu_flow_both_faces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                orchestrator = AgentOrchestrator(
                    accounts_config=cfg,
                    ai_provider=RuleBasedAIProvider(),
                    storage=storage,
                    rendered_dir=Path(tmp) / "rendered",
                )
                engine = MenuEngine(
                    storage=storage,
                    accounts_config=cfg,
                    orchestrator=orchestrator,
                    timezone_name="UTC",
                )

                # Step 1: Receive video
                session, menu1 = engine.start_video_session(
                    chat_id=10,
                    user_id=20,
                    source_video_path=Path(tmp) / "phone.mp4",
                    video_duration_sec=22.0,
                )
                self.assertEqual(session.state, SessionStep.SELECT_ACCOUNT)
                menu1_texts = [btn.text for row in menu1.buttons for btn in row]
                self.assertIn("All 3 Accounts", menu1_texts)
                self.assertIn("Both (SimulaCode & StrawHat-dev)", menu1_texts)
                self.assertIn("SimulaCode", menu1_texts)
                self.assertIn("StrawHat-dev", menu1_texts)
                self.assertIn("Quantum Carrot", menu1_texts)
                self.assertNotIn("Quantum Carrot (Unlimited Creative)", menu1_texts)
                for row in menu1.buttons:
                    for btn in row:
                        self.assertLessEqual(len(btn.callback_data.encode("utf-8")), 64)

                # Step 2: Select Both (SimulaCode & StrawHat-dev) -> opens Standard vs Edit menu (no theme picker!)
                menu2 = await engine.handle_callback(f"acct:{session.session_id}:both_faces", render=False)
                self.assertIn("SimulaCode, StrawHat-dev", menu2.text)
                self.assertIn("automatically pick the best visual theme", menu2.text)
                style_cbs = [btn.callback_data for row in menu2.buttons for btn in row]
                self.assertEqual(
                    style_cbs,
                    [f"style:{session.session_id}:standard", f"style:{session.session_id}:edit"],
                )
                for row in menu2.buttons:
                    for btn in row:
                        self.assertLessEqual(len(btn.callback_data.encode("utf-8")), 64)

                # Step 3: Pick Standard -> opens Music section directly
                menu_music = await engine.handle_callback(f"style:{session.session_id}:standard", render=False)
                self.assertIn("Background Music", menu_music.text)
                for row in menu_music.buttons:
                    for btn in row:
                        self.assertLessEqual(len(btn.callback_data.encode("utf-8")), 64)

                # Step 3b: Choose No Music -> opens 4-option Drafts / Direct Post menu
                menu3 = await engine.handle_callback(f"mus:{session.session_id}:none", render=False)
                self.assertIn("Where and when should this be posted?", menu3.text)
                sched_cbs = [btn.callback_data for row in menu3.buttons for btn in row]
                self.assertEqual(
                    sched_cbs,
                    [
                        f"sched:{session.session_id}:draft",
                        f"sched:{session.session_id}:direct",
                        f"sched:{session.session_id}:direct_4h",
                        f"sched:{session.session_id}:direct_8h",
                    ],
                )
                bottom_labels = [btn.text for btn in menu3.buttons[-1]]
                self.assertEqual(bottom_labels, ["⏰ Account in 4h", "⏰ Account in 8h"])
                for lbl in bottom_labels:
                    self.assertNotIn("Post to", lbl)

                # Step 4: Pick Post to Account in 4h
                fixed_now = datetime(2026, 12, 6, 11, 0, tzinfo=timezone.utc)
                review = await engine.handle_callback(
                    f"sched:{session.session_id}:direct_4h",
                    render=False,
                    now_utc=fixed_now,
                )
                self.assertIsNotNone(review)
                self.assertTrue(review.should_send_previews)
                self.assertEqual(len(review.jobs), 2)
                for j in review.jobs:
                    self.assertEqual(j.publish_target, PublishTarget.DIRECT)
                    self.assertEqual(j.scheduled_at, "2026-12-06T15:00:00+00:00")
                self.assertIn("Direct Post to Account", review.text)

                # Verify callback lengths on all review buttons
                for row in review.buttons:
                    for btn in row:
                        self.assertLessEqual(len(btn.callback_data.encode("utf-8")), 64)

                # Step 5: Edit caption for Face A
                job_a = review.jobs[0]
                cap_prompt = await engine.handle_callback(
                    f"jobcap:{session.session_id}:{job_a.job_id}",
                    render=False,
                )
                self.assertIn("Send the new caption", cap_prompt.text)
                updated_review = await engine.handle_text_input(
                    chat_id=10,
                    text="Updated Face A caption #newtag #story",
                    render=False,
                )
                self.assertEqual(storage.get_job(job_a.job_id).caption, "Updated Face A caption")
                self.assertEqual(storage.get_job(job_a.job_id).hashtags, ["#newtag", "#story"])
                self.assertTrue(updated_review.should_send_previews)

                # Verify review has no Change Theme button and warns when OAuth isn't connected
                review_cbs = [btn.callback_data for row in review.buttons for btn in row]
                self.assertNotIn(f"rev:{session.session_id}:retheme", review_cbs)
                self.assertIn("TikTok not connected", review.text)

                # Step 6: Approve & Schedule
                final_res = await engine.handle_callback(
                    f"rev:{session.session_id}:approve",
                    render=False,
                )
                self.assertIn("Approved & Scheduled", final_res.text)
                for j in final_res.jobs:
                    self.assertEqual(j.status, JobStatus.APPROVED)
            finally:
                storage.close()

    async def test_interactive_menu_flow_all_three_accounts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                orchestrator = AgentOrchestrator(
                    accounts_config=cfg,
                    ai_provider=RuleBasedAIProvider(),
                    storage=storage,
                    rendered_dir=Path(tmp) / "rendered",
                )
                engine = MenuEngine(
                    storage=storage,
                    accounts_config=cfg,
                    orchestrator=orchestrator,
                    timezone_name="UTC",
                )

                session, _ = engine.start_video_session(
                    chat_id=99,
                    user_id=77,
                    source_video_path=Path(tmp) / "phone.mp4",
                    video_duration_sec=20.0,
                )
                style_menu = await engine.handle_callback(f"acct:{session.session_id}:all_accounts", render=False)
                self.assertIn("SimulaCode, StrawHat-dev, Quantum Carrot", style_menu.text)

                music_menu = await engine.handle_callback(f"style:{session.session_id}:edit", render=False)
                self.assertIn("Mixtape Soundtrack", music_menu.text)

                sched_menu = await engine.handle_callback(f"mus:{session.session_id}:none", render=False)
                self.assertIn("Where and when should this be posted?", sched_menu.text)

                fixed_now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
                review = await engine.handle_callback(
                    f"sched:{session.session_id}:direct",
                    render=False,
                    now_utc=fixed_now,
                )
                self.assertEqual([j.account_id for j in review.jobs], ["face_a", "account_c", "face_b"])
                # Immediate direct post runs straight away across all 3 accounts (no 3h stagger)
                for j in review.jobs:
                    self.assertEqual(j.publish_target, PublishTarget.DIRECT)
                    self.assertEqual(j.edit_style, "edit")
                    self.assertEqual(j.scheduled_at, fixed_now.isoformat())

                final_res = await engine.handle_callback(f"rev:{session.session_id}:approve", render=False)
                self.assertEqual(len(final_res.jobs), 3)
                for j in final_res.jobs:
                    self.assertEqual(j.status, JobStatus.APPROVED)

                # Verify Send to Drafts Now and Post in 8h on separate sessions
                sess_draft, _ = engine.start_video_session(
                    chat_id=99,
                    user_id=77,
                    source_video_path=Path(tmp) / "phone2.mp4",
                    video_duration_sec=18.0,
                )
                await engine.handle_callback(f"acct:{sess_draft.session_id}:both_faces", render=False)
                await engine.handle_callback(f"style:{sess_draft.session_id}:standard", render=False)
                await engine.handle_callback(f"mus:{sess_draft.session_id}:none", render=False)
                draft_review = await engine.handle_callback(
                    f"sched:{sess_draft.session_id}:draft",
                    render=False,
                    now_utc=fixed_now,
                )
                for j in draft_review.jobs:
                    self.assertEqual(j.publish_target, PublishTarget.DRAFT)
                    self.assertEqual(j.edit_style, "standard")
                    self.assertEqual(j.scheduled_at, fixed_now.isoformat())

                sess_8h, _ = engine.start_video_session(
                    chat_id=99,
                    user_id=77,
                    source_video_path=Path(tmp) / "phone3.mp4",
                    video_duration_sec=18.0,
                )
                await engine.handle_callback(f"acct:{sess_8h.session_id}:face_a", render=False)
                await engine.handle_callback(f"style:{sess_8h.session_id}:standard", render=False)
                await engine.handle_callback(f"mus:{sess_8h.session_id}:none", render=False)
                review_8h = await engine.handle_callback(
                    f"sched:{sess_8h.session_id}:direct_8h",
                    render=False,
                    now_utc=fixed_now,
                )
                self.assertEqual(review_8h.jobs[0].publish_target, PublishTarget.DIRECT)
                self.assertEqual(
                    review_8h.jobs[0].scheduled_at,
                    datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc).isoformat(),
                )
            finally:
                storage.close()

    async def test_music_library_setup_upload_and_review_rerender(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            storage = WorkflowStorage(tmp_path / "workflow.db")
            try:
                cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                music_lib = MusicLibrary(tmp_path / "music")
                music_lib.ensure_dir()

                # Very long filename > 80 chars should still produce <= 64-byte callback_data
                long_name = "this_is_a_very_long_ambient_lofi_background_track_name_for_tiktok_videos_1234567890.mp3"
                long_track_path = tmp_path / "music" / long_name
                long_track_path.write_bytes(b"fake-mp3")
                long_track = music_lib.track_from_path(long_track_path)

                orchestrator = AgentOrchestrator(
                    accounts_config=cfg,
                    ai_provider=RuleBasedAIProvider(),
                    storage=storage,
                    rendered_dir=tmp_path / "rendered",
                )
                engine = MenuEngine(
                    storage=storage,
                    accounts_config=cfg,
                    orchestrator=orchestrator,
                    timezone_name="UTC",
                    music_library=music_lib,
                )

                # Standalone audio upload outside a session
                standalone_path = music_lib.allocate_upload_path(
                    original_filename="Chill Beat.mp3",
                    title="Chill Beat",
                    mime_type="audio/mpeg",
                )
                standalone_path.write_bytes(b"fake-mp3-2")
                standalone_track = music_lib.track_from_path(standalone_path)
                standalone_resp = await engine.handle_music_upload(
                    chat_id=50,
                    track=standalone_track,
                    render=False,
                )
                self.assertIn("Saved 'Chill Beat' to your music library", standalone_resp.text)
                self.assertIn("Chill Beat", engine.build_music_library_summary())

                # Start a video session and pick the saved long track
                session, _ = engine.start_video_session(
                    chat_id=50,
                    user_id=60,
                    source_video_path=tmp_path / "clip.mp4",
                    video_duration_sec=18.0,
                )
                await engine.handle_callback(f"acct:{session.session_id}:both_faces", render=False)
                music_menu = await engine.handle_callback(f"style:{session.session_id}:standard", render=False)
                # Collapsed state shows ONLY "No Music" and "Music"
                self.assertEqual(len(music_menu.buttons), 1)
                self.assertEqual([b.text for b in music_menu.buttons[0]], ["No Music", "Music"])
                self.assertFalse(music_menu.edit_origin_message)

                # Clicking "Music" expands the song list beneath with a 🔊 5s preview button per song
                expanded_music = await engine.handle_callback(f"mus:{session.session_id}:list", render=False)
                self.assertTrue(expanded_music.edit_origin_message)
                expanded_cbs = [b.callback_data for r in expanded_music.buttons for b in r]
                self.assertIn(f"mus:{session.session_id}:{long_track.track_id}", expanded_cbs)
                self.assertIn(f"musprev:{long_track.track_id}", expanded_cbs)
                self.assertIn(f"mus:{session.session_id}:upload", expanded_cbs)
                song_rows = [r for r in expanded_music.buttons if any(b.callback_data.startswith("musprev:") for b in r)]
                self.assertEqual(len(song_rows), 2)
                for row in song_rows:
                    self.assertEqual(row[1].text, "🔊")
                for row in expanded_music.buttons:
                    for btn in row:
                        self.assertLessEqual(len(btn.callback_data.encode("utf-8")), 64)

                # Preview command + callback validation
                prev_cmd = build_audio_preview_command(long_track_path, tmp_path / "prev.mp3")
                self.assertEqual(prev_cmd[prev_cmd.index("-ss") + 1], "0")
                self.assertEqual(prev_cmd[prev_cmd.index("-t") + 1], "5.000")
                self.assertIn("libmp3lame", prev_cmd)
                prev_resp = await engine.handle_callback(f"musprev:{long_track.track_id}", render=False)
                self.assertIn("5s preview ready", prev_resp.text)

                sched_menu = await engine.handle_callback(
                    f"mus:{session.session_id}:{long_track.track_id}",
                    render=False,
                )
                self.assertIn(long_track.name, sched_menu.text)

                review = await engine.handle_callback(
                    f"sched:{session.session_id}:now",
                    render=False,
                )
                self.assertEqual(len(review.jobs), 2)
                self.assertIn(f"Music: {long_track.name}", review.text)
                for j in review.jobs:
                    self.assertEqual(j.music_path, str(long_track_path))
                    plan = EditPlan.from_dict(json.loads(j.edit_plan_json))
                    self.assertEqual(plan.music_path, str(long_track_path))

                # Review -> Change Music & Re-render -> pick account picker -> Back
                remusic_picker = await engine.handle_callback(f"rev:{session.session_id}:remusic", render=False)
                remusic_cbs = [b.callback_data for r in remusic_picker.buttons for b in r]
                self.assertIn(f"jobmus:{session.session_id}:all", remusic_cbs)

                job_a = review.jobs[0]
                opts_a = await engine.handle_callback(
                    f"jobmus:{session.session_id}:{job_a.job_id}",
                    render=False,
                )
                self.assertEqual([b.text for b in opts_a.buttons[0]], ["No Music", "Music"])
                opts_a_expanded = await engine.handle_callback(
                    f"setmus:{session.session_id}:{job_a.job_id}:list",
                    render=False,
                )
                self.assertTrue(opts_a_expanded.edit_origin_message)
                exp_cbs = [b.callback_data for r in opts_a_expanded.buttons for b in r]
                self.assertIn(f"musprev:{standalone_track.track_id}", exp_cbs)
                for row in opts_a_expanded.buttons:
                    for btn in row:
                        self.assertLessEqual(len(btn.callback_data.encode("utf-8")), 64)

                back_resp = await engine.handle_callback(
                    f"setmus:{session.session_id}:{job_a.job_id}:back",
                    render=False,
                )
                self.assertFalse(back_resp.should_send_previews)

                # Switch all accounts to Chill Beat via review
                await engine.handle_callback(
                    f"setmus:{session.session_id}:all:{standalone_track.track_id}",
                    render=False,
                )
                for j in review.jobs:
                    reloaded = storage.get_job(j.job_id)
                    assert reloaded is not None
                    self.assertEqual(reloaded.music_path, str(standalone_path))

                # Upload a new track from Review -> Change Music for job_a
                upload_prompt = await engine.handle_callback(
                    f"setmus:{session.session_id}:{job_a.job_id}:upload",
                    render=False,
                )
                self.assertIn("Send the new audio file", upload_prompt.text)
                new_upload_path = music_lib.allocate_upload_path(original_filename="Fresh_Drop.wav")
                new_upload_path.write_bytes(b"wavbytes")
                new_track = music_lib.track_from_path(new_upload_path)
                updated_review = await engine.handle_music_upload(
                    chat_id=50,
                    track=new_track,
                    render=False,
                )
                self.assertTrue(updated_review.should_send_previews)
                self.assertEqual(storage.get_job(job_a.job_id).music_path, str(new_upload_path))
                self.assertEqual(storage.get_job(review.jobs[1].job_id).music_path, str(standalone_path))

                # Remove music from job_a
                await engine.handle_callback(
                    f"setmus:{session.session_id}:{job_a.job_id}:none",
                    render=False,
                )
                self.assertIsNone(storage.get_job(job_a.job_id).music_path)
                cleared_plan = EditPlan.from_dict(json.loads(storage.get_job(job_a.job_id).edit_plan_json))
                self.assertIsNone(cleared_plan.music_path)
            finally:
                storage.close()

    async def test_music_upload_during_setup_transitions_to_schedule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            storage = WorkflowStorage(tmp_path / "workflow.db")
            try:
                cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")
                music_lib = MusicLibrary(tmp_path / "music")
                orchestrator = AgentOrchestrator(
                    accounts_config=cfg,
                    ai_provider=RuleBasedAIProvider(),
                    storage=storage,
                    rendered_dir=tmp_path / "rendered",
                )
                engine = MenuEngine(
                    storage=storage,
                    accounts_config=cfg,
                    orchestrator=orchestrator,
                    timezone_name="UTC",
                    music_library=music_lib,
                )
                session, _ = engine.start_video_session(
                    chat_id=77,
                    user_id=88,
                    source_video_path=tmp_path / "clip.mp4",
                    video_duration_sec=16.0,
                )
                await engine.handle_callback(f"acct:{session.session_id}:face_a", render=False)
                await engine.handle_callback(f"style:{session.session_id}:standard", render=False)
                prompt = await engine.handle_callback(f"mus:{session.session_id}:upload", render=False)
                self.assertIn("Send an audio file", prompt.text)

                uploaded_path = music_lib.allocate_upload_path(
                    original_filename="voice_note.ogg",
                    mime_type="audio/ogg",
                )
                uploaded_path.write_bytes(b"oggbytes")
                track = music_lib.track_from_path(uploaded_path)
                sched_resp = await engine.handle_music_upload(
                    chat_id=77,
                    track=track,
                    render=False,
                )
                self.assertIn("Saved & selected music", sched_resp.text)
                self.assertIn("Where and when should this be posted?", sched_resp.text)
                reloaded_sess = storage.get_session(session.session_id)
                assert reloaded_sess is not None
                self.assertEqual(reloaded_sess.state, SessionStep.SELECT_SCHEDULE)
                self.assertEqual(reloaded_sess.selected_music_path, str(uploaded_path))
            finally:
                storage.close()


if __name__ == "__main__":
    unittest.main()
