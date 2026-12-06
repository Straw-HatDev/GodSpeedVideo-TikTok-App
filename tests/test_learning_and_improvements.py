"""Tests covering Levels 1, 2, and 3 self-learning and video-editing improvements."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from tiktok_workflow.agents.ai_provider import DifferentiationConstraints, GeminiVideoAIProvider
from tiktok_workflow.agents.base_agent import AccountAgent, VALID_EFFECTS
from tiktok_workflow.config import load_accounts_config
from tiktok_workflow.learning import LearningEngine, parse_performance_text
from tiktok_workflow.models import (
    EditPlan,
    JobStatus,
    OAuthTokenRecord,
    SessionStep,
    SubtitleCue,
    TelegramSession,
    TextOverlayCue,
    VideoJob,
    VideoSegment,
)
from tiktok_workflow.scheduler import DraftScheduler
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.subtitles import format_karaoke_ass_text, generate_ass_subtitles
from tiktok_workflow.telegram_menus import MenuEngine
from tiktok_workflow.tiktok_client import TikTokClient
from tiktok_workflow.video_editor import EFFECT_FILTERS, parse_silencedetect_stderr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS_CONFIG = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")


def _make_sample_plan(account_id: str, theme_id: str = "clean_minimal") -> EditPlan:
    return EditPlan(
        account_id=account_id,
        theme_id=theme_id,
        caption="Sample caption for learning test",
        hashtags=["#ai", "#coding"],
        segments=[VideoSegment(start_sec=0.0, end_sec=8.0, speed=1.0, effect="none")],
        overlays=[
            TextOverlayCue(
                start_sec=0.0,
                end_sec=2.5,
                text="Hook headline",
                position="top_hook",
            )
        ],
        subtitles=[
            SubtitleCue(start_sec=0.2, end_sec=3.0, text="Hello world test line")
        ],
        edit_notes="Test reasoning",
    )


def _make_video_job(
    *,
    job_id: str,
    batch_id: str,
    account_id: str,
    status: JobStatus = JobStatus.AWAITING_REVIEW,
    theme_id: str = "clean_minimal",
    caption: str = "Sample caption for learning test",
    publish_id: str | None = None,
    chat_id: int = 999,
) -> VideoJob:
    plan = _make_sample_plan(account_id, theme_id=theme_id)
    plan.caption = caption
    return VideoJob(
        job_id=job_id,
        batch_id=batch_id,
        chat_id=chat_id,
        user_id=chat_id,
        account_id=account_id,
        source_video_path="source.mp4",
        rendered_video_path="rendered.mp4",
        theme_id=theme_id,
        edit_plan_json=json.dumps(plan.to_dict()),
        caption=caption,
        hashtags=plan.hashtags,
        status=status,
        scheduled_at="2026-12-06T12:00:00+00:00",
        publish_id=publish_id,
    )


class ParsePerformanceTextTests(unittest.TestCase):
    def test_parses_shorthand_and_metrics(self) -> None:
        parsed = parse_performance_text("12.5k views, 850 likes, 45% completion, avg watch 14.2s")
        self.assertEqual(parsed["views"], 12500)
        self.assertEqual(parsed["likes"], 850)
        self.assertAlmostEqual(parsed["completion_rate_pct"], 45.0)
        self.assertAlmostEqual(parsed["avg_watch_sec"], 14.2)

    def test_parses_millions_comments_shares(self) -> None:
        parsed = parse_performance_text("1.2m views 4k likes 320 comments 95 shares great hook")
        self.assertEqual(parsed["views"], 1_200_000)
        self.assertEqual(parsed["likes"], 4000)
        self.assertEqual(parsed["comments"], 320)
        self.assertEqual(parsed["shares"], 95)

    def test_raises_when_no_metrics_present(self) -> None:
        with self.assertRaises(ValueError):
            parse_performance_text("just some random words without numbers")


class Level1And2LearningEngineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "workflow.db"
        self.storage = WorkflowStorage(self.db_path)
        self.engine = LearningEngine(
            storage=self.storage,
            accounts_config=ACCOUNTS_CONFIG,
            api_key="",
        )

    async def asyncTearDown(self) -> None:
        self.storage.close()
        self._tmp.cleanup()

    async def test_feedback_signals_synthesize_playbook_and_prompt_context(self) -> None:
        await self.engine.record_feedback(
            job_id="job-1",
            account_id="face_a",
            signal_type="approved",
            rating=1,
            theme_id="clean_minimal",
            use_ai_reflection=False,
        )
        await self.engine.record_feedback(
            job_id="job-2",
            account_id="face_a",
            signal_type="theme_changed",
            rating=0,
            before_value="clean_minimal",
            after_value="bold_creator",
            theme_id="bold_creator",
            use_ai_reflection=False,
        )
        await self.engine.record_feedback(
            job_id="job-3",
            account_id="face_a",
            signal_type="caption_edited",
            rating=0,
            before_value="Old caption",
            after_value="Concise punchy new caption",
            theme_id="bold_creator",
            use_ai_reflection=False,
        )
        await self.engine.record_feedback(
            job_id="job-4",
            account_id="face_a",
            signal_type="note",
            rating=-1,
            note="Avoid slow pauses at the start",
            theme_id="clean_minimal",
            use_ai_reflection=False,
        )

        playbook = self.storage.get_playbook("face_a")
        self.assertIsNotNone(playbook)
        assert playbook is not None
        self.assertGreaterEqual(playbook.feedback_count, 4)

        prompt_ctx = self.engine.build_prompt_context("face_a")
        self.assertIn("<LEARNED_ACCOUNT_MEMORY", prompt_ctx)
        self.assertIn("Avoid slow pauses at the start", prompt_ctx)

        summary = self.engine.format_playbook_summary("face_a")
        self.assertTrue(len(summary) > 0)
        self.assertIn("SimulaCode", summary)

    async def test_metrics_refresh_playbook(self) -> None:
        job = _make_video_job(
            job_id="job-m1",
            batch_id="batch-m1",
            account_id="face_b",
            status=JobStatus.SENT_TO_INBOX,
            theme_id="neon_cyber",
            caption="Fast jump cut opening",
        )
        self.storage.save_job(job)

        await self.engine.record_metrics(
            job_id="job-m1",
            account_id="face_b",
            views=25000,
            likes=2100,
            comments=140,
            shares=85,
            avg_watch_sec=16.5,
            completion_rate_pct=48.0,
            source="manual",
            notes="Fast jump cut opening",
            use_ai_reflection=False,
        )
        metrics = self.storage.list_post_metrics(account_id="face_b")
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].views, 25000)

        prompt_ctx = self.engine.build_prompt_context("face_b")
        self.assertIn("<LEARNED_ACCOUNT_MEMORY", prompt_ctx)
        self.assertIn("Explore/Exploit", prompt_ctx)


class TelegramMenuLearningAndPerfTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.storage = WorkflowStorage(self.tmp_path / "workflow.db")
        self.learning = LearningEngine(
            storage=self.storage,
            accounts_config=ACCOUNTS_CONFIG,
            api_key="",
        )
        self.orchestrator = MagicMock()
        self.menu = MenuEngine(
            storage=self.storage,
            accounts_config=ACCOUNTS_CONFIG,
            orchestrator=self.orchestrator,
            learning_engine=self.learning,
        )

        self.video_path = self.tmp_path / "preview.mp4"
        self.video_path.write_bytes(b"fake-mp4")

        self.job = _make_video_job(
            job_id="job-facea-1",
            batch_id="sess1234",
            account_id="face_a",
            status=JobStatus.AWAITING_REVIEW,
            chat_id=999,
        )
        self.job.source_video_path = str(self.video_path)
        self.job.rendered_video_path = str(self.video_path)
        self.storage.save_job(self.job)

        self.session = TelegramSession(
            session_id="sess1234",
            chat_id=999,
            user_id=999,
            source_video_path=str(self.video_path),
            video_duration_sec=12.0,
            target_selection="face_a",
            state=SessionStep.REVIEW,
            active_job_ids=["job-facea-1"],
        )
        self.storage.save_session(self.session)

    async def asyncTearDown(self) -> None:
        self.storage.close()
        self._tmp.cleanup()

    async def test_rate_up_and_rate_down_feedback_flow(self) -> None:
        resp_up = await self.menu.handle_callback("rev:sess1234:rate_up")
        self.assertFalse(resp_up.should_send_previews)
        fb = self.storage.list_feedback("face_a")
        self.assertTrue(any(item.signal_type == "rated_up" for item in fb))

        resp_down = await self.menu.handle_callback("rev:sess1234:rate_down")
        sess = self.storage.get_session("sess1234")
        assert sess is not None
        self.assertEqual(sess.state, SessionStep.AWAITING_FEEDBACK_NOTE)
        self.assertIn("improve", resp_down.text.lower())

        resp_note = await self.menu.handle_text_input(
            chat_id=999,
            text="Keep overlays shorter and higher contrast",
        )
        self.assertIsNotNone(resp_note)
        assert resp_note is not None
        self.assertFalse(resp_note.should_send_previews)

        sess_after = self.storage.get_session("sess1234")
        assert sess_after is not None
        self.assertEqual(sess_after.state, SessionStep.REVIEW)

        fb_after = self.storage.list_feedback("face_a")
        self.assertTrue(
            any(
                item.signal_type == "note"
                and "Keep overlays shorter" in item.note
                for item in fb_after
            )
        )

    async def test_approve_and_cancel_record_implicit_feedback(self) -> None:
        await self.menu.handle_callback("rev:sess1234:approve")
        fb_approved = self.storage.list_feedback("face_a")
        self.assertTrue(any(item.signal_type == "approved" for item in fb_approved))

        cancel_job = _make_video_job(
            job_id="job-cancel-1",
            batch_id="sesscan1",
            account_id="face_a",
            status=JobStatus.AWAITING_REVIEW,
            chat_id=999,
        )
        self.storage.save_job(cancel_job)
        cancel_sess = TelegramSession(
            session_id="sesscan1",
            chat_id=999,
            user_id=999,
            source_video_path=str(self.video_path),
            video_duration_sec=12.0,
            target_selection="face_a",
            state=SessionStep.REVIEW,
            active_job_ids=["job-cancel-1"],
        )
        self.storage.save_session(cancel_sess)

        await self.menu.handle_callback("rev:sesscan1:cancel")
        fb_cancelled = self.storage.list_feedback("face_a")
        self.assertTrue(any(item.signal_type == "cancelled" for item in fb_cancelled))

    async def test_perf_picker_and_text_input_saves_metrics(self) -> None:
        self.storage.update_job_status("job-facea-1", JobStatus.SENT_TO_INBOX)
        picker = self.menu.build_perf_picker_menu(chat_id=999)
        callbacks = [btn.callback_data for row in picker.buttons for btn in row]
        self.assertIn("perf:job-facea-1", callbacks)

        await self.menu.handle_callback("perf:job-facea-1")
        latest = self.storage.get_latest_session_for_chat(999)
        assert latest is not None
        self.assertEqual(latest.state, SessionStep.AWAITING_PERF_INPUT)

        saved_resp = await self.menu.handle_text_input(
            chat_id=999,
            text="15k views, 1.1k likes, 42% completion",
        )
        self.assertIsNotNone(saved_resp)
        assert saved_resp is not None
        metrics = self.storage.list_post_metrics(account_id="face_a")
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].views, 15000)
        self.assertEqual(metrics[0].likes, 1100)
        self.assertAlmostEqual(metrics[0].completion_rate_pct or 0.0, 42.0)

    async def test_analytics_screenshot_handler_records_metrics(self) -> None:
        self.storage.update_job_status("job-facea-1", JobStatus.SENT_TO_INBOX)
        shot_path = self.tmp_path / "analytics.jpg"
        shot_path.write_bytes(b"fake-jpeg")
        with patch.object(
            self.learning,
            "extract_metrics_from_screenshot",
            new=AsyncMock(
                return_value={
                    "views": 32400,
                    "likes": 2800,
                    "comments": 95,
                    "shares": 60,
                    "avg_watch_sec": 15.1,
                    "completion_rate_pct": 51.2,
                    "notes": "Extracted from screenshot",
                }
            ),
        ):
            resp = await self.menu.handle_analytics_screenshot(999, shot_path)
        self.assertIn("32,400", resp.text)
        metrics = self.storage.list_post_metrics(account_id="face_a")
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].views, 32400)
        self.assertEqual(metrics[0].source, "screenshot")


class TikTokVideoListAndSchedulerSyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.storage = WorkflowStorage(self.tmp_path / "workflow.db")
        self.learning = LearningEngine(
            storage=self.storage,
            accounts_config=ACCOUNTS_CONFIG,
            api_key="",
        )

    async def asyncTearDown(self) -> None:
        self.storage.close()
        self._tmp.cleanup()

    async def test_fetch_user_videos_returns_empty_without_video_list_scope(self) -> None:
        self.storage.save_oauth_token(
            OAuthTokenRecord(
                account_id="face_a",
                open_id="open_1",
                access_token="tok",
                refresh_token="ref",
                expires_at="2099-01-01T00:00:00+00:00",
                refresh_expires_at="2099-01-01T00:00:00+00:00",
                scope="video.upload",
            )
        )
        client = TikTokClient(
            client_key="k",
            client_secret="s",
            redirect_uri="https://example.com/cb",
            storage=self.storage,
            oauth_scope="video.upload",
        )
        videos = await client.fetch_user_videos("face_a")
        self.assertEqual(videos, [])

    async def test_scheduler_sync_metrics_matches_and_deduplicates(self) -> None:
        self.storage.save_oauth_token(
            OAuthTokenRecord(
                account_id="face_a",
                open_id="open_1",
                access_token="tok",
                refresh_token="ref",
                expires_at="2099-01-01T00:00:00+00:00",
                refresh_expires_at="2099-01-01T00:00:00+00:00",
                scope="video.upload,video.list",
            )
        )
        job = _make_video_job(
            job_id="job-sync-1",
            batch_id="batch-sync-1",
            account_id="face_a",
            status=JobStatus.SENT_TO_INBOX,
            caption="Matched TikTok post caption here",
            publish_id="pub_abc_123",
            chat_id=123,
        )
        self.storage.save_job(job)

        mock_client = MagicMock()
        mock_client.fetch_user_videos = AsyncMock(
            return_value=[
                {
                    "id": "vid_999",
                    "title": job.caption,
                    "view_count": 9000,
                    "like_count": 720,
                    "comment_count": 44,
                    "share_count": 19,
                }
            ]
        )
        scheduler = DraftScheduler(
            storage=self.storage,
            accounts_config=ACCOUNTS_CONFIG,
            tiktok_client=mock_client,
            learning_engine=self.learning,
        )

        synced_first = await scheduler.sync_tiktok_metrics_once()
        self.assertGreaterEqual(synced_first, 1)
        saved = self.storage.list_post_metrics(account_id="face_a")
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].views, 9000)
        self.assertEqual(saved[0].source, "tiktok_api")

        synced_second = await scheduler.sync_tiktok_metrics_once()
        self.assertEqual(synced_second, 0)
        self.assertEqual(len(self.storage.list_post_metrics(account_id="face_a")), 1)


class Level3VideoAndAgentImprovementsTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_silencedetect_stderr(self) -> None:
        stderr = (
            "[silencedetect @ 0x1] silence_start: 1.25\n"
            "[silencedetect @ 0x1] silence_end: 2.80 | silence_duration: 1.55\n"
            "[silencedetect @ 0x1] silence_start: 6.10\n"
            "[silencedetect @ 0x1] silence_end: 7.45 | silence_duration: 1.35\n"
        )
        ranges = parse_silencedetect_stderr(stderr)
        self.assertEqual(ranges, [(1.25, 2.8), (6.1, 7.45)])

    def test_new_visual_effects_registered(self) -> None:
        self.assertIn("warm_glow", EFFECT_FILTERS)
        self.assertIn("cinematic_teal", EFFECT_FILTERS)
        self.assertIn("warm_glow", VALID_EFFECTS)
        self.assertIn("cinematic_teal", VALID_EFFECTS)

    def test_karaoke_subtitles_and_default_bottom_subtitles(self) -> None:
        karaoke_line = format_karaoke_ass_text("Ship code fast", 3.0)
        self.assertIn(r"\kf", karaoke_line)

        sub = SubtitleCue(start_sec=0.5, end_sec=3.5, text="Ship code fast")
        creative_ass = generate_ass_subtitles([], [sub], highlight_words=True)
        self.assertIn("Style: KaraokeSubtitle", creative_ass)
        self.assertIn(r"\kf", creative_ass)

        standard_ass = generate_ass_subtitles([], [sub], highlight_words=False)
        self.assertIn("Style: BottomSubtitle", standard_ass)
        self.assertNotIn(r"\kf", standard_ass)

    def test_ai_prompt_injects_silences_and_learned_memory(self) -> None:
        provider = GeminiVideoAIProvider(api_key="test-key", enable_critic=True)
        account = ACCOUNTS_CONFIG.get("face_b")
        prompt = provider._build_prompt(
            video_duration_sec=20.0,
            account=account,
            theme_override=None,
            constraints=DifferentiationConstraints(),
            playbook_context="<LEARNED_ACCOUNT_MEMORY signals='2'>Prefer punchy hooks</LEARNED_ACCOUNT_MEMORY>",
            silence_ranges=[(1.2, 2.5), (9.0, 10.4)],
            edit_style="standard",
        )
        self.assertIn("<DETECTED_SILENCES>", prompt)
        self.assertIn("1.20s-2.50s", prompt)
        self.assertIn("<LEARNED_ACCOUNT_MEMORY", prompt)
        self.assertIn("Prefer punchy hooks", prompt)

    async def test_account_agent_compatible_with_minimal_mock_provider(self) -> None:
        class MinimalProvider:
            async def plan_edit(
                self,
                *,
                video_path,
                video_duration_sec,
                account,
                theme_override=None,
                constraints=None,
            ):
                return _make_sample_plan(account.account_id)

        account = ACCOUNTS_CONFIG.get("face_a")
        agent = AccountAgent(profile=account, ai_provider=MinimalProvider())
        plan = await agent.generate_plan(
            video_path=Path("dummy.mp4"),
            video_duration_sec=10.0,
            playbook_context="Prefer crisp openers",
            silence_ranges=[(0.5, 1.2)],
        )
        self.assertEqual(plan.account_id, "face_a")


if __name__ == "__main__":
    unittest.main()
