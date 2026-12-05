"""Tests for interactive Telegram menu state machine and schedule/caption parsers."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from tiktok_workflow.agents import AgentOrchestrator, RuleBasedAIProvider
from tiktok_workflow.config import load_accounts_config
from tiktok_workflow.models import JobStatus, SessionStep, resolve_timezone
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
                self.assertIn("Quantum Carrot (Unlimited Creative)", menu1_texts)
                for row in menu1.buttons:
                    for btn in row:
                        self.assertLessEqual(len(btn.callback_data.encode("utf-8")), 64)

                # Step 2: Select Both (SimulaCode & StrawHat-dev)
                menu2 = await engine.handle_callback(f"acct:{session.session_id}:both_faces", render=False)
                self.assertIn("SimulaCode & StrawHat-dev", menu2.text)

                # Step 3: Pick AI Auto-Pick Theme
                menu3 = await engine.handle_callback(f"theme:{session.session_id}:auto", render=False)
                self.assertIn("When should this be uploaded", menu3.text)

                # Step 4: Pick Custom Date/Time, then enter time
                menu4 = await engine.handle_callback(f"sched:{session.session_id}:custom", render=False)
                self.assertIn("Reply with your desired date", menu4.text)

                review = await engine.handle_text_input(
                    chat_id=10,
                    text="2026-12-06 15:00",
                    render=False,
                )
                self.assertIsNotNone(review)
                self.assertTrue(review.should_send_previews)
                self.assertEqual(len(review.jobs), 2)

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

                # Step 6: Change theme for Face B
                job_b = review.jobs[1]
                retheme_res = await engine.handle_callback(
                    f"setthm:{session.session_id}:{job_b.job_id}:moody_contrast",
                    render=False,
                )
                self.assertEqual(storage.get_job(job_b.job_id).theme_id, "moody_contrast")
                self.assertEqual(len(retheme_res.jobs), 2)

                # Step 7: Approve & Schedule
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
                theme_menu = await engine.handle_callback(f"acct:{session.session_id}:all_accounts", render=False)
                self.assertIn("All 3 Accounts", theme_menu.text)

                sched_menu = await engine.handle_callback(f"theme:{session.session_id}:auto", render=False)
                self.assertIn("All 3 accounts stagger +3h apart", sched_menu.text)

                review = await engine.handle_callback(
                    f"sched:{session.session_id}:auto",
                    render=False,
                    now_utc=datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc),
                )
                self.assertEqual([j.account_id for j in review.jobs], ["face_a", "account_c", "face_b"])

                final_res = await engine.handle_callback(f"rev:{session.session_id}:approve", render=False)
                self.assertEqual(len(final_res.jobs), 3)
                for j in final_res.jobs:
                    self.assertEqual(j.status, JobStatus.APPROVED)
            finally:
                storage.close()


if __name__ == "__main__":
    unittest.main()
