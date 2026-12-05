"""Tests for per-account AI agents, text-mode enforcement, and Face A/B differentiation."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from tiktok_workflow.agents import (
    AccountAgent,
    AgentOrchestrator,
    DifferentiationConstraints,
    RuleBasedAIProvider,
)
from tiktok_workflow.config import load_accounts_config
from tiktok_workflow.models import (
    AccountProfile,
    EditPlan,
    SubtitleCue,
    TextOverlayCue,
    VideoSegment,
)
from tiktok_workflow.storage import WorkflowStorage


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CollidingMockAIProvider:
    """Deliberately returns identical theme, hashtags, overlays, and caption for any account."""

    async def plan_edit(
        self,
        *,
        video_path: Path,
        video_duration_sec: float,
        account: AccountProfile,
        theme_override: str | None = None,
        constraints: DifferentiationConstraints | None = None,
    ) -> EditPlan:
        return EditPlan(
            account_id=account.account_id,
            theme_id="warm_cinematic",
            segments=[VideoSegment(start_sec=0.0, end_sec=15.0, zoom_factor=1.05)],
            overlays=[TextOverlayCue(start_sec=0.0, end_sec=3.0, text="BAD OVERLAY")],
            subtitles=[SubtitleCue(start_sec=0.0, end_sec=3.0, text="Bad subtitle")],
            caption="Identical caption",
            hashtags=["#storytime", "#realtalk", "#creatorlife"],
        )


class AgentsAndOrchestratorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.accounts_cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")

    async def test_caption_only_agent_strips_overlays_and_subtitles(self) -> None:
        agent = AccountAgent(
            profile=self.accounts_cfg.get("face_a"),
            ai_provider=CollidingMockAIProvider(),
        )
        plan = await agent.generate_plan(
            video_path=Path("clip.mp4"),
            video_duration_sec=15.0,
        )
        self.assertEqual(plan.overlays, [])
        self.assertEqual(plan.subtitles, [])

    async def test_account_c_keeps_overlays_and_subtitles(self) -> None:
        agent = AccountAgent(
            profile=self.accounts_cfg.get("account_c"),
            ai_provider=RuleBasedAIProvider(),
        )
        plan = await agent.generate_plan(
            video_path=Path("clip.mp4"),
            video_duration_sec=18.0,
        )
        self.assertGreater(len(plan.overlays), 0)
        self.assertGreater(len(plan.subtitles), 0)
        self.assertIn(plan.theme_id, self.accounts_cfg.get("account_c").visual_theme_pool)

    async def test_orchestrator_enforces_full_differentiation_on_both_faces(self) -> None:
        orchestrator = AgentOrchestrator(
            accounts_config=self.accounts_cfg,
            ai_provider=CollidingMockAIProvider(),
        )
        base_time = "2026-12-06T12:00:00+00:00"
        results = await orchestrator.plan_for_selection(
            target_selection="both_faces",
            video_path=Path("talk.mp4"),
            video_duration_sec=20.0,
            base_scheduled_at=base_time,
        )
        self.assertEqual(len(results), 2)
        (plan_a, sched_a), (plan_b, sched_b) = results

        # Distinct accounts and themes
        self.assertEqual(plan_a.account_id, "face_a")
        self.assertEqual(plan_b.account_id, "face_b")
        self.assertNotEqual(plan_a.theme_id, plan_b.theme_id)
        self.assertIn(plan_b.theme_id, self.accounts_cfg.get("face_b").visual_theme_pool)

        # Zero hashtag overlap
        tags_a = {t.lower() for t in plan_a.hashtags}
        tags_b = {t.lower() for t in plan_b.hashtags}
        self.assertEqual(tags_a & tags_b, set())
        self.assertGreater(len(tags_b), 0)

        # Distinct captions and distinct zoom
        self.assertNotEqual(plan_a.caption.strip().lower(), plan_b.caption.strip().lower())
        self.assertNotEqual(plan_a.segments[0].zoom_factor, plan_b.segments[0].zoom_factor)

        # Both face accounts strictly caption_only
        self.assertEqual(plan_a.overlays, [])
        self.assertEqual(plan_a.subtitles, [])
        self.assertEqual(plan_b.overlays, [])
        self.assertEqual(plan_b.subtitles, [])

        # Staggered schedule >= 3 hours apart
        dt_a = datetime.fromisoformat(sched_a)
        dt_b = datetime.fromisoformat(sched_b)
        self.assertGreaterEqual((dt_b - dt_a).total_seconds(), 3 * 3600)

    async def test_create_jobs_persists_without_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = WorkflowStorage(Path(tmp) / "workflow.db")
            try:
                orchestrator = AgentOrchestrator(
                    accounts_config=self.accounts_cfg,
                    ai_provider=RuleBasedAIProvider(),
                    storage=storage,
                    rendered_dir=Path(tmp) / "rendered",
                )
                jobs = await orchestrator.create_and_render_jobs(
                    batch_id="batch_test",
                    chat_id=123,
                    user_id=456,
                    target_selection="both_faces",
                    source_video_path=Path(tmp) / "raw.mp4",
                    video_duration_sec=24.0,
                    base_scheduled_at="2026-12-06T14:00:00+00:00",
                    render=False,
                )
                self.assertEqual(len(jobs), 2)
                stored = storage.list_jobs_by_batch("batch_test")
                self.assertEqual(len(stored), 2)
                self.assertNotEqual(stored[0].theme_id, stored[1].theme_id)
            finally:
                storage.close()

    async def test_overlapping_segments_are_clamped_ascending(self) -> None:
        class OverlappingProvider:
            async def plan_edit(self, **kwargs):
                return EditPlan(
                    account_id="face_a",
                    theme_id="warm_cinematic",
                    segments=[
                        VideoSegment(start_sec=0.0, end_sec=6.0),
                        VideoSegment(start_sec=4.0, end_sec=10.0),
                        VideoSegment(start_sec=9.9, end_sec=10.0),  # collapses to <0.2s after clamping
                    ],
                    caption="Test",
                    hashtags=["#storytime"],
                )

        agent = AccountAgent(
            profile=self.accounts_cfg.get("face_a"),
            ai_provider=OverlappingProvider(),
        )
        plan = await agent.generate_plan(video_path=Path("clip.mp4"), video_duration_sec=12.0)
        self.assertEqual(len(plan.segments), 2)
        self.assertEqual(plan.segments[0].start_sec, 0.0)
        self.assertEqual(plan.segments[0].end_sec, 6.0)
        self.assertEqual(plan.segments[1].start_sec, 6.0)
        self.assertEqual(plan.segments[1].end_sec, 10.0)


if __name__ == "__main__":
    unittest.main()
