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
    TextMode,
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
        caption_only_profile = AccountProfile(
            account_id="custom_cap",
            display_name="Caption Only Test",
            short_label="CapOnly",
            content_type="face_talking",
            text_mode=TextMode.CAPTION_ONLY,
            persona="Direct",
            tone="warm",
            visual_theme_pool=["warm_cinematic"],
            default_theme_id="warm_cinematic",
            hashtag_pool=["#storytime"],
        )
        agent = AccountAgent(
            profile=caption_only_profile,
            ai_provider=CollidingMockAIProvider(),
        )
        plan = await agent.generate_plan(
            video_path=Path("clip.mp4"),
            video_duration_sec=15.0,
        )
        self.assertEqual(plan.overlays, [])
        self.assertEqual(plan.subtitles, [])

    async def test_subtitles_only_agents_keep_bottom_subtitles_and_strip_overlays(self) -> None:
        for acc_id in ("face_a", "account_c"):
            agent = AccountAgent(
                profile=self.accounts_cfg.get(acc_id),
                ai_provider=CollidingMockAIProvider(),
            )
            plan = await agent.generate_plan(
                video_path=Path("clip.mp4"),
                video_duration_sec=18.0,
            )
            self.assertEqual(plan.overlays, [])
            self.assertGreater(len(plan.subtitles), 0)

    async def test_quantum_carrot_creative_mode_unrestricted(self) -> None:
        class CreativeColdOpenProvider:
            async def plan_edit(self, **kwargs):
                return EditPlan(
                    account_id="face_b",
                    theme_id="neon_highlight",
                    segments=[
                        VideoSegment(
                            start_sec=11.0,
                            end_sec=13.5,
                            zoom_factor=1.45,
                            crop_x_offset=0.1,
                            crop_y_offset=-0.1,
                            speed=1.2,
                            effect="vibrant_pop",
                            reason="Cold open hook",
                        ),
                        VideoSegment(
                            start_sec=0.0,
                            end_sec=6.0,
                            zoom_factor=1.05,
                            speed=1.0,
                            effect="none",
                            reason="Setup",
                        ),
                        VideoSegment(
                            start_sec=6.0,
                            end_sec=11.0,
                            zoom_factor=1.35,
                            speed=0.85,
                            effect="bw_noir",
                            reason="Pattern interrupt",
                        ),
                    ],
                    overlays=[
                        TextOverlayCue(start_sec=11.0, end_sec=13.0, text="HOOK", position="top_hook"),
                        TextOverlayCue(start_sec=6.5, end_sec=9.0, text="TWIST", position="center_impact"),
                    ],
                    subtitles=[SubtitleCue(start_sec=0.5, end_sec=3.0, text="Watch what happens next.")],
                    caption="Unrestricted creative edit",
                    hashtags=["#one", "#two", "#three", "#four", "#five", "#six", "#seven"],
                )

        agent = AccountAgent(
            profile=self.accounts_cfg.get("face_b"),
            ai_provider=CreativeColdOpenProvider(),
        )
        plan = await agent.generate_plan(video_path=Path("clip.mp4"), video_duration_sec=15.0)
        self.assertEqual(plan.theme_id, "neon_highlight")
        # Nonlinear cold-open segment order preserved (11.0 before 0.0)
        self.assertEqual(plan.segments[0].start_sec, 11.0)
        self.assertEqual(plan.segments[1].start_sec, 0.0)
        self.assertAlmostEqual(plan.segments[0].speed, 1.2)
        self.assertEqual(plan.segments[2].effect, "bw_noir")
        self.assertEqual(plan.overlays[1].position, "center_impact")
        self.assertEqual(len(plan.hashtags), 7)

    async def test_orchestrator_enforces_full_differentiation_on_paired_accounts(self) -> None:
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
        (plan_a, sched_a), (plan_c, sched_c) = results

        # Distinct accounts (SimulaCode + StrawHat-dev) and distinct themes
        self.assertEqual(plan_a.account_id, "face_a")
        self.assertEqual(plan_c.account_id, "account_c")
        self.assertNotEqual(plan_a.theme_id, plan_c.theme_id)
        self.assertIn(plan_c.theme_id, self.accounts_cfg.get("account_c").visual_theme_pool)

        # Zero hashtag overlap
        tags_a = {t.lower() for t in plan_a.hashtags}
        tags_c = {t.lower() for t in plan_c.hashtags}
        self.assertEqual(tags_a & tags_c, set())
        self.assertGreater(len(tags_c), 0)

        # Distinct captions and distinct zoom
        self.assertNotEqual(plan_a.caption.strip().lower(), plan_c.caption.strip().lower())
        self.assertNotEqual(plan_a.segments[0].zoom_factor, plan_c.segments[0].zoom_factor)

        # Both paired accounts allow bottom subtitles and strip overlays
        self.assertEqual(plan_a.overlays, [])
        self.assertGreater(len(plan_a.subtitles), 0)
        self.assertEqual(plan_c.overlays, [])
        self.assertGreater(len(plan_c.subtitles), 0)

        # Staggered schedule >= 3 hours apart
        dt_a = datetime.fromisoformat(sched_a)
        dt_c = datetime.fromisoformat(sched_c)
        self.assertGreaterEqual((dt_c - dt_a).total_seconds(), 3 * 3600)

    async def test_orchestrator_all_three_accounts_staggered_and_differentiated(self) -> None:
        orchestrator = AgentOrchestrator(
            accounts_config=self.accounts_cfg,
            ai_provider=RuleBasedAIProvider(),
        )
        base_time = "2026-12-06T12:00:00+00:00"
        results = await orchestrator.plan_for_selection(
            target_selection="all_accounts",
            video_path=Path("talk.mp4"),
            video_duration_sec=20.0,
            base_scheduled_at=base_time,
        )
        self.assertEqual(len(results), 3)
        (plan_a, sched_a), (plan_c, sched_c), (plan_b, sched_b) = results

        self.assertEqual(plan_a.account_id, "face_a")
        self.assertEqual(plan_c.account_id, "account_c")
        self.assertEqual(plan_b.account_id, "face_b")

        # Paired accounts keep distinct themes, 0% hashtag overlap, and bottom subtitles only
        self.assertNotEqual(plan_a.theme_id, plan_c.theme_id)
        self.assertEqual({t.lower() for t in plan_a.hashtags} & {t.lower() for t in plan_c.hashtags}, set())
        self.assertEqual(plan_a.overlays, [])
        self.assertGreater(len(plan_a.subtitles), 0)
        self.assertEqual(plan_c.overlays, [])
        self.assertGreater(len(plan_c.subtitles), 0)

        # Quantum Carrot (face_b) retains unrestricted creative edits + overlays + subtitles
        self.assertGreater(len(plan_b.overlays), 0)
        self.assertGreater(len(plan_b.subtitles), 0)
        self.assertGreater(plan_b.segments[0].start_sec, plan_b.segments[1].start_sec)

        # 3-way stagger: 0h / +3h / +6h
        dt_a = datetime.fromisoformat(sched_a)
        dt_c = datetime.fromisoformat(sched_c)
        dt_b = datetime.fromisoformat(sched_b)
        self.assertGreaterEqual((dt_c - dt_a).total_seconds(), 3 * 3600)
        self.assertGreaterEqual((dt_b - dt_c).total_seconds(), 3 * 3600)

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
