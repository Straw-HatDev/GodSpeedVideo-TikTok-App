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
from tiktok_workflow.agents.ai_provider import GeminiVideoAIProvider
from tiktok_workflow.agents.base_agent import align_segments_to_beat_drop, filter_spoken_subtitles
from tiktok_workflow.config import load_accounts_config
from tiktok_workflow.models import (
    AccountProfile,
    EditPlan,
    SubtitleCue,
    TextMode,
    TextOverlayCue,
    VideoSegment,
)
from tiktok_workflow.music import MusicBeatAnalysis, analyze_pcm_beats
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
        for acc_id in ("face_a", "face_b", "account_c"):
            agent = AccountAgent(
                profile=self.accounts_cfg.get(acc_id),
                ai_provider=CollidingMockAIProvider(),
            )
            plan = await agent.generate_plan(
                video_path=Path("clip.mp4"),
                video_duration_sec=18.0,
                edit_style="standard",
            )
            self.assertEqual(plan.edit_style, "standard")
            self.assertEqual(plan.overlays, [])
            self.assertGreater(len(plan.subtitles), 0)

    async def test_edit_mode_monotonic_mixtape_and_no_subtitles(self) -> None:
        class MixtapeProvider:
            async def plan_edit(self, **kwargs):
                return EditPlan(
                    account_id="face_b",
                    theme_id="neon_highlight",
                    segments=[
                        VideoSegment(
                            start_sec=0.0,
                            end_sec=3.0,
                            zoom_factor=1.25,
                            crop_x_offset=0.05,
                            crop_y_offset=-0.04,
                            speed=1.1,
                            effect="vibrant_pop",
                            reason="Mixtape cut 1",
                        ),
                        VideoSegment(
                            start_sec=5.0,
                            end_sec=9.0,
                            zoom_factor=1.15,
                            speed=1.0,
                            effect="cinematic_teal",
                            reason="Mixtape cut 2",
                        ),
                        VideoSegment(
                            start_sec=10.5,
                            end_sec=14.0,
                            zoom_factor=1.32,
                            speed=0.95,
                            effect="bw_noir",
                            reason="Mixtape cut 3",
                        ),
                    ],
                    overlays=[TextOverlayCue(start_sec=0.0, end_sec=2.0, text="HOOK", position="top_hook")],
                    subtitles=[SubtitleCue(start_sec=0.5, end_sec=3.0, text="Should be stripped")],
                    caption="Mixtape beat edit",
                    hashtags=["#fyp", "#edit", "#viral"],
                    edit_style="edit",
                )

        agent = AccountAgent(
            profile=self.accounts_cfg.get("face_b"),
            ai_provider=MixtapeProvider(),
        )
        plan = await agent.generate_plan(
            video_path=Path("clip.mp4"),
            video_duration_sec=15.0,
            edit_style="edit",
        )
        self.assertEqual(plan.edit_style, "edit")
        self.assertEqual(plan.theme_id, "neon_highlight")
        self.assertEqual(plan.overlays, [])
        self.assertEqual(plan.subtitles, [])
        self.assertEqual(len(plan.segments), 3)
        self.assertAlmostEqual(plan.segments[0].speed, 1.1)
        self.assertEqual(plan.segments[2].effect, "bw_noir")
        for idx in range(1, len(plan.segments)):
            self.assertGreaterEqual(plan.segments[idx].start_sec, plan.segments[idx - 1].end_sec)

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

        # All 3 accounts keep distinct themes, 0% hashtag overlap, and bottom subtitles only in Standard mode
        self.assertEqual(len({plan_a.theme_id, plan_c.theme_id, plan_b.theme_id}), 3)
        tags_a = {t.lower() for t in plan_a.hashtags}
        tags_c = {t.lower() for t in plan_c.hashtags}
        tags_b = {t.lower() for t in plan_b.hashtags}
        self.assertEqual(tags_a & tags_c, set())
        self.assertEqual(tags_a & tags_b, set())
        self.assertEqual(tags_c & tags_b, set())
        for pl in (plan_a, plan_c, plan_b):
            self.assertEqual(pl.edit_style, "standard")
            self.assertEqual(pl.overlays, [])
            self.assertGreater(len(pl.subtitles), 0)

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

    async def test_filter_spoken_subtitles_and_no_fake_subtitles_when_silent(self) -> None:
        raw_cues = [
            SubtitleCue(0.0, 1.5, "♪ Oh baby yeah ♪"),
            SubtitleCue(1.5, 3.0, "[upbeat music]"),
            SubtitleCue(3.0, 4.5, "(instrumental)"),
            SubtitleCue(4.5, 6.0, "Here is the real spoken line."),
            SubtitleCue(6.2, 8.0, "Ghost words during silence"),
        ]
        filtered = filter_spoken_subtitles(raw_cues, silence_ranges=[(6.0, 8.2)])
        self.assertEqual([c.text for c in filtered], ["Here is the real spoken line."])

        class SilentClipProvider:
            async def plan_edit(self, **kwargs):
                return EditPlan(
                    account_id="face_b",
                    theme_id="bold_pop",
                    segments=[VideoSegment(0.0, 8.0)],
                    overlays=[TextOverlayCue(0.0, 3.0, "HOOK")],
                    subtitles=[],
                    caption="Caption should never leak into subtitles",
                    hashtags=["#fyp"],
                )

        agent = AccountAgent(
            profile=self.accounts_cfg.get("face_b"),
            ai_provider=SilentClipProvider(),
        )
        plan = await agent.generate_plan(video_path=Path("silent.mp4"), video_duration_sec=8.0)
        self.assertEqual(plan.subtitles, [])

    def test_analyze_pcm_beats_and_align_segments_after_beat_drop(self) -> None:
        import array
        import math

        sr = 8000
        total_sec = 10.0
        total_samples = int(sr * total_sec)
        samples = array.array("h", [0] * total_samples)

        # Quiet ambient intro 0..4.0s, loud kick/bass drop at 4.0s with 80 BPM (0.75s) beats
        for i in range(total_samples):
            t = i / sr
            if t < 4.0:
                val = 0.03 * math.sin(2 * math.pi * 220 * t)
            else:
                beat_pos = (t - 4.0) % 0.75
                kick = math.exp(-beat_pos * 18.0) * math.sin(2 * math.pi * 75 * t)
                pad = 0.25 * math.sin(2 * math.pi * 110 * t)
                val = 0.85 * kick + pad
            samples[i] = max(-32767, min(32767, int(val * 32767)))

        analysis = analyze_pcm_beats(
            samples.tobytes(),
            sample_rate=sr,
            min_cut_interval_sec=0.55,
            target_duration_sec=10.0,
        )
        self.assertIsNotNone(analysis)
        assert analysis is not None
        self.assertGreaterEqual(analysis.beat_drop_sec, 3.5)
        self.assertLessEqual(analysis.beat_drop_sec, 4.5)
        self.assertGreaterEqual(len(analysis.post_drop_beats), 4)
        self.assertGreaterEqual(len(analysis.all_beats), 4)
        for b in analysis.post_drop_beats:
            self.assertGreaterEqual(b, analysis.beat_drop_sec)

        # Verify all 3 agents produce monotonic beat-aligned mixtape cuts in Edit mode
        base_seg = [VideoSegment(start_sec=0.0, end_sec=10.0, zoom_factor=1.02)]
        for acc_id in ("face_a", "account_c", "face_b"):
            aligned = align_segments_to_beat_drop(
                base_seg,
                analysis,
                creative_mode=True,
                account_id=acc_id,
                video_duration_sec=10.0,
            )
            self.assertGreater(len(aligned), 2)
            self.assertEqual(aligned[0].start_sec, 0.0)
            for idx in range(1, len(aligned)):
                self.assertGreaterEqual(aligned[idx].start_sec, aligned[idx - 1].end_sec)
            self.assertTrue(any("Beat" in s.reason for s in aligned))

        # Verify edit prompt injects beat map and standard prompt injects spoken-only rule
        provider = GeminiVideoAIProvider(api_key="k", enable_critic=False)
        edit_prompt = provider._build_prompt(
            video_duration_sec=10.0,
            account=self.accounts_cfg.get("face_a"),
            theme_override=None,
            constraints=None,
            beat_analysis=MusicBeatAnalysis(
                beat_drop_sec=4.0,
                post_drop_beats=[4.0, 4.75, 5.5, 6.25],
                bpm=80.0,
                duration_sec=10.0,
                all_beats=[1.0, 2.5, 4.0, 4.75, 5.5, 6.25],
            ),
            edit_style="edit",
        )
        self.assertIn("<MUSIC_BEAT_MAP>", edit_prompt)
        self.assertIn("4.00s", edit_prompt)
        self.assertIn("MIXTAPE", edit_prompt)

        std_prompt = provider._build_prompt(
            video_duration_sec=10.0,
            account=self.accounts_cfg.get("face_a"),
            theme_override=None,
            constraints=None,
            edit_style="standard",
        )
        self.assertIn("SPOKEN-ONLY SUBTITLES", std_prompt)
        self.assertNotIn("<MUSIC_BEAT_MAP>", std_prompt)


if __name__ == "__main__":
    unittest.main()
