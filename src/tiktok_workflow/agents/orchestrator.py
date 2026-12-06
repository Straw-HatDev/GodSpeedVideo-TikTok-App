"""Multi-agent orchestrator managing per-account agents and Face A / Face B differentiation."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from tiktok_workflow.agents.ai_provider import AIProvider, DifferentiationConstraints
from tiktok_workflow.agents.base_agent import AccountAgent, align_segments_to_beat_drop
from tiktok_workflow.config import AccountsConfig
from tiktok_workflow.faceless import (
    FacelessGenerator,
    FacelessPlan,
    RuleBasedFacelessGenerator,
    render_faceless_video,
)
from tiktok_workflow.models import (
    EditPlan,
    JobStatus,
    PublishTarget,
    TextMode,
    VideoJob,
    utc_now,
)
from tiktok_workflow.music import analyze_music_beats
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.video_editor import detect_silences, probe_has_audio, render_video

if TYPE_CHECKING:
    from tiktok_workflow.learning import LearningEngine


def _parse_iso(ts: str) -> datetime:
    parsed = datetime.fromisoformat(ts)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def resolve_target_accounts(target_selection: str) -> list[str]:
    """Map Telegram account picker keys to ordered account IDs."""
    mapping = {
        "all_accounts": ["face_a", "account_c", "face_b"],
        "both_faces": ["face_a", "account_c"],
        "face_a": ["face_a"],
        "account_c": ["account_c"],
        "face_b": ["face_b"],
    }
    if target_selection not in mapping:
        raise ValueError(f"Unknown target selection: {target_selection!r}")
    return mapping[target_selection]


class AgentOrchestrator:
    """Routes each video to dedicated account agents and guarantees multi-account uniqueness."""

    def __init__(
        self,
        *,
        accounts_config: AccountsConfig,
        ai_provider: AIProvider,
        storage: WorkflowStorage | None = None,
        rendered_dir: Path | str = Path("data/rendered"),
        learning_engine: LearningEngine | None = None,
        faceless_generator: FacelessGenerator | None = None,
        faceless_dir: Path | str | None = None,
    ) -> None:
        self.accounts_config = accounts_config
        self.ai_provider = ai_provider
        self.storage = storage
        self.rendered_dir = Path(rendered_dir)
        self.learning_engine = learning_engine
        self.faceless_generator: FacelessGenerator = (
            faceless_generator or RuleBasedFacelessGenerator()
        )
        self.faceless_dir = (
            Path(faceless_dir)
            if faceless_dir is not None
            else self.rendered_dir.parent / "faceless"
        )
        self.agents: dict[str, AccountAgent] = {
            account_id: AccountAgent(profile=profile, ai_provider=ai_provider)
            for account_id, profile in accounts_config.accounts.items()
        }

    def get_agent(self, account_id: str) -> AccountAgent:
        if account_id not in self.agents:
            raise KeyError(f"No agent registered for account_id {account_id!r}")
        return self.agents[account_id]

    async def plan_for_selection(
        self,
        *,
        target_selection: str,
        video_path: Path,
        video_duration_sec: float,
        base_scheduled_at: str | None = None,
        theme_override: str | None = None,
        music_path: str | None = None,
        stagger: bool = True,
    ) -> list[tuple[EditPlan, str]]:
        """Generate differentiated (EditPlan, scheduled_at_iso) pairs for target accounts."""
        account_ids = resolve_target_accounts(target_selection)
        base_dt = _parse_iso(base_scheduled_at) if base_scheduled_at else utc_now() + timedelta(minutes=15)
        min_gap = timedelta(hours=self.accounts_config.min_stagger_hours)
        silence_ranges = (
            await asyncio.to_thread(detect_silences, video_path)
            if video_path.exists()
            else None
        )
        beat_analysis = (
            await asyncio.to_thread(analyze_music_beats, Path(music_path))
            if music_path and Path(music_path).exists()
            else None
        )

        results: list[tuple[EditPlan, str]] = []
        primary_plan: EditPlan | None = None
        primary_schedule_iso: str | None = None
        prev_schedule_dt: datetime | None = None

        for idx, account_id in enumerate(account_ids):
            agent = self.get_agent(account_id)
            constraints: DifferentiationConstraints | None = None
            apply_override = theme_override

            if idx > 0:
                if agent.profile.creative_mode:
                    # Keep creative_mode accounts unrestricted and free from theme override collisions.
                    apply_override = None
                elif primary_plan is not None:
                    constraints = DifferentiationConstraints(
                        avoid_theme_id=primary_plan.theme_id,
                        avoid_hashtags=list(primary_plan.hashtags),
                        avoid_caption=primary_plan.caption,
                        avoid_scheduled_at=primary_schedule_iso,
                    )
                    if apply_override == primary_plan.theme_id:
                        apply_override = None

            playbook_ctx = (
                self.learning_engine.build_prompt_context(account_id)
                if self.learning_engine is not None
                else ""
            )
            plan = await agent.generate_plan(
                video_path=video_path,
                video_duration_sec=video_duration_sec,
                theme_override=apply_override,
                constraints=constraints,
                playbook_context=playbook_ctx,
                silence_ranges=silence_ranges,
                beat_analysis=beat_analysis,
            )

            sched_dt = base_dt
            if stagger and prev_schedule_dt is not None and (sched_dt - prev_schedule_dt) < min_gap:
                sched_dt = prev_schedule_dt + min_gap

            sched_iso = sched_dt.astimezone(timezone.utc).isoformat()
            prev_schedule_dt = sched_dt
            if idx == 0:
                primary_plan = plan
                primary_schedule_iso = sched_iso

            results.append((plan, sched_iso))

        if len(results) >= 2 and not self.accounts_config.get(results[1][0].account_id).creative_mode:
            pair = self.ensure_differentiated_pair(results[0], results[1], stagger=stagger)
            results[0], results[1] = pair[0], pair[1]
            if len(results) >= 3 and stagger:
                dt_second = _parse_iso(results[1][1])
                dt_third = _parse_iso(results[2][1])
                if (dt_third - dt_second) < min_gap:
                    dt_third = dt_second + min_gap
                results[2] = (results[2][0], dt_third.astimezone(timezone.utc).isoformat())
        return results

    def ensure_differentiated_pair(
        self,
        first: tuple[EditPlan, str],
        second: tuple[EditPlan, str],
        *,
        stagger: bool = True,
    ) -> list[tuple[EditPlan, str]]:
        """Post-validate Face A vs Face B so themes, tags, copy, framing, and times never collide."""
        plan_a, sched_a = first
        plan_b, sched_b = second
        profile_b = self.accounts_config.get(plan_b.account_id)

        # 1. Distinct visual theme
        if plan_b.theme_id == plan_a.theme_id:
            alternatives = [t for t in profile_b.visual_theme_pool if t != plan_a.theme_id]
            if alternatives:
                plan_b.theme_id = alternatives[0]

        # 2. Zero hashtag overlap
        tags_a_lower = {t.lower() for t in plan_a.hashtags}
        unique_b = [t for t in plan_b.hashtags if t.lower() not in tags_a_lower]
        seen_b = {t.lower() for t in unique_b}
        for candidate in profile_b.hashtag_pool:
            if len(unique_b) >= 5:
                break
            norm = candidate if candidate.startswith("#") else f"#{candidate}"
            if norm.lower() not in tags_a_lower and norm.lower() not in seen_b:
                unique_b.append(norm)
                seen_b.add(norm.lower())
        plan_b.hashtags = unique_b

        # 3. Distinct caption
        if plan_b.caption.strip().lower() == plan_a.caption.strip().lower():
            plan_b.caption = f"Different angle: {plan_b.caption.strip()}"

        # 4. Distinct zoom/cut framing if identical single segment
        if (
            len(plan_a.segments) == 1
            and len(plan_b.segments) == 1
            and abs(plan_a.segments[0].zoom_factor - plan_b.segments[0].zoom_factor) < 0.03
        ):
            plan_b.segments[0].zoom_factor = round(min(1.30, plan_a.segments[0].zoom_factor + 0.12), 2)

        # 5. Enforce text_mode on paired accounts
        for plan in (plan_a, plan_b):
            prof = self.accounts_config.get(plan.account_id)
            if prof.text_mode == TextMode.CAPTION_ONLY:
                plan.overlays = []
                plan.subtitles = []
            elif prof.text_mode == TextMode.SUBTITLES_ONLY:
                plan.overlays = []

        # 6. Staggered posting time (when enabled)
        if stagger:
            dt_a = _parse_iso(sched_a)
            dt_b = _parse_iso(sched_b)
            min_gap = timedelta(hours=self.accounts_config.min_stagger_hours)
            if abs(dt_b - dt_a) < min_gap:
                dt_b = dt_a + min_gap
            sched_b = dt_b.astimezone(timezone.utc).isoformat()

        return [(plan_a, sched_a), (plan_b, sched_b)]

    async def create_and_render_jobs(
        self,
        *,
        batch_id: str,
        chat_id: int,
        user_id: int,
        target_selection: str,
        source_video_path: Path,
        video_duration_sec: float,
        base_scheduled_at: str | None = None,
        theme_override: str | None = None,
        music_path: str | None = None,
        publish_target: PublishTarget = PublishTarget.DRAFT,
        stagger: bool = True,
        render: bool = True,
    ) -> list[VideoJob]:
        """Run agents, render per-account MP4 files, and persist awaiting-review VideoJobs."""
        planned = await self.plan_for_selection(
            target_selection=target_selection,
            video_path=source_video_path,
            video_duration_sec=video_duration_sec,
            base_scheduled_at=base_scheduled_at,
            theme_override=theme_override,
            music_path=music_path,
            stagger=stagger,
        )

        source_has_audio = (
            await asyncio.to_thread(probe_has_audio, source_video_path)
            if source_video_path.exists()
            else True
        )

        self.rendered_dir.mkdir(parents=True, exist_ok=True)
        jobs: list[VideoJob] = []

        for plan, sched_iso in planned:
            plan.music_path = music_path
            if not source_has_audio:
                plan.subtitles = []
            job_id = uuid.uuid4().hex[:12]
            output_path = self.rendered_dir / f"{batch_id}_{plan.account_id}_{job_id}.mp4"
            profile = self.accounts_config.get(plan.account_id)

            if render:
                await render_video(
                    source_path=source_video_path,
                    output_path=output_path,
                    edit_plan=plan,
                    account_profile=profile,
                )

            job = VideoJob(
                job_id=job_id,
                batch_id=batch_id,
                chat_id=chat_id,
                user_id=user_id,
                account_id=plan.account_id,
                source_video_path=str(source_video_path),
                rendered_video_path=str(output_path),
                theme_id=plan.theme_id,
                edit_plan_json=json.dumps(plan.to_dict()),
                caption=plan.caption,
                hashtags=list(plan.hashtags),
                status=JobStatus.AWAITING_REVIEW,
                scheduled_at=sched_iso,
                music_path=music_path,
                publish_target=publish_target,
            )
            if self.storage is not None:
                self.storage.save_job(job)
            jobs.append(job)

        return jobs

    async def create_and_render_faceless_job(
        self,
        *,
        batch_id: str,
        chat_id: int,
        user_id: int,
        account_id: str = "face_b",
        hook_style: str = "trending_auto",
        topic: str | None = None,
        base_scheduled_at: str | None = None,
        theme_override: str | None = None,
        music_path: str | None = None,
        publish_target: PublishTarget = PublishTarget.DRAFT,
        render: bool = True,
    ) -> VideoJob:
        """Generate a faceless narrated script, 9:16 visuals, TTS audio, and render MP4."""
        profile = self.accounts_config.get(account_id)
        job_id = uuid.uuid4().hex[:12]
        assets_dir = self.faceless_dir / f"{batch_id}_{job_id}"
        playbook_ctx = (
            self.learning_engine.build_prompt_context(account_id)
            if self.learning_engine is not None
            else ""
        )
        plan = await self.faceless_generator.generate_plan(
            account=profile,
            assets_dir=assets_dir,
            hook_style=hook_style,
            topic=topic,
            theme_override=theme_override,
            playbook_context=playbook_ctx,
            synthesize_assets=render,
        )
        plan.music_path = music_path

        self.rendered_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.rendered_dir / f"{batch_id}_{account_id}_{job_id}.mp4"
        if render:
            await render_faceless_video(
                plan=plan,
                output_path=output_path,
                account_profile=profile,
            )

        sched_dt = (
            _parse_iso(base_scheduled_at)
            if base_scheduled_at
            else utc_now() + timedelta(minutes=15)
        )
        sched_iso = sched_dt.astimezone(timezone.utc).isoformat()

        job = VideoJob(
            job_id=job_id,
            batch_id=batch_id,
            chat_id=chat_id,
            user_id=user_id,
            account_id=account_id,
            source_video_path=str(assets_dir),
            rendered_video_path=str(output_path),
            theme_id=plan.theme_id,
            edit_plan_json=json.dumps(plan.to_dict()),
            caption=plan.caption,
            hashtags=list(plan.hashtags),
            status=JobStatus.AWAITING_REVIEW,
            scheduled_at=sched_iso,
            music_path=music_path,
            publish_target=publish_target,
        )
        if self.storage is not None:
            self.storage.save_job(job)
        return job

    async def rerender_job_with_theme(
        self,
        job: VideoJob,
        new_theme_id: str,
        *,
        render: bool = True,
    ) -> VideoJob:
        """Apply a different visual theme to an existing job and re-render its video."""
        payload = json.loads(job.edit_plan_json)
        profile = self.accounts_config.get(job.account_id)
        output_path = Path(job.rendered_video_path)

        if payload.get("mode") == "faceless":
            plan = FacelessPlan.from_dict(payload)
            plan.theme_id = new_theme_id
            if plan.music_path is None and job.music_path:
                plan.music_path = job.music_path
            if render:
                await render_faceless_video(
                    plan=plan,
                    output_path=output_path,
                    account_profile=profile,
                )
            job.theme_id = new_theme_id
            job.edit_plan_json = json.dumps(plan.to_dict())
        else:
            plan_edit = EditPlan.from_dict(payload)
            plan_edit.theme_id = new_theme_id
            if plan_edit.music_path is None and job.music_path:
                plan_edit.music_path = job.music_path
            if render:
                await render_video(
                    source_path=Path(job.source_video_path),
                    output_path=output_path,
                    edit_plan=plan_edit,
                    account_profile=profile,
                )
            job.theme_id = new_theme_id
            job.edit_plan_json = json.dumps(plan_edit.to_dict())

        if self.storage is not None:
            self.storage.save_job(job)
        return job

    async def rerender_job_with_music(
        self,
        job: VideoJob,
        new_music_path: str | None,
        *,
        render: bool = True,
    ) -> VideoJob:
        """Apply or remove background music on an existing job and re-render its video."""
        payload = json.loads(job.edit_plan_json)
        profile = self.accounts_config.get(job.account_id)
        output_path = Path(job.rendered_video_path)

        if payload.get("mode") == "faceless":
            plan = FacelessPlan.from_dict(payload)
            plan.music_path = new_music_path
            if render:
                await render_faceless_video(
                    plan=plan,
                    output_path=output_path,
                    account_profile=profile,
                )
            job.music_path = new_music_path
            job.edit_plan_json = json.dumps(plan.to_dict())
        else:
            plan_edit = EditPlan.from_dict(payload)
            plan_edit.music_path = new_music_path
            if new_music_path and Path(new_music_path).exists():
                beat_analysis = await asyncio.to_thread(analyze_music_beats, Path(new_music_path))
                if beat_analysis is not None:
                    plan_edit.segments = align_segments_to_beat_drop(
                        plan_edit.segments,
                        beat_analysis,
                        creative_mode=profile.creative_mode,
                        account_id=profile.account_id,
                    )
            if render:
                await render_video(
                    source_path=Path(job.source_video_path),
                    output_path=output_path,
                    edit_plan=plan_edit,
                    account_profile=profile,
                )
            job.music_path = new_music_path
            job.edit_plan_json = json.dumps(plan_edit.to_dict())

        if self.storage is not None:
            self.storage.save_job(job)
        return job
