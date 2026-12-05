"""Per-account agent wrapper enforcing persona, theme pool, and text-mode policies."""

from __future__ import annotations

from pathlib import Path

from tiktok_workflow.agents.ai_provider import AIProvider, DifferentiationConstraints
from tiktok_workflow.models import (
    AccountProfile,
    EditPlan,
    SubtitleCue,
    TextMode,
    TextOverlayCue,
    VideoSegment,
)
from tiktok_workflow.themes import THEMES


def _normalize_hashtag(tag: str) -> str:
    cleaned = tag.strip().replace(" ", "")
    if not cleaned:
        return ""
    if not cleaned.startswith("#"):
        cleaned = f"#{cleaned}"
    return cleaned


class AccountAgent:
    """Dedicated isolated agent for a single managed TikTok account."""

    def __init__(self, profile: AccountProfile, ai_provider: AIProvider) -> None:
        self.profile = profile
        self.ai_provider = ai_provider

    async def generate_plan(
        self,
        *,
        video_path: Path,
        video_duration_sec: float,
        theme_override: str | None = None,
        constraints: DifferentiationConstraints | None = None,
    ) -> EditPlan:
        plan = await self.ai_provider.plan_edit(
            video_path=video_path,
            video_duration_sec=video_duration_sec,
            account=self.profile,
            theme_override=theme_override,
            constraints=constraints,
        )
        return self._sanitize_plan(
            plan=plan,
            video_duration_sec=video_duration_sec,
            theme_override=theme_override,
            constraints=constraints,
        )

    def _sanitize_plan(
        self,
        *,
        plan: EditPlan,
        video_duration_sec: float,
        theme_override: str | None,
        constraints: DifferentiationConstraints | None,
    ) -> EditPlan:
        duration = max(1.0, float(video_duration_sec))
        plan.account_id = self.profile.account_id

        # 1. Clamp and validate kept segments (strictly ascending, non-overlapping).
        clean_segments: list[VideoSegment] = []
        last_end = 0.0
        for seg in sorted(plan.segments, key=lambda s: s.start_sec):
            start = max(last_end, max(0.0, min(duration, float(seg.start_sec))))
            end = max(0.0, min(duration, float(seg.end_sec)))
            if end - start >= 0.2:
                clean_segments.append(
                    VideoSegment(
                        start_sec=round(start, 3),
                        end_sec=round(end, 3),
                        zoom_factor=max(1.0, min(1.4, float(seg.zoom_factor))),
                        crop_x_offset=max(-0.25, min(0.25, float(seg.crop_x_offset))),
                        reason=seg.reason,
                    )
                )
                last_end = end
        if not clean_segments:
            clean_segments = [
                VideoSegment(
                    start_sec=0.0,
                    end_sec=round(duration, 3),
                    zoom_factor=1.04,
                    crop_x_offset=0.0,
                    reason="Fallback full duration segment",
                )
            ]
        plan.segments = clean_segments

        # 2. Validate visual theme against account pool / explicit override.
        avoid_theme = constraints.avoid_theme_id if constraints else None
        if theme_override and theme_override in THEMES:
            plan.theme_id = theme_override
        else:
            if plan.theme_id not in self.profile.visual_theme_pool:
                plan.theme_id = self.profile.default_theme_id
            if avoid_theme and plan.theme_id == avoid_theme:
                alternatives = [t for t in self.profile.visual_theme_pool if t != avoid_theme]
                if alternatives:
                    plan.theme_id = alternatives[0]

        # 3. Enforce account text_mode strictly.
        if self.profile.text_mode == TextMode.CAPTION_ONLY:
            plan.overlays = []
            plan.subtitles = []
        else:
            if not plan.overlays:
                first = plan.segments[0]
                plan.overlays = [
                    TextOverlayCue(
                        start_sec=first.start_sec,
                        end_sec=round(min(first.end_sec, first.start_sec + 3.5), 3),
                        text="WATCH THIS",
                        position="top_hook",
                    )
                ]
            if not plan.subtitles:
                first = plan.segments[0]
                plan.subtitles = [
                    SubtitleCue(
                        start_sec=first.start_sec,
                        end_sec=round(min(first.end_sec, first.start_sec + 3.0), 3),
                        text=plan.caption[:72] or "Watch till the end.",
                    )
                ]

        # 4. Normalize and deduplicate hashtags while respecting negative constraints.
        avoid_tags = {
            _normalize_hashtag(t).lower()
            for t in (constraints.avoid_hashtags if constraints else [])
        }
        seen: set[str] = set()
        clean_tags: list[str] = []
        for raw_tag in plan.hashtags:
            norm = _normalize_hashtag(raw_tag)
            if norm and norm.lower() not in avoid_tags and norm.lower() not in seen:
                seen.add(norm.lower())
                clean_tags.append(norm)

        for pool_tag in self.profile.hashtag_pool:
            if len(clean_tags) >= 5:
                break
            norm = _normalize_hashtag(pool_tag)
            if norm and norm.lower() not in avoid_tags and norm.lower() not in seen:
                seen.add(norm.lower())
                clean_tags.append(norm)
        plan.hashtags = clean_tags

        if not plan.caption.strip():
            plan.caption = f"New clip for {self.profile.short_label}."

        return plan
