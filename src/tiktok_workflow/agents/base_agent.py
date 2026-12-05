"""Per-account agent wrapper enforcing persona, theme pool, and text-mode policies."""

from __future__ import annotations

import inspect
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

VALID_EFFECTS = {
    "none",
    "bw_noir",
    "dreamy_glow",
    "mirror",
    "vibrant_pop",
    "vintage_film",
    "warm_glow",
    "cinematic_teal",
}
VALID_OVERLAY_POSITIONS = {"top_hook", "center_impact", "lower_callout"}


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
        playbook_context: str = "",
        silence_ranges: list[tuple[float, float]] | None = None,
    ) -> EditPlan:
        kwargs: dict[str, object] = {
            "video_path": video_path,
            "video_duration_sec": video_duration_sec,
            "account": self.profile,
            "theme_override": theme_override,
            "constraints": constraints,
        }
        try:
            params = inspect.signature(self.ai_provider.plan_edit).parameters
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if accepts_var_kw or "playbook_context" in params:
                kwargs["playbook_context"] = playbook_context
            if accepts_var_kw or "silence_ranges" in params:
                kwargs["silence_ranges"] = silence_ranges
        except (TypeError, ValueError):
            pass

        plan = await self.ai_provider.plan_edit(**kwargs)  # type: ignore[arg-type]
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

        # 1. Clamp and validate kept segments.
        clean_segments: list[VideoSegment] = []
        if self.profile.creative_mode:
            for seg in plan.segments[:10]:
                start = max(0.0, min(duration, float(seg.start_sec)))
                end = max(0.0, min(duration, float(seg.end_sec)))
                if end - start >= 0.2:
                    clean_segments.append(
                        VideoSegment(
                            start_sec=round(start, 3),
                            end_sec=round(end, 3),
                            zoom_factor=round(max(1.0, min(1.65, float(seg.zoom_factor))), 3),
                            crop_x_offset=round(max(-0.25, min(0.25, float(seg.crop_x_offset))), 3),
                            reason=seg.reason,
                            speed=round(max(0.75, min(1.5, float(seg.speed))), 2),
                            crop_y_offset=round(max(-0.25, min(0.25, float(seg.crop_y_offset))), 3),
                            effect=seg.effect if seg.effect in VALID_EFFECTS else "none",
                        )
                    )
        else:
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
                            speed=1.0,
                            crop_y_offset=0.0,
                            effect="none",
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
        elif self.profile.text_mode == TextMode.SUBTITLES_ONLY:
            plan.overlays = []
        else:
            for ov in plan.overlays:
                if ov.position not in VALID_OVERLAY_POSITIONS:
                    ov.position = "top_hook"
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

        if self.profile.creative_mode:
            clean_tags = clean_tags[:8]
            if not clean_tags:
                clean_tags = [
                    _normalize_hashtag(t) for t in self.profile.hashtag_pool[:5] if t.strip()
                ]
        else:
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
