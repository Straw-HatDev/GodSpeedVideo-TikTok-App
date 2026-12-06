"""Per-account agent wrapper enforcing persona, theme pool, and text-mode policies."""

from __future__ import annotations

import inspect
import re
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
from tiktok_workflow.music import MusicBeatAnalysis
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

_MUSIC_NOTE_GLYPHS = ("♪", "♫", "🎵", "🎶")
_NON_SPEECH_SUBTITLE_RE = re.compile(
    r"^\s*[\[\(]\s*[^\]\)]*(?:music|song|singing|lyrics|beat|instrumental|"
    r"applause|laughter|silence|sfx|sound|humming|audio|intro|outro|chorus|drop)"
    r"[^\]\)]*[\]\)]\s*$",
    re.IGNORECASE,
)
_PURE_BRACKET_TAG_RE = re.compile(r"^\s*(?:[\[\(][^\]\)]+[\]\)]\s*)+$")


def filter_spoken_subtitles(
    subtitles: list[SubtitleCue],
    *,
    silence_ranges: list[tuple[float, float]] | None = None,
) -> list[SubtitleCue]:
    """Keep only cues that represent spoken human dialogue (drop music/lyrics/silence cues)."""
    merged_silences: list[tuple[float, float]] = []
    if silence_ranges:
        for s, e in sorted(silence_ranges):
            if e <= s:
                continue
            if merged_silences and s <= merged_silences[-1][1]:
                prev_s, prev_e = merged_silences[-1]
                merged_silences[-1] = (prev_s, max(prev_e, e))
            else:
                merged_silences.append((float(s), float(e)))

    kept: list[SubtitleCue] = []
    for cue in subtitles:
        text = cue.text.strip()
        if not text:
            continue
        if any(glyph in text for glyph in _MUSIC_NOTE_GLYPHS):
            continue
        if _NON_SPEECH_SUBTITLE_RE.match(text) or _PURE_BRACKET_TAG_RE.match(text):
            continue

        dur = float(cue.end_sec) - float(cue.start_sec)
        if dur <= 0.05:
            continue

        if merged_silences:
            silent_overlap = 0.0
            for s, e in merged_silences:
                ov_s = max(float(cue.start_sec), s)
                ov_e = min(float(cue.end_sec), e)
                if ov_e > ov_s:
                    silent_overlap += ov_e - ov_s
            if silent_overlap / dur >= 0.85:
                continue

        kept.append(cue)
    return kept


def align_segments_to_beat_drop(
    segments: list[VideoSegment],
    beat_analysis: MusicBeatAnalysis,
    *,
    creative_mode: bool = False,
    account_id: str = "face_a",
) -> list[VideoSegment]:
    """Keep pre-drop footage smooth and split post-drop footage along music beats."""
    if not segments or not beat_analysis.post_drop_beats:
        return segments

    is_monotonic = all(
        segments[i].start_sec >= segments[i - 1].end_sec for i in range(1, len(segments))
    )
    max_segments = 10 if (creative_mode and not is_monotonic) else 14
    drop_sec = float(beat_analysis.beat_drop_sec)
    beat_grid = sorted({round(float(b), 3) for b in beat_analysis.post_drop_beats if b >= drop_sec - 0.05})
    if not beat_grid:
        beat_grid = [round(drop_sec, 3)]

    result: list[VideoSegment] = []
    out_cursor = 0.0
    post_beat_idx = 0

    for seg_idx, seg in enumerate(segments):
        speed = max(0.75, min(1.5, float(seg.speed))) if creative_mode else 1.0
        seg_out_dur = seg.duration() / speed
        if seg_out_dur < 0.2:
            continue
        seg_out_start = out_cursor
        seg_out_end = out_cursor + seg_out_dur
        out_cursor = seg_out_end

        remaining_segs = len(segments) - seg_idx - 1
        budget_left = max(1, max_segments - len(result) - remaining_segs)

        raw_cuts = [
            b
            for b in beat_grid
            if seg_out_start + 0.45 <= b <= seg_out_end - 0.45
        ]
        # Ensure we can accommodate up to budget_left slices inside this segment.
        chosen_cuts: list[float] = []
        last_pt = seg_out_start
        max_cuts = max(0, budget_left - 1)
        for cand in raw_cuts:
            if len(chosen_cuts) >= max_cuts:
                break
            if cand - last_pt >= 0.45 and seg_out_end - cand >= 0.45:
                chosen_cuts.append(cand)
                last_pt = cand

        boundaries = [seg_out_start, *chosen_cuts, seg_out_end]
        for b_idx in range(len(boundaries) - 1):
            sub_out_s = boundaries[b_idx]
            sub_out_e = boundaries[b_idx + 1]
            src_s = round(seg.start_sec + (sub_out_s - seg_out_start) * speed, 3)
            src_e = round(seg.start_sec + (sub_out_e - seg_out_start) * speed, 3)
            if src_e - src_s < 0.2:
                continue

            is_post_drop = sub_out_s >= drop_sec - 0.05
            if not is_post_drop:
                result.append(
                    VideoSegment(
                        start_sec=src_s,
                        end_sec=src_e,
                        zoom_factor=seg.zoom_factor,
                        crop_x_offset=seg.crop_x_offset,
                        reason=seg.reason or "Pre-drop smooth build-up",
                        speed=speed if creative_mode else 1.0,
                        crop_y_offset=seg.crop_y_offset if creative_mode else 0.0,
                        effect=seg.effect if creative_mode else "none",
                    )
                )
            else:
                if creative_mode:
                    zooms = (1.26, 1.16, 1.34, 1.20)
                    xs = (0.0, 0.08, -0.08, 0.05)
                    ys = (-0.04, 0.04, -0.02, 0.02)
                    fxs = ("vibrant_pop", "none", "cinematic_teal", "dreamy_glow", "warm_glow")
                    zoom = zooms[post_beat_idx % len(zooms)]
                    cx = xs[post_beat_idx % len(xs)]
                    cy = ys[post_beat_idx % len(ys)]
                    fx = fxs[post_beat_idx % len(fxs)] if seg.effect == "none" or post_beat_idx == 0 else seg.effect
                elif account_id == "account_c":
                    zooms = (1.22, 1.12, 1.24, 1.14)
                    xs = (0.06, -0.06, 0.04, -0.04)
                    zoom = zooms[post_beat_idx % len(zooms)]
                    cx = xs[post_beat_idx % len(xs)]
                    cy = 0.0
                    fx = "none"
                else:
                    zooms = (1.14, 1.04, 1.12, 1.06)
                    xs = (0.04, 0.0, -0.04, 0.0)
                    zoom = zooms[post_beat_idx % len(zooms)]
                    cx = xs[post_beat_idx % len(xs)]
                    cy = 0.0
                    fx = "none"

                tag = "Beat drop hit" if post_beat_idx == 0 else f"Post-drop beat cut #{post_beat_idx + 1}"
                result.append(
                    VideoSegment(
                        start_sec=src_s,
                        end_sec=src_e,
                        zoom_factor=zoom,
                        crop_x_offset=cx,
                        reason=tag,
                        speed=speed if creative_mode else 1.0,
                        crop_y_offset=cy,
                        effect=fx,
                    )
                )
                post_beat_idx += 1

    return result or segments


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
        beat_analysis: MusicBeatAnalysis | None = None,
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
            if accepts_var_kw or "beat_analysis" in params:
                kwargs["beat_analysis"] = beat_analysis
        except (TypeError, ValueError):
            pass

        plan = await self.ai_provider.plan_edit(**kwargs)  # type: ignore[arg-type]
        return self._sanitize_plan(
            plan=plan,
            video_duration_sec=video_duration_sec,
            theme_override=theme_override,
            constraints=constraints,
            silence_ranges=silence_ranges,
            beat_analysis=beat_analysis,
        )

    def _sanitize_plan(
        self,
        *,
        plan: EditPlan,
        video_duration_sec: float,
        theme_override: str | None,
        constraints: DifferentiationConstraints | None,
        silence_ranges: list[tuple[float, float]] | None = None,
        beat_analysis: MusicBeatAnalysis | None = None,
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
        if beat_analysis is not None:
            clean_segments = align_segments_to_beat_drop(
                clean_segments,
                beat_analysis,
                creative_mode=self.profile.creative_mode,
                account_id=self.profile.account_id,
            )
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

        # 3. Enforce account text_mode strictly & keep spoken-only subtitles.
        if self.profile.text_mode == TextMode.CAPTION_ONLY:
            plan.overlays = []
            plan.subtitles = []
        elif self.profile.text_mode == TextMode.SUBTITLES_ONLY:
            plan.overlays = []
            plan.subtitles = filter_spoken_subtitles(plan.subtitles, silence_ranges=silence_ranges)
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
            plan.subtitles = filter_spoken_subtitles(plan.subtitles, silence_ranges=silence_ranges)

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
