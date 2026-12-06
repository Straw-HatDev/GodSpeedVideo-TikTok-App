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
    video_duration_sec: float | None = None,
) -> list[VideoSegment]:
    """Slice/align monotonic mixtape segments so visual cuts land directly on audio beats."""
    raw_grid = beat_analysis.all_beats or beat_analysis.post_drop_beats
    if not segments or not raw_grid:
        return segments

    max_segments = 12
    drop_sec = round(float(beat_analysis.beat_drop_sec), 3)
    beat_grid = sorted({round(float(b), 3) for b in raw_grid if b >= 0.35})
    if not beat_grid:
        beat_grid = [drop_sec]

    # Normalize input segments into strictly ascending monotonic spans within [0, total_dur].
    mono_segments: list[VideoSegment] = []
    last_end = 0.0
    for seg in sorted(segments, key=lambda s: s.start_sec):
        s = max(last_end, float(seg.start_sec))
        e = float(seg.end_sec)
        if video_duration_sec is not None:
            e = min(float(video_duration_sec), e)
        if e - s >= 0.25:
            mono_segments.append(
                VideoSegment(
                    start_sec=round(s, 3),
                    end_sec=round(e, 3),
                    zoom_factor=seg.zoom_factor,
                    crop_x_offset=seg.crop_x_offset,
                    reason=seg.reason,
                    speed=max(0.85, min(1.35, float(seg.speed))),
                    crop_y_offset=seg.crop_y_offset,
                    effect=seg.effect if seg.effect in VALID_EFFECTS else "none",
                )
            )
            last_end = e
    if not mono_segments:
        return segments

    zooms_by_acc = {
        "face_a": (1.14, 1.05, 1.20, 1.08),
        "face_b": (1.26, 1.14, 1.32, 1.18),
        "account_c": (1.22, 1.10, 1.28, 1.14),
    }
    xs_by_acc = {
        "face_a": (0.04, 0.0, -0.04, 0.02),
        "face_b": (0.0, 0.08, -0.08, 0.05),
        "account_c": (0.06, -0.06, 0.04, -0.04),
    }
    fxs_by_acc = {
        "face_a": ("none", "warm_glow", "none", "dreamy_glow"),
        "face_b": ("vibrant_pop", "none", "cinematic_teal", "dreamy_glow", "warm_glow"),
        "account_c": ("cinematic_teal", "none", "vibrant_pop", "none"),
    }
    zooms = zooms_by_acc.get(account_id, (1.18, 1.08, 1.24, 1.12))
    xs = xs_by_acc.get(account_id, (0.04, -0.04, 0.02, -0.02))
    fxs = fxs_by_acc.get(account_id, ("none", "vibrant_pop", "none", "cinematic_teal"))

    total_source_span = sum(s.duration() for s in mono_segments)
    total_src_end = max(s.end_sec for s in mono_segments)
    if video_duration_sec is not None:
        total_src_end = max(total_src_end, float(video_duration_sec))

    # If the plan is a single long continuous span (e.g. fallback or full clip) and we have room,
    # build mixtape highlight slices synced to the beat grid while staying monotonic.
    if len(mono_segments) == 1 and mono_segments[0].duration() >= 4.0 and len(beat_grid) >= 2:
        base = mono_segments[0]
        target_out = min(total_src_end - base.start_sec, max(6.0, total_src_end * 0.72))
        usable_beats = [b for b in beat_grid if 0.45 <= b <= target_out - 0.45]
        selected_beats: list[float] = []
        last_b = 0.0
        for b in usable_beats:
            if len(selected_beats) >= max_segments - 1:
                break
            if b - last_b >= 0.55 and target_out - b >= 0.45:
                selected_beats.append(b)
                last_b = b

        if selected_beats:
            out_bounds = [0.0, *selected_beats, target_out]
            n_slices = len(out_bounds) - 1
            extra_slack = max(0.0, (base.end_sec - base.start_sec) - target_out)
            stride_gap = (extra_slack / max(1, n_slices - 1)) if n_slices > 1 and extra_slack >= 0.8 else 0.0
            src_cursor = base.start_sec
            result: list[VideoSegment] = []
            for idx in range(n_slices):
                slice_dur = out_bounds[idx + 1] - out_bounds[idx]
                src_s = round(src_cursor, 3)
                src_e = round(min(base.end_sec, src_s + slice_dur), 3)
                if src_e - src_s < 0.25:
                    continue
                is_drop = abs(out_bounds[idx] - drop_sec) <= 0.25
                is_post_drop = out_bounds[idx] >= drop_sec - 0.05
                if idx == 0:
                    zoom = base.zoom_factor
                    cx = base.crop_x_offset
                    cy = 0.0
                    fx = "none"
                    tag = "Mixtape beat opener"
                else:
                    zoom = zooms[idx % len(zooms)] + (0.06 if is_drop else 0.0)
                    cx = xs[idx % len(xs)]
                    cy = (-0.03 if idx % 2 else 0.03) if (creative_mode or is_post_drop) else 0.0
                    fx = fxs[idx % len(fxs)] if (is_post_drop or creative_mode) else "none"
                    tag = "Beat drop hit" if is_drop else f"Beat cut #{idx + 1}"
                result.append(
                    VideoSegment(
                        start_sec=src_s,
                        end_sec=src_e,
                        zoom_factor=round(min(1.55, zoom), 3),
                        crop_x_offset=cx,
                        reason=tag,
                        speed=1.0,
                        crop_y_offset=cy,
                        effect=fx,
                    )
                )
                src_cursor = min(base.end_sec, src_e + stride_gap)
            if result:
                return result

    # Multi-segment plan: preserve AI-selected segments while snapping/splitting internal spans to beats.
    result = []
    out_cursor = 0.0
    cut_idx = 0

    for seg_idx, seg in enumerate(mono_segments):
        speed = max(0.85, min(1.35, float(seg.speed)))
        seg_out_dur = seg.duration() / speed
        if seg_out_dur < 0.25:
            continue
        seg_out_start = out_cursor
        seg_out_end = out_cursor + seg_out_dur
        out_cursor = seg_out_end

        remaining_segs = len(mono_segments) - seg_idx - 1
        budget_left = max(1, max_segments - len(result) - remaining_segs)

        raw_cuts = [
            b
            for b in beat_grid
            if seg_out_start + 0.45 <= b <= seg_out_end - 0.45
        ]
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
            if src_e - src_s < 0.25:
                continue

            is_drop = abs(sub_out_s - drop_sec) <= 0.25
            is_post_drop = sub_out_s >= drop_sec - 0.05
            if cut_idx == 0 and total_source_span > 0:
                zoom = seg.zoom_factor
                cx = seg.crop_x_offset
                cy = seg.crop_y_offset
                fx = seg.effect
                tag = seg.reason or "Beat-synced opener"
            else:
                zoom = zooms[cut_idx % len(zooms)] + (0.05 if is_drop else 0.0)
                cx = xs[cut_idx % len(xs)]
                cy = (-0.03 if cut_idx % 2 else 0.03) if (creative_mode or is_post_drop) else 0.0
                fx = (
                    seg.effect
                    if seg.effect != "none" and b_idx == 0
                    else (fxs[cut_idx % len(fxs)] if (is_post_drop or creative_mode) else "none")
                )
                tag = "Beat drop hit" if is_drop else f"Beat cut #{cut_idx + 1}"

            result.append(
                VideoSegment(
                    start_sec=src_s,
                    end_sec=src_e,
                    zoom_factor=round(min(1.55, zoom), 3),
                    crop_x_offset=cx,
                    reason=tag,
                    speed=speed,
                    crop_y_offset=cy,
                    effect=fx,
                )
            )
            cut_idx += 1

    return result or mono_segments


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
        edit_style: str = "standard",
    ) -> EditPlan:
        style = "edit" if edit_style == "edit" else "standard"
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
            if accepts_var_kw or "edit_style" in params:
                kwargs["edit_style"] = style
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
            edit_style=style,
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
        edit_style: str = "standard",
    ) -> EditPlan:
        duration = max(1.0, float(video_duration_sec))
        style = "edit" if edit_style == "edit" else "standard"
        plan.account_id = self.profile.account_id
        plan.edit_style = style

        # 1. Clamp and validate kept segments (always ascending/monotonic to stay single-decoder RAM-safe).
        clean_segments: list[VideoSegment] = []
        last_end = 0.0
        for seg in sorted(plan.segments, key=lambda s: s.start_sec):
            start = max(last_end, max(0.0, min(duration, float(seg.start_sec))))
            end = max(0.0, min(duration, float(seg.end_sec)))
            if end - start >= 0.2:
                if style == "edit":
                    clean_segments.append(
                        VideoSegment(
                            start_sec=round(start, 3),
                            end_sec=round(end, 3),
                            zoom_factor=round(max(1.0, min(1.55, float(seg.zoom_factor))), 3),
                            crop_x_offset=round(max(-0.25, min(0.25, float(seg.crop_x_offset))), 3),
                            reason=seg.reason,
                            speed=round(max(0.85, min(1.35, float(seg.speed))), 2),
                            crop_y_offset=round(max(-0.25, min(0.25, float(seg.crop_y_offset))), 3),
                            effect=seg.effect if seg.effect in VALID_EFFECTS else "none",
                        )
                    )
                else:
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

        if style == "edit":
            clean_segments = clean_segments[:12]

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
        if style == "edit" and beat_analysis is not None:
            clean_segments = align_segments_to_beat_drop(
                clean_segments,
                beat_analysis,
                creative_mode=True,
                account_id=self.profile.account_id,
                video_duration_sec=duration,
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

        # 3. Enforce edit_style text policy: Standard keeps spoken-only bottom subtitles; Edit keeps no text.
        if style == "edit" or self.profile.text_mode == TextMode.CAPTION_ONLY:
            plan.overlays = []
            plan.subtitles = []
        else:
            plan.overlays = []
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
