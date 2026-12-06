"""AI editing directors (Gemini multimodal video analysis + offline rule-based fallback)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from tiktok_workflow.models import (
    AccountProfile,
    EditPlan,
    SubtitleCue,
    TextMode,
    TextOverlayCue,
    VideoSegment,
)
from tiktok_workflow.music import MusicBeatAnalysis


@dataclass(slots=True)
class DifferentiationConstraints:
    """Negative constraints passed to a second agent so edits stay unique per account."""

    avoid_theme_id: str | None = None
    avoid_hashtags: list[str] = field(default_factory=list)
    avoid_caption: str | None = None
    avoid_scheduled_at: str | None = None


class AIProvider(Protocol):
    """Protocol implemented by video-editing AI backends."""

    async def plan_edit(
        self,
        *,
        video_path: Path,
        video_duration_sec: float,
        account: AccountProfile,
        theme_override: str | None = None,
        constraints: DifferentiationConstraints | None = None,
    ) -> EditPlan: ...


class RuleBasedAIProvider:
    """Deterministic offline AI director for local tests and fallback operation."""

    async def plan_edit(
        self,
        *,
        video_path: Path,
        video_duration_sec: float,
        account: AccountProfile,
        theme_override: str | None = None,
        constraints: DifferentiationConstraints | None = None,
    ) -> EditPlan:
        duration = max(3.0, float(video_duration_sec))
        avoid_theme = constraints.avoid_theme_id if constraints else None
        avoid_tags = {t.lower() for t in (constraints.avoid_hashtags if constraints else [])}
        avoid_caption = (constraints.avoid_caption or "").strip().lower() if constraints else ""

        # Select visual theme respecting override and differentiation constraints.
        if theme_override and theme_override in account.visual_theme_pool:
            theme_id = theme_override
        elif theme_override and not account.visual_theme_pool:
            theme_id = theme_override
        else:
            candidates = [t for t in account.visual_theme_pool if t != avoid_theme]
            theme_id = candidates[0] if candidates else account.default_theme_id

        # Build distinct cutting and framing cadence per account style.
        segments = self._build_segments(duration, account)

        # Pick non-overlapping hashtags from the account's dedicated pool.
        hashtags = [t for t in account.hashtag_pool if t.lower() not in avoid_tags][:5]
        if not hashtags:
            hashtags = list(account.hashtag_pool[:5])

        # Build account-specific caption.
        stem_hint = video_path.stem.replace("_", " ").replace("-", " ").strip()
        topic = stem_hint if stem_hint and not stem_hint.isdigit() else "this takeaway"
        if account.account_id == "face_a":
            caption = f"Real talk on {topic} — here is what actually changed things for me."
        elif account.account_id == "account_c":
            caption = f"Hot take: stop overcomplicating {topic}. Use this 3-step breakdown instead."
        else:
            caption = f"Wait until the transition on {topic} — built from scratch."

        if caption.strip().lower() == avoid_caption:
            caption = f"[{account.short_label}] {caption}"

        overlays: list[TextOverlayCue] = []
        subtitles: list[SubtitleCue] = []
        if account.text_mode == TextMode.OVERLAYS_AND_SUBTITLES:
            overlays = self._build_overlays(segments, creative=account.creative_mode)
            subtitles = self._build_subtitles(segments)
        elif account.text_mode == TextMode.SUBTITLES_ONLY:
            subtitles = self._build_subtitles(segments)

        return EditPlan(
            account_id=account.account_id,
            theme_id=theme_id,
            segments=segments,
            overlays=overlays,
            subtitles=subtitles,
            caption=caption,
            hashtags=hashtags,
            edit_notes=(
                f"Cutting={account.cutting_style}, framing={account.framing_bias}, "
                f"theme={theme_id}, original_voice_kept=True"
            ),
        )

    @staticmethod
    def _build_segments(duration: float, account: AccountProfile) -> list[VideoSegment]:
        if account.creative_mode and duration >= 6.0:
            climax_start = round(duration * 0.72, 3)
            climax_end = round(min(duration, climax_start + 2.2), 3)
            setup_end = round(duration * 0.45, 3)
            return [
                VideoSegment(
                    start_sec=climax_start,
                    end_sec=climax_end,
                    zoom_factor=1.28,
                    crop_x_offset=0.04,
                    reason="Cold-open climax hook",
                    speed=1.15,
                    crop_y_offset=-0.04,
                    effect="vibrant_pop",
                ),
                VideoSegment(
                    start_sec=0.0,
                    end_sec=setup_end,
                    zoom_factor=1.06,
                    crop_x_offset=-0.03,
                    reason="Fast setup",
                    speed=1.0,
                    effect="none",
                ),
                VideoSegment(
                    start_sec=setup_end,
                    end_sec=climax_start,
                    zoom_factor=1.35,
                    crop_x_offset=0.06,
                    reason="Dramatic pattern interrupt",
                    speed=0.92,
                    effect="bw_noir",
                ),
                VideoSegment(
                    start_sec=climax_start,
                    end_sec=round(duration, 3),
                    zoom_factor=1.18,
                    crop_x_offset=0.0,
                    reason="Cinematic payoff",
                    speed=1.05,
                    effect="dreamy_glow",
                ),
            ]

        if account.cutting_style == "rapid_jumpcut" and duration >= 8.0:
            # Remove small simulated breathing gaps and apply punch-in zoom alternating.
            cut_points = [
                (0.2, duration * 0.34, 1.18, 0.06, "Punchy hook cut"),
                (duration * 0.37, duration * 0.70, 1.12, -0.05, "Tight core point"),
                (duration * 0.73, max(duration * 0.74, duration - 0.15), 1.22, 0.04, "Strong closer"),
            ]
            return [
                VideoSegment(
                    start_sec=round(s, 3),
                    end_sec=round(e, 3),
                    zoom_factor=z,
                    crop_x_offset=x,
                    reason=r,
                )
                for s, e, z, x, r in cut_points
                if e > s + 0.3
            ]

        if account.cutting_style == "dynamic_beat" and duration >= 6.0:
            mid = duration * 0.50
            return [
                VideoSegment(
                    start_sec=0.0,
                    end_sec=round(mid - 0.1, 3),
                    zoom_factor=1.08,
                    crop_x_offset=0.0,
                    reason="Hook sequence",
                ),
                VideoSegment(
                    start_sec=round(mid + 0.1, 3),
                    end_sec=round(duration, 3),
                    zoom_factor=1.16,
                    crop_x_offset=0.02,
                    reason="Payoff sequence",
                ),
            ]

        # Smooth conversational pacing (face_a default)
        end_trim = max(1.0, duration - 0.1) if duration > 2.0 else duration
        return [
            VideoSegment(
                start_sec=0.0,
                end_sec=round(end_trim, 3),
                zoom_factor=1.04,
                crop_x_offset=0.0,
                reason="Smooth full conversational take",
            )
        ]

    @staticmethod
    def _build_overlays(segments: list[VideoSegment], *, creative: bool = False) -> list[TextOverlayCue]:
        first = segments[0]
        hook_end = min(first.end_sec, first.start_sec + 4.0)
        cues = [
            TextOverlayCue(
                start_sec=first.start_sec,
                end_sec=round(hook_end, 3),
                text="WAIT FOR THE TWIST" if creative else "WAIT FOR THIS PART",
                position="top_hook",
            )
        ]
        if creative and len(segments) > 2:
            third = segments[2]
            cues.append(
                TextOverlayCue(
                    start_sec=third.start_sec,
                    end_sec=round(min(third.end_sec, third.start_sec + 2.5), 3),
                    text="WATCH THIS SHIFT",
                    position="center_impact",
                )
            )
        elif len(segments) > 1:
            second = segments[1]
            cues.append(
                TextOverlayCue(
                    start_sec=second.start_sec,
                    end_sec=round(min(second.end_sec, second.start_sec + 3.5), 3),
                    text="HERE IS THE KEY SHIFT",
                    position="top_hook",
                )
            )
        return cues

    @staticmethod
    def _build_subtitles(segments: list[VideoSegment]) -> list[SubtitleCue]:
        sample_lines = [
            "Here is what makes this actually work.",
            "Watch closely how the framing shifts here.",
            "Save this before your next edit.",
        ]
        cues: list[SubtitleCue] = []
        idx = 0
        for seg in segments:
            cursor = seg.start_sec
            while cursor + 1.0 <= seg.end_sec:
                next_t = min(seg.end_sec, cursor + 2.5)
                cues.append(
                    SubtitleCue(
                        start_sec=round(cursor, 3),
                        end_sec=round(next_t, 3),
                        text=sample_lines[idx % len(sample_lines)],
                    )
                )
                cursor = next_t
                idx += 1
        return cues


class GeminiVideoAIProvider:
    """Multimodal Gemini video director with two-pass Critic refinement and Playbook memory."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash",
        *,
        enable_critic: bool = True,
        critic_model: str = "gemini-3.5-flash-lite",
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when AI_PROVIDER=gemini")
        self.api_key = api_key
        self.model = model
        self.enable_critic = enable_critic
        self.critic_model = critic_model

    async def plan_edit(
        self,
        *,
        video_path: Path,
        video_duration_sec: float,
        account: AccountProfile,
        theme_override: str | None = None,
        constraints: DifferentiationConstraints | None = None,
        playbook_context: str = "",
        silence_ranges: list[tuple[float, float]] | None = None,
        beat_analysis: MusicBeatAnalysis | None = None,
    ) -> EditPlan:
        return await asyncio.to_thread(
            self._plan_edit_sync,
            video_path=video_path,
            video_duration_sec=video_duration_sec,
            account=account,
            theme_override=theme_override,
            constraints=constraints,
            playbook_context=playbook_context,
            silence_ranges=silence_ranges,
            beat_analysis=beat_analysis,
        )

    def _plan_edit_sync(
        self,
        *,
        video_path: Path,
        video_duration_sec: float,
        account: AccountProfile,
        theme_override: str | None = None,
        constraints: DifferentiationConstraints | None = None,
        playbook_context: str = "",
        silence_ranges: list[tuple[float, float]] | None = None,
        beat_analysis: MusicBeatAnalysis | None = None,
    ) -> EditPlan:
        import logging
        import time
        from google import genai
        from pydantic import BaseModel, Field

        logger = logging.getLogger(__name__)

        class _SegmentSchema(BaseModel):
            start_sec: float = Field(description="Start timestamp in seconds of source video.")
            end_sec: float = Field(description="End timestamp in seconds of source video.")
            zoom_factor: float = Field(description="Zoom multiplier between 1.0 and 1.65.")
            crop_x_offset: float = Field(description="Horizontal framing offset -0.25 to 0.25.")
            crop_y_offset: float = Field(default=0.0, description="Vertical framing offset -0.25 to 0.25.")
            speed: float = Field(default=1.0, description="Playback speed 0.75-1.5; 1.0 for normal.")
            effect: str = Field(
                default="none",
                description=(
                    "Visual FX: none, bw_noir, dreamy_glow, mirror, vibrant_pop, "
                    "vintage_film, warm_glow, or cinematic_teal."
                ),
            )
            reason: str = Field(description="Why this segment is kept.")

        class _OverlaySchema(BaseModel):
            start_sec: float
            end_sec: float
            text: str
            position: str = Field(
                default="top_hook",
                description="top_hook, center_impact, or lower_callout",
            )

        class _SubtitleSchema(BaseModel):
            start_sec: float
            end_sec: float
            text: str

        class _EditPlanSchema(BaseModel):
            theme_id: str
            segments: list[_SegmentSchema]
            overlays: list[_OverlaySchema]
            subtitles: list[_SubtitleSchema]
            caption: str
            hashtags: list[str]
            edit_notes: str

        client = genai.Client(api_key=self.api_key)
        uploaded = client.files.upload(file=str(video_path))
        try:
            deadline = time.monotonic() + 240.0
            while getattr(getattr(uploaded, "state", None), "name", None) == "PROCESSING":
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Timed out waiting for Gemini file processing: {uploaded.name}")
                time.sleep(2.0)
                uploaded = client.files.get(name=uploaded.name)

            state_name = getattr(getattr(uploaded, "state", None), "name", "ACTIVE")
            if state_name == "FAILED":
                raise RuntimeError(f"Gemini file processing failed for {video_path.name}")

            prompt = self._build_prompt(
                video_duration_sec=video_duration_sec,
                account=account,
                theme_override=theme_override,
                constraints=constraints,
                playbook_context=playbook_context,
                silence_ranges=silence_ranges,
                beat_analysis=beat_analysis,
            )

            model_name = account.ai_model or self.model
            response = client.models.generate_content(
                model=model_name,
                contents=[prompt, uploaded],
                config={
                    "response_mime_type": "application/json",
                    "response_schema": _EditPlanSchema,
                },
            )
            payload = (
                response.parsed.model_dump()
                if getattr(response, "parsed", None) is not None
                else json.loads(response.text)
            )

            if self.enable_critic:
                try:
                    critique_prompt = self._build_critic_prompt(
                        draft_plan_json=json.dumps(payload, indent=2),
                        video_duration_sec=video_duration_sec,
                        account=account,
                        theme_override=theme_override,
                        constraints=constraints,
                        playbook_context=playbook_context,
                        silence_ranges=silence_ranges,
                        beat_analysis=beat_analysis,
                    )
                    critic_resp = client.models.generate_content(
                        model=self.critic_model,
                        contents=critique_prompt,
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": _EditPlanSchema,
                        },
                    )
                    refined = (
                        critic_resp.parsed.model_dump()
                        if getattr(critic_resp, "parsed", None) is not None
                        else json.loads(critic_resp.text)
                    )
                    if isinstance(refined, dict) and refined.get("segments"):
                        payload = refined
                except Exception:
                    logger.warning("Critic refinement failed for %s; keeping draft plan", account.account_id, exc_info=True)

            payload["account_id"] = account.account_id
            return EditPlan.from_dict(payload)
        finally:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass

    @staticmethod
    def _build_critic_prompt(
        *,
        draft_plan_json: str,
        video_duration_sec: float,
        account: AccountProfile,
        theme_override: str | None,
        constraints: DifferentiationConstraints | None,
        playbook_context: str,
        silence_ranges: list[tuple[float, float]] | None,
        beat_analysis: MusicBeatAnalysis | None = None,
    ) -> str:
        silence_str = (
            ", ".join(f"{s:.2f}s-{e:.2f}s" for s, e in silence_ranges)
            if silence_ranges
            else "None detected"
        )
        beat_note = (
            f"Music beat drop at {beat_analysis.beat_drop_sec:.2f}s (~{beat_analysis.bpm:.0f} BPM); "
            "keep pre-drop smooth and align post-drop cuts to beats.\n"
            if beat_analysis is not None
            else ""
        )
        memory_block = playbook_context.strip() or "No prior learned playbook yet."
        return (
            f"You are the Senior TikTok Quality Critic reviewing a draft EditPlan for '{account.display_name}'.\n"
            f"Source duration: {video_duration_sec:.2f}s | text_mode: {account.text_mode.value} | "
            f"creative_mode: {account.creative_mode} | theme_override: {theme_override or 'auto'}\n"
            f"Detected audio silences to trim around: {silence_str}\n"
            f"{beat_note}"
            f"{memory_block}\n\n"
            "Inspect the draft JSON below and return a polished, strictly valid EditPlan JSON:\n"
            "1. Ensure the first 2 seconds hook immediately (trim any leading silence or dead air).\n"
            "2. SPOKEN-ONLY SUBTITLES: Only keep subtitles where a person is actively speaking. "
            "Remove ANY subtitle for music, lyrics, singing, humming, [music], ♪, or silent spans.\n"
            "3. Keep subtitle cues punchy (<= 7 words per cue) and matching spoken dialogue.\n"
            "4. Strictly honor learned creator preferences, avoid patterns, and differentiation constraints.\n"
            "5. Keep valid timestamps within [0, duration]; do not invent unseen speech.\n\n"
            f"Draft EditPlan JSON:\n{draft_plan_json}\n"
        )

    @staticmethod
    def _build_prompt(
        *,
        video_duration_sec: float,
        account: AccountProfile,
        theme_override: str | None,
        constraints: DifferentiationConstraints | None,
        playbook_context: str = "",
        silence_ranges: list[tuple[float, float]] | None = None,
        beat_analysis: MusicBeatAnalysis | None = None,
    ) -> str:
        theme_rule = (
            f"Use exact theme_id '{theme_override}'."
            if theme_override
            else f"Choose one theme_id from: {account.visual_theme_pool}."
        )
        diff_lines: list[str] = []
        if constraints:
            if constraints.avoid_theme_id:
                diff_lines.append(f"- Do NOT use theme_id '{constraints.avoid_theme_id}'.")
            if constraints.avoid_hashtags:
                diff_lines.append(f"- Do NOT use any of these hashtags: {constraints.avoid_hashtags}.")
            if constraints.avoid_caption:
                diff_lines.append(
                    f"- Write a substantially different hook/angle from: {constraints.avoid_caption!r}."
                )

        diff_block = "\n".join(diff_lines) if diff_lines else "- No external negative constraints."
        silence_block = ""
        if silence_ranges:
            formatted = ", ".join(f"{s:.2f}s-{e:.2f}s" for s, e in silence_ranges[:20])
            silence_block = (
                f"\n<DETECTED_SILENCES>\n"
                f"Detected silent pauses in audio (cut these out cleanly unless intentionally holding tension): {formatted}\n"
                f"</DETECTED_SILENCES>\n"
            )
        beat_block = ""
        if beat_analysis is not None:
            beats_preview = ", ".join(f"{b:.2f}s" for b in beat_analysis.post_drop_beats[:16])
            beat_block = (
                f"\n<MUSIC_BEAT_MAP>\n"
                f"Detected song beat drop / chorus entry at {beat_analysis.beat_drop_sec:.2f}s "
                f"(~{beat_analysis.bpm:.0f} BPM).\n"
                f"Post-drop beat cut timestamps (output timeline): {beats_preview}\n"
                "CRITICAL VIRAL EDIT PACING: Keep the opening smooth and engaging BEFORE the beat drop "
                f"({beat_analysis.beat_drop_sec:.2f}s), hit a decisive cut right ON the beat drop, "
                "and match subsequent cuts/zooms/FX to the post-drop beat timestamps.\n"
                "</MUSIC_BEAT_MAP>\n"
            )
        else:
            beat_block = (
                "\n<BEAT_DROP_CUT_GUIDANCE>\n"
                "If the source clip has background music with a hook/chorus/beat drop, keep cuts smooth "
                "before the drop and sync rapid rhythmic cuts to the beats only AFTER the beat drop.\n"
                "</BEAT_DROP_CUT_GUIDANCE>\n"
            )
        spoken_only_rule = (
            "CRITICAL SPOKEN-ONLY SUBTITLES: Only generate subtitles when someone is actively speaking. "
            "NEVER generate subtitles for background music, song lyrics, singing, humming, [music], ♪, "
            "or silent/instrumental moments. If no one speaks in the video, return subtitles: []."
        )
        memory_block = f"\n{playbook_context.strip()}\n" if playbook_context.strip() else ""

        if account.creative_mode:
            return (
                f"You are the UNRESTRICTED Creative Director for '{account.display_name}'.\n"
                f"Persona: {account.persona}\n"
                f"Tone: {account.tone}\n"
                f"Total source video duration: {video_duration_sec:.2f} seconds.\n"
                "You have COMPLETE, UNLIMITED CREATIVE FREEDOM to transform this raw clip into a scroll-stopping, "
                "high-retention TikTok edit that feels crafted by a top-1% human video editor.\n"
                f"{silence_block}{beat_block}{memory_block}\n"
                "Creative Toolkit & Rules:\n"
                f"- {theme_rule}\n"
                f"- Nonlinear Storytelling: You are encouraged to re-order segments within [0, {video_duration_sec:.2f}]! "
                "Start with a 1.5–3s cold-open climax/reaction hook from later in the clip if stronger, use rapid rhythm cuts "
                "(matched to the beat after the beat drop), pattern interrupts, or dramatic punchline replays (keep total segments <= 10).\n"
                "- Dynamic Framing & Camera Motion: Vary zoom_factor (1.0–1.65) and crop_x_offset / crop_y_offset (-0.25 to 0.25) "
                "between cuts for energy and visual rhythm.\n"
                "- Speed Ramps & Visual FX: Use speed (0.75 slow-mo emphasis up to 1.5 fast-forward montage, 1.0 normal) and "
                "per-segment effect ('none', 'bw_noir', 'dreamy_glow', 'mirror', 'vibrant_pop', 'vintage_film', 'warm_glow', 'cinematic_teal') "
                "tastefully on punchlines, transitions, or flashbacks to maximize retention without feeling random.\n"
                "- Kinetic Overlays & Subtitles: Craft bold, punchy overlays using 'top_hook', 'center_impact', or 'lower_callout' "
                "with source-video timestamps AND crisp bottom-screen spoken subtitles (3–6 words per cue).\n"
                f"- {spoken_only_rule}\n"
                "- Write an unforgettable, native TikTok caption and any relevant hashtags (no restrictions).\n"
                f"Differentiation constraints:\n{diff_block}\n"
            )

        if account.text_mode == TextMode.CAPTION_ONLY:
            text_rule = (
                "CRITICAL: text_mode is 'caption_only'. Return EMPTY lists for overlays ([]) and subtitles ([]). "
                "Do NOT generate any on-screen text or subtitles."
            )
        elif account.text_mode == TextMode.SUBTITLES_ONLY:
            text_rule = (
                "CRITICAL: text_mode is 'subtitles_only'. Return an EMPTY list for overlays ([]). "
                f"{spoken_only_rule} Generate accurate bottom-of-video spoken subtitles in short 3-6 word chunks "
                "using source-video timestamps."
            )
        else:
            text_rule = (
                "text_mode is 'overlays_and_subtitles'. Generate punchy top-screen hook overlays "
                f"AND {spoken_only_rule} using source-video timestamps."
            )

        return (
            f"You are the dedicated TikTok video editing director for '{account.display_name}'.\n"
            f"Persona: {account.persona}\n"
            f"Tone: {account.tone}\n"
            f"Cutting style: {account.cutting_style} | Framing bias: {account.framing_bias}\n"
            f"Total source video duration: {video_duration_sec:.2f} seconds.\n"
            f"{silence_block}{beat_block}{memory_block}\n"
            f"Rules:\n"
            f"- Trim dead air, stumbles, awkward pauses, and bad takes into clean ascending jump-cut segments within [0, {video_duration_sec:.2f}].\n"
            f"- Keep speed=1.0, crop_y_offset=0.0, and effect='none' on every segment.\n"
            f"- {theme_rule}\n"
            f"- {text_rule}\n"
            f"- Write a compelling TikTok post caption tailored to this account's persona and include 4-6 relevant hashtags inspired by {account.hashtag_pool}.\n"
            f"Differentiation constraints:\n{diff_block}\n"
        )


def build_ai_provider(
    provider_name: str,
    api_key: str = "",
    model: str = "gemini-3.5-flash",
    *,
    enable_critic: bool = True,
) -> AIProvider:
    """Instantiate the configured AIProvider backend."""
    normalized = provider_name.strip().lower()
    if normalized == "gemini" and api_key:
        return GeminiVideoAIProvider(
            api_key=api_key,
            model=model,
            enable_critic=enable_critic,
        )
    return RuleBasedAIProvider()
