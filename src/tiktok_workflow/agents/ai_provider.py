"""AI editing directors (Gemini multimodal video analysis + offline rule-based fallback)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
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
        edit_style: str = "standard",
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
        edit_style: str = "standard",
    ) -> EditPlan:
        duration = max(3.0, float(video_duration_sec))
        style = "edit" if edit_style == "edit" else "standard"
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

        # Build distinct cutting and framing cadence per account style and edit_style.
        segments = self._build_segments(duration, account, edit_style=style)

        # Pick non-overlapping hashtags from the account's dedicated pool.
        hashtags = [t for t in account.hashtag_pool if t.lower() not in avoid_tags][:5]
        if not hashtags:
            hashtags = list(account.hashtag_pool[:5])

        # Build account-specific caption.
        stem_hint = video_path.stem.replace("_", " ").replace("-", " ").strip()
        topic = stem_hint if stem_hint and not stem_hint.isdigit() else "this takeaway"
        if style == "edit":
            if account.account_id == "face_a":
                caption = f"Beat-synced mixtape cut on {topic} — watch every transition."
            elif account.account_id == "account_c":
                caption = f"Tight mixtape edit on {topic} — cuts locked to the beat."
            else:
                caption = f"Mixtape edit on {topic} — every cut hits on beat."
        elif account.account_id == "face_a":
            caption = f"Real talk on {topic} — here is what actually changed things for me."
        elif account.account_id == "account_c":
            caption = f"Hot take: stop overcomplicating {topic}. Use this 3-step breakdown instead."
        else:
            caption = f"Watch how {topic} plays out — here is the key moment."

        if caption.strip().lower() == avoid_caption:
            caption = f"[{account.short_label}] {caption}"

        overlays: list[TextOverlayCue] = []
        subtitles: list[SubtitleCue] = []
        if style == "standard" and account.text_mode != TextMode.CAPTION_ONLY:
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
                f"Style={style}, cutting={account.cutting_style}, "
                f"framing={account.framing_bias}, theme={theme_id}"
            ),
            edit_style=style,
        )

    @staticmethod
    def _build_segments(
        duration: float,
        account: AccountProfile,
        *,
        edit_style: str = "standard",
    ) -> list[VideoSegment]:
        if edit_style == "edit":
            # Monotonic mixtape highlight slices jumping across key visual sections.
            slice_specs = [
                (0.05, 0.20, 1.18, 0.04, -0.02, 1.0, "vibrant_pop", "Mixtape opener"),
                (0.24, 0.42, 1.10, -0.05, 0.02, 1.0, "none", "Beat highlight 2"),
                (0.47, 0.66, 1.28, 0.06, -0.03, 1.05, "cinematic_teal", "Beat highlight 3"),
                (0.70, 0.85, 1.14, -0.04, 0.02, 1.0, "warm_glow", "Beat highlight 4"),
                (0.88, 0.99, 1.24, 0.0, 0.0, 1.0, "dreamy_glow", "Mixtape finale"),
            ]
            segs: list[VideoSegment] = []
            for s_frac, e_frac, zoom, cx, cy, spd, fx, reason in slice_specs:
                s = round(duration * s_frac, 3)
                e = round(duration * e_frac, 3)
                if e - s >= 0.35:
                    segs.append(
                        VideoSegment(
                            start_sec=s,
                            end_sec=e,
                            zoom_factor=zoom,
                            crop_x_offset=cx,
                            crop_y_offset=cy,
                            speed=spd,
                            effect=fx,
                            reason=reason,
                        )
                    )
            if segs:
                return segs

        if account.cutting_style == "rapid_jumpcut" and duration >= 8.0:
            cut_points = [
                (0.2, duration * 0.34, 1.18, 0.06, "Punchy talking/showing cut"),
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

        if account.cutting_style == "dynamic_punch" and duration >= 6.0:
            mid = duration * 0.50
            return [
                VideoSegment(
                    start_sec=0.0,
                    end_sec=round(mid - 0.1, 3),
                    zoom_factor=1.08,
                    crop_x_offset=0.0,
                    reason="Hook talking/showing sequence",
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
                reason="Smooth talking/showing take",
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
        edit_style: str = "standard",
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
            edit_style=edit_style,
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
        edit_style: str = "standard",
    ) -> EditPlan:
        from google import genai
        from pydantic import BaseModel, Field

        logger = logging.getLogger(__name__)
        style = "edit" if edit_style == "edit" else "standard"

        class _SegmentSchema(BaseModel):
            start_sec: float = Field(description="Start timestamp in seconds of source video.")
            end_sec: float = Field(description="End timestamp in seconds of source video.")
            zoom_factor: float = Field(description="Zoom multiplier between 1.0 and 1.55.")
            crop_x_offset: float = Field(description="Horizontal framing offset -0.25 to 0.25.")
            crop_y_offset: float = Field(default=0.0, description="Vertical framing offset -0.25 to 0.25.")
            speed: float = Field(default=1.0, description="Playback speed 0.85-1.35; 1.0 for normal.")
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
                edit_style=style,
            )

            primary_model = account.ai_model or self.model
            response = None
            last_exc: Exception | None = None
            models_seq = [primary_model, primary_model, self.critic_model]
            for attempt, m_name in enumerate(models_seq):
                try:
                    response = client.models.generate_content(
                        model=m_name,
                        contents=[prompt, uploaded],
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": _EditPlanSchema,
                        },
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    msg_low = str(exc).lower()
                    is_transient = any(
                        tok in msg_low for tok in ("503", "429", "unavailable", "resource_exhausted", "overloaded")
                    )
                    if not is_transient or attempt == len(models_seq) - 1:
                        raise
                    delay = 2.0 * (attempt + 1)
                    logger.warning(
                        "Gemini transient error on %s (attempt %d/%d), retrying in %.1fs: %s",
                        m_name,
                        attempt + 1,
                        len(models_seq),
                        delay,
                        exc,
                    )
                    time.sleep(delay)
            if response is None and last_exc is not None:
                raise last_exc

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
                        edit_style=style,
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
            payload["edit_style"] = style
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
        edit_style: str = "standard",
    ) -> str:
        style = "edit" if edit_style == "edit" else "standard"
        silence_str = (
            ", ".join(f"{s:.2f}s-{e:.2f}s" for s, e in silence_ranges)
            if silence_ranges
            else "None detected"
        )
        memory_block = playbook_context.strip() or "No prior learned playbook yet."
        if style == "edit":
            beat_note = (
                f"Beat-synced mixtape edit (~{beat_analysis.bpm:.0f} BPM, drop {beat_analysis.beat_drop_sec:.2f}s). "
                "Ensure ascending highlight segments cut cleanly on audio beats with overlays=[] and subtitles=[].\n"
                if beat_analysis is not None
                else "Mixtape edit mode: keep ascending highlight segments with dynamic zooms/FX, overlays=[], subtitles=[].\n"
            )
            return (
                f"You are the Senior TikTok Quality Critic reviewing a MIXTAPE EDIT plan for '{account.display_name}'.\n"
                f"Source duration: {video_duration_sec:.2f}s | edit_style: edit | "
                f"visual_theme_pool: {account.visual_theme_pool}\n"
                f"{beat_note}"
                f"{memory_block}\n\n"
                "Inspect the draft JSON below and return a polished, strictly valid EditPlan JSON:\n"
                "1. Ensure theme_id is inside the account's visual_theme_pool and respects differentiation.\n"
                "2. Keep segments strictly ascending (monotonic), <= 12 segments, each >= 0.35s within [0, duration].\n"
                "3. Return overlays: [] and subtitles: [] (mixtape edit mode has no burned text).\n"
                "4. Strictly honor learned creator preferences and differentiation constraints.\n\n"
                f"Draft EditPlan JSON:\n{draft_plan_json}\n"
            )

        return (
            f"You are the Senior TikTok Quality Critic reviewing a STANDARD EditPlan for '{account.display_name}'.\n"
            f"Source duration: {video_duration_sec:.2f}s | edit_style: standard | "
            f"visual_theme_pool: {account.visual_theme_pool}\n"
            f"Detected audio silences to trim around (unless showing something visual): {silence_str}\n"
            f"{memory_block}\n\n"
            "Inspect the draft JSON below and return a polished, strictly valid EditPlan JSON:\n"
            "1. Keep only segments where someone is talking or visibly showing/demonstrating something.\n"
            "2. Keep speed=1.0, crop_y_offset=0.0, effect='none', and overlays=[] on every segment.\n"
            "3. SPOKEN-ONLY SUBTITLES: Only keep subtitles where a person is actively speaking. "
            "Remove ANY subtitle for music, lyrics, singing, humming, [music], ♪, or silent spans.\n"
            "4. Keep subtitle cues punchy (<= 7 words per cue) and matching spoken dialogue.\n"
            "5. Ensure theme_id is inside the account's visual_theme_pool and timestamps are within [0, duration].\n\n"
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
        edit_style: str = "standard",
    ) -> str:
        style = "edit" if edit_style == "edit" else "standard"
        theme_rule = (
            f"Use exact theme_id '{theme_override}'."
            if theme_override
            else f"Choose the best theme_id from: {account.visual_theme_pool}."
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
        memory_block = f"\n{playbook_context.strip()}\n" if playbook_context.strip() else ""

        if style == "edit":
            beat_block = ""
            if beat_analysis is not None:
                beats_src = beat_analysis.all_beats or beat_analysis.post_drop_beats
                beats_preview = ", ".join(f"{b:.2f}s" for b in beats_src[:20])
                beat_block = (
                    f"\n<MUSIC_BEAT_MAP>\n"
                    f"Detected audio tempo ~{beat_analysis.bpm:.0f} BPM, main beat drop at {beat_analysis.beat_drop_sec:.2f}s.\n"
                    f"Audio beat timestamps (output timeline): {beats_preview}\n"
                    "CRITICAL MIXTAPE RULE: Make every visual cut land directly ON these audio beats! "
                    "Jump forward chronologically across high-energy moments/actions in the source clip so each beat reveals a fresh shot.\n"
                    "</MUSIC_BEAT_MAP>\n"
                )
            else:
                beat_block = (
                    "\n<BEAT_SYNC_GUIDANCE>\n"
                    "Sync visual highlight cuts tightly to the rhythmic beats and energy peaks in the video's audio.\n"
                    "</BEAT_SYNC_GUIDANCE>\n"
                )
            return (
                f"You are the TikTok Mixtape Edit Director for '{account.display_name}'.\n"
                f"Persona: {account.persona}\n"
                f"Tone: {account.tone}\n"
                f"Total source video duration: {video_duration_sec:.2f} seconds.\n"
                "Create a scroll-stopping, TikTok-style MIXTAPE EDIT where every visual cut matches the audio beats.\n"
                f"{beat_block}{memory_block}\n"
                "Mixtape Edit Rules:\n"
                f"- {theme_rule}\n"
                f"- Select 4 to 12 ascending (chronological) highlight segments within [0, {video_duration_sec:.2f}] "
                "jumping cleanly across distinct visual actions/angles so every beat hits a crisp cut.\n"
                "- Vary zoom_factor (1.05–1.48), crop_x_offset/crop_y_offset (-0.20 to 0.20), and tasteful FX "
                "('none', 'vibrant_pop', 'cinematic_teal', 'dreamy_glow', 'warm_glow', 'bw_noir') on beat transitions.\n"
                "- Keep speed between 0.85 and 1.35 (1.0 when natural).\n"
                "- Return EMPTY lists for overlays ([]) and subtitles ([]).\n"
                f"- Write a punchy native TikTok caption tailored to this persona and include 4-6 relevant hashtags inspired by {account.hashtag_pool}.\n"
                f"Differentiation constraints:\n{diff_block}\n"
            )

        silence_block = ""
        if silence_ranges:
            formatted = ", ".join(f"{s:.2f}s-{e:.2f}s" for s, e in silence_ranges[:20])
            silence_block = (
                f"\n<DETECTED_SILENCES>\n"
                f"Detected silent/quiet pauses in audio (trim these out UNLESS the person is visibly showing or demonstrating something important on screen): {formatted}\n"
                f"</DETECTED_SILENCES>\n"
            )
        spoken_only_rule = (
            "CRITICAL SPOKEN-ONLY SUBTITLES: Only generate subtitles when someone is actively speaking vocally. "
            "NEVER generate subtitles for background music, song lyrics, singing, humming, [music], ♪, "
            "or silent/instrumental moments. If no one speaks vocally in the video, return subtitles: []."
        )
        return (
            f"You are the dedicated TikTok video editing director for '{account.display_name}'.\n"
            f"Persona: {account.persona}\n"
            f"Tone: {account.tone}\n"
            f"Cutting style: {account.cutting_style} | Framing bias: {account.framing_bias}\n"
            f"Total source video duration: {video_duration_sec:.2f} seconds.\n"
            f"{silence_block}{memory_block}\n"
            "Standard Edit Rules:\n"
            f"- Cut the clip strictly to moments where someone is actively talking OR visibly showing/demonstrating something on screen within [0, {video_duration_sec:.2f}]. "
            "Remove dead air, awkward pauses, and empty footage in ascending chronological segments.\n"
            "- Keep speed=1.0, crop_y_offset=0.0, and effect='none' on every segment.\n"
            f"- {theme_rule}\n"
            "- Return an EMPTY list for overlays ([]).\n"
            f"- {spoken_only_rule} Generate accurate bottom-of-video spoken subtitles in short 3-6 word chunks using source-video timestamps.\n"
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
