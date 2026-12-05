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
        elif account.account_id == "face_b":
            caption = f"Hot take: stop overcomplicating {topic}. Use this 3-step breakdown instead."
        else:
            caption = f"Watch until the end for the {topic} breakdown."

        if caption.strip().lower() == avoid_caption:
            caption = f"[{account.short_label}] {caption}"

        overlays: list[TextOverlayCue] = []
        subtitles: list[SubtitleCue] = []
        if account.text_mode == TextMode.OVERLAYS_AND_SUBTITLES:
            overlays = self._build_overlays(segments)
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
    def _build_overlays(segments: list[VideoSegment]) -> list[TextOverlayCue]:
        first = segments[0]
        hook_end = min(first.end_sec, first.start_sec + 4.0)
        cues = [
            TextOverlayCue(
                start_sec=first.start_sec,
                end_sec=round(hook_end, 3),
                text="WAIT FOR THIS PART",
                position="top_hook",
            )
        ]
        if len(segments) > 1:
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
    """Multimodal Gemini video director using lazy-imported google-genai SDK."""

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when AI_PROVIDER=gemini")
        self.api_key = api_key
        self.model = model

    async def plan_edit(
        self,
        *,
        video_path: Path,
        video_duration_sec: float,
        account: AccountProfile,
        theme_override: str | None = None,
        constraints: DifferentiationConstraints | None = None,
    ) -> EditPlan:
        return await asyncio.to_thread(
            self._plan_edit_sync,
            video_path=video_path,
            video_duration_sec=video_duration_sec,
            account=account,
            theme_override=theme_override,
            constraints=constraints,
        )

    def _plan_edit_sync(
        self,
        *,
        video_path: Path,
        video_duration_sec: float,
        account: AccountProfile,
        theme_override: str | None = None,
        constraints: DifferentiationConstraints | None = None,
    ) -> EditPlan:
        import time
        from google import genai
        from pydantic import BaseModel, Field

        class _SegmentSchema(BaseModel):
            start_sec: float = Field(description="Start timestamp in seconds of source video.")
            end_sec: float = Field(description="End timestamp in seconds of source video.")
            zoom_factor: float = Field(description="Zoom multiplier between 1.0 and 1.35.")
            crop_x_offset: float = Field(description="Horizontal framing offset -0.25 to 0.25.")
            reason: str = Field(description="Why this segment is kept.")

        class _OverlaySchema(BaseModel):
            start_sec: float
            end_sec: float
            text: str
            position: str = "top_hook"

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
            )

            response = client.models.generate_content(
                model=self.model,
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
            payload["account_id"] = account.account_id
            return EditPlan.from_dict(payload)
        finally:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass

    @staticmethod
    def _build_prompt(
        *,
        video_duration_sec: float,
        account: AccountProfile,
        theme_override: str | None,
        constraints: DifferentiationConstraints | None,
    ) -> str:
        text_rule = (
            "CRITICAL: text_mode is 'caption_only'. Return EMPTY lists for overlays ([]) and subtitles ([]). "
            "Do NOT generate any on-screen text or subtitles."
            if account.text_mode == TextMode.CAPTION_ONLY
            else (
                "text_mode is 'overlays_and_subtitles'. Generate punchy top-screen hook overlays "
                "AND accurate word-grouped subtitles for spoken dialogue using source-video timestamps."
            )
        )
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

        return (
            f"You are the dedicated TikTok video editing director for '{account.display_name}'.\n"
            f"Persona: {account.persona}\n"
            f"Tone: {account.tone}\n"
            f"Cutting style: {account.cutting_style} | Framing bias: {account.framing_bias}\n"
            f"Total source video duration: {video_duration_sec:.2f} seconds.\n"
            f"Keep original voice audio intact (do NOT suggest adding background music; user picks trending sounds in TikTok Drafts).\n\n"
            f"Rules:\n"
            f"- Trim dead air, stumbles, awkward pauses, and bad takes into clean jump-cut segments within [0, {video_duration_sec:.2f}].\n"
            f"- {theme_rule}\n"
            f"- {text_rule}\n"
            f"- Write a compelling TikTok post caption tailored to this account's persona and include 4-6 relevant hashtags inspired by {account.hashtag_pool}.\n"
            f"Differentiation constraints:\n{diff_block}\n"
        )


def build_ai_provider(provider_name: str, api_key: str = "", model: str = "gemini-3.5-flash-lite") -> AIProvider:
    """Instantiate the configured AIProvider backend."""
    normalized = provider_name.strip().lower()
    if normalized == "gemini" and api_key:
        return GeminiVideoAIProvider(api_key=api_key, model=model)
    return RuleBasedAIProvider()
