"""Faceless narrated TikTok clip generator (Gemini script, 9:16 visuals, TTS voice, FFmpeg)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import struct
import wave
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tiktok_workflow.models import AccountProfile, SubtitleCue, TextMode, TextOverlayCue
from tiktok_workflow.subtitles import generate_ass_subtitles
from tiktok_workflow.themes import ThemePreset, get_theme
from tiktok_workflow.video_editor import (
    EFFECT_FILTERS,
    _get_render_lock,
    append_audio_mix_filters,
    escape_ffmpeg_filter_path,
    probe_video_duration,
)

logger = logging.getLogger(__name__)

VALID_MOTIONS: frozenset[str] = frozenset(
    {"zoom_in", "zoom_out", "pan_left", "pan_right", "drift_up"}
)
VALID_OVERLAY_POSITIONS: frozenset[str] = frozenset(
    {"top_hook", "center_impact", "lower_callout"}
)


@dataclass(frozen=True, slots=True)
class HookFormat:
    """Trending TikTok faceless script archetype."""

    style_id: str
    label: str
    description: str
    example_hooks: tuple[str, ...]


TRENDING_HOOK_FORMATS: dict[str, HookFormat] = {
    "trending_auto": HookFormat(
        style_id="trending_auto",
        label="🔥 Trending TikTok Auto-Pick",
        description="Picks a timely, high-retention viral TikTok topic and opening hook automatically.",
        example_hooks=(
            "Most advice about this is completely backwards — do this instead.",
            "93% of people don't realize why this tiny detail changes everything.",
            "Right at this exact moment, almost everyone is falling for this trap.",
        ),
    ),
    "anti_guru": HookFormat(
        style_id="anti_guru",
        label="⚡ Contradiction / Anti-Guru",
        description="Challenges conventional wisdom in the first 2 seconds to spark immediate debate.",
        example_hooks=(
            "Most advice about productivity is completely backwards. Here is why.",
            "Stop trying to force focus like everyone else — it actually backfires.",
        ),
    ),
    "shock_stat": HookFormat(
        style_id="shock_stat",
        label="📊 Shock Stat / Hidden Truth",
        description="Opens with a surprising number or hidden contrast viewers feel compelled to save.",
        example_hooks=(
            "93% of people miss this hidden shift hiding in plain sight.",
            "This costs almost nothing to build, yet quietly drives massive results.",
        ),
    ),
    "pov_story": HookFormat(
        style_id="pov_story",
        label="🎬 POV / Micro-Drama Story",
        description="Drops the viewer mid-scene into an immersive narrative with zero preamble.",
        example_hooks=(
            "POV: You wake up one step behind a system nobody warned you about.",
            "I didn't think this experiment would work until the final ten seconds.",
        ),
    ),
    "secret_loophole": HookFormat(
        style_id="secret_loophole",
        label="🔓 Secret Loophole / Psychology",
        description="Shares an unexpected shortcut, psychological pattern, or unfair workflow edge.",
        example_hooks=(
            "This three-minute pattern feels almost unfair once you notice it.",
            "Nobody talks about what actually happens right after you hit your first milestone.",
        ),
    ),
}


@dataclass(slots=True)
class FacelessScene:
    """One narrated beat paired with a custom 9:16 visual prompt and animated camera motion."""

    narration: str
    visual_prompt: str
    motion: str = "zoom_in"
    overlay_text: str = ""
    overlay_position: str = "top_hook"
    effect: str = "none"
    image_path: str = ""
    audio_path: str = ""
    duration_sec: float = 3.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FacelessScene:
        motion = str(data.get("motion", "zoom_in"))
        if motion not in VALID_MOTIONS:
            motion = "zoom_in"
        pos = str(data.get("overlay_position", "top_hook"))
        if pos not in VALID_OVERLAY_POSITIONS:
            pos = "top_hook"
        effect = str(data.get("effect", "none"))
        if effect != "none" and effect not in EFFECT_FILTERS:
            effect = "none"
        return cls(
            narration=str(data.get("narration", "")),
            visual_prompt=str(data.get("visual_prompt", "")),
            motion=motion,
            overlay_text=str(data.get("overlay_text", "")),
            overlay_position=pos,
            effect=effect,
            image_path=str(data.get("image_path", "")),
            audio_path=str(data.get("audio_path", "")),
            duration_sec=max(1.2, float(data.get("duration_sec", 3.5))),
        )


@dataclass(slots=True)
class FacelessPlan:
    """Complete generated script, scene media paths, and post copy for a faceless clip."""

    account_id: str
    theme_id: str
    title: str
    hook_style: str
    voice_name: str
    scenes: list[FacelessScene]
    caption: str = ""
    hashtags: list[str] = field(default_factory=list)
    music_path: str | None = None
    assets_dir: str = ""
    edit_notes: str = ""
    mode: str = "faceless"

    def full_caption(self) -> str:
        tags = " ".join(self.hashtags).strip()
        if self.caption and tags:
            return f"{self.caption.strip()}\n\n{tags}"
        return self.caption.strip() or tags

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "faceless",
            "account_id": self.account_id,
            "theme_id": self.theme_id,
            "title": self.title,
            "hook_style": self.hook_style,
            "voice_name": self.voice_name,
            "scenes": [s.to_dict() for s in self.scenes],
            "caption": self.caption,
            "hashtags": list(self.hashtags),
            "music_path": self.music_path,
            "assets_dir": self.assets_dir,
            "edit_notes": self.edit_notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FacelessPlan:
        return cls(
            account_id=str(data["account_id"]),
            theme_id=str(data["theme_id"]),
            title=str(data.get("title", "Faceless Clip")),
            hook_style=str(data.get("hook_style", "trending_auto")),
            voice_name=str(data.get("voice_name", "Fenrir")),
            scenes=[FacelessScene.from_dict(s) for s in data.get("scenes", [])],
            caption=str(data.get("caption", "")),
            hashtags=[str(h) for h in data.get("hashtags", [])],
            music_path=data.get("music_path"),
            assets_dir=str(data.get("assets_dir", "")),
            edit_notes=str(data.get("edit_notes", "")),
            mode="faceless",
        )


def write_wav_bytes(
    audio_bytes: bytes,
    output_path: Path,
    *,
    sample_rate: int = 24000,
) -> Path:
    """Save Gemini TTS audio bytes as a valid WAV file (wraps raw 16-bit PCM if headerless)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if audio_bytes[:4] == b"RIFF":
        output_path.write_bytes(audio_bytes)
        return output_path

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_bytes)
    return output_path


def read_wav_duration(wav_path: Path, default_sec: float = 3.5) -> float:
    """Return WAV duration in seconds using stdlib wave (or ffprobe fallback)."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0 and frames > 0:
                return float(frames) / float(rate)
    except (wave.Error, OSError, EOFError):
        pass
    return probe_video_duration(wav_path, default_sec=default_sec)


def write_silent_wav(
    output_path: Path,
    *,
    duration_sec: float = 3.0,
    sample_rate: int = 24000,
) -> Path:
    """Write a valid silent mono PCM WAV file (for offline fallback and tests)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(duration_sec * sample_rate)))
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return output_path


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    chunk = tag + data
    return struct.pack(">I", len(data)) + chunk + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)


def write_solid_png(
    output_path: Path,
    *,
    width: int = 108,
    height: int = 192,
    rgb: tuple[int, int, int] = (24, 28, 44),
) -> Path:
    """Write a minimal valid RGB PNG file using stdlib zlib + struct (no Pillow required)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    compressed = zlib.compress(raw, level=6)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    output_path.write_bytes(png_bytes)
    return output_path


def build_scene_subtitles_and_overlays(
    scenes: list[FacelessScene],
) -> tuple[list[TextOverlayCue], list[SubtitleCue]]:
    """Build timeline-aligned kinetic overlays and 3-5 word subtitle cues across all scenes."""
    overlays: list[TextOverlayCue] = []
    subtitles: list[SubtitleCue] = []
    cursor = 0.0

    for scene in scenes:
        dur = max(1.2, float(scene.duration_sec))
        scene_end = round(cursor + dur, 3)

        if scene.overlay_text.strip():
            overlays.append(
                TextOverlayCue(
                    start_sec=round(cursor, 3),
                    end_sec=round(min(scene_end, cursor + min(dur, 2.8)), 3),
                    text=scene.overlay_text.strip(),
                    position=scene.overlay_position,
                )
            )

        words = scene.narration.strip().split()
        if words:
            chunk_size = 4
            chunks = [
                " ".join(words[i : i + chunk_size])
                for i in range(0, len(words), chunk_size)
            ]
            total_words = max(1, len(words))
            sub_cursor = cursor
            for idx, chunk in enumerate(chunks):
                chunk_words = len(chunk.split())
                if idx == len(chunks) - 1:
                    chunk_end = scene_end
                else:
                    span = dur * (chunk_words / total_words)
                    chunk_end = round(min(scene_end, sub_cursor + max(0.35, span)), 3)
                if chunk_end > sub_cursor + 0.05:
                    subtitles.append(
                        SubtitleCue(
                            start_sec=round(sub_cursor, 3),
                            end_sec=chunk_end,
                            text=chunk,
                        )
                    )
                sub_cursor = chunk_end

        cursor = scene_end

    return overlays, subtitles


class FacelessGenerator(Protocol):
    """Protocol implemented by faceless narrated clip generators."""

    async def generate_plan(
        self,
        *,
        account: AccountProfile,
        assets_dir: Path,
        hook_style: str = "trending_auto",
        topic: str | None = None,
        theme_override: str | None = None,
        playbook_context: str = "",
        synthesize_assets: bool = True,
    ) -> FacelessPlan: ...


def _pick_theme(account: AccountProfile, theme_override: str | None) -> str:
    if theme_override and (not account.visual_theme_pool or theme_override in account.visual_theme_pool):
        return theme_override
    return account.default_theme_id


class RuleBasedFacelessGenerator:
    """Deterministic offline faceless script + placeholder asset generator for tests/fallback."""

    def __init__(self, *, voice_name: str = "Fenrir") -> None:
        self.voice_name = voice_name

    async def generate_plan(
        self,
        *,
        account: AccountProfile,
        assets_dir: Path,
        hook_style: str = "trending_auto",
        topic: str | None = None,
        theme_override: str | None = None,
        playbook_context: str = "",
        synthesize_assets: bool = True,
    ) -> FacelessPlan:
        fmt = TRENDING_HOOK_FORMATS.get(hook_style, TRENDING_HOOK_FORMATS["trending_auto"])
        subject = (topic or "").strip() or "why silent leverage beats loud hustle"
        theme_id = _pick_theme(account, theme_override)

        if fmt.style_id == "anti_guru":
            hook_line = f"Most advice about {subject} is completely backwards."
            overlay_1 = "STOP DOING THIS"
        elif fmt.style_id == "shock_stat":
            hook_line = f"93% of people miss this hidden shift behind {subject}."
            overlay_1 = "93% MISS THIS"
        elif fmt.style_id == "pov_story":
            hook_line = f"POV: You finally notice the pattern behind {subject}."
            overlay_1 = "POV: THE SHIFT"
        elif fmt.style_id == "secret_loophole":
            hook_line = f"This rule about {subject} feels unfair once you see it."
            overlay_1 = "THE LOOPHOLE"
        else:
            hook_line = f"Nobody talks about the real driver behind {subject}."
            overlay_1 = "WAIT FOR THIS"

        raw_scenes = [
            FacelessScene(
                narration=hook_line,
                visual_prompt=(
                    f"Vertical 9:16 moody cinematic scene illustrating {subject}, "
                    "dramatic lighting, high contrast, no text"
                ),
                motion="zoom_in",
                overlay_text=overlay_1,
                overlay_position="top_hook",
                effect="vibrant_pop",
                duration_sec=3.2,
            ),
            FacelessScene(
                narration="Everyone optimizes the surface while ignoring the quiet bottleneck underneath.",
                visual_prompt=(
                    "Vertical 9:16 atmospheric macro detail of glowing gears and shadow depth, "
                    "shallow depth of field, no text"
                ),
                motion="pan_right",
                overlay_text="",
                effect="none",
                duration_sec=3.6,
            ),
            FacelessScene(
                narration="Flip that one input early and the entire outcome compounds automatically.",
                visual_prompt=(
                    "Vertical 9:16 dramatic golden hour transformation from dark workshop to crisp light, "
                    "cinematic composition, no text"
                ),
                motion="zoom_out",
                overlay_text="THE REAL SHIFT",
                overlay_position="center_impact",
                effect="cinematic_teal",
                duration_sec=3.6,
            ),
            FacelessScene(
                narration="Save this frame before your next move.",
                visual_prompt=(
                    "Vertical 9:16 clean minimal futuristic horizon at twilight, "
                    "crisp contrast, no text"
                ),
                motion="drift_up",
                overlay_text="SAVE THIS",
                overlay_position="lower_callout",
                effect="dreamy_glow",
                duration_sec=2.8,
            ),
        ]

        palette = [(28, 34, 58), (22, 46, 52), (48, 32, 44), (20, 24, 36)]
        if synthesize_assets:
            assets_dir.mkdir(parents=True, exist_ok=True)
            for idx, scene in enumerate(raw_scenes):
                img_path = assets_dir / f"scene_{idx}.png"
                wav_path = assets_dir / f"scene_{idx}.wav"
                write_solid_png(img_path, rgb=palette[idx % len(palette)])
                write_silent_wav(wav_path, duration_sec=scene.duration_sec)
                scene.image_path = str(img_path)
                scene.audio_path = str(wav_path)

        hashtags = list(account.hashtag_pool[:5]) or ["#fyp", "#viral", "#storytelling"]
        caption = f"{hook_line} Which part surprised you most?"
        return FacelessPlan(
            account_id=account.account_id,
            theme_id=theme_id,
            title=subject[:60],
            hook_style=fmt.style_id,
            voice_name=self.voice_name,
            scenes=raw_scenes,
            caption=caption,
            hashtags=hashtags,
            assets_dir=str(assets_dir),
            edit_notes=f"Faceless rule-based plan ({fmt.style_id}), voice={self.voice_name}",
        )


class GeminiFacelessGenerator:
    """Gemini-powered faceless scriptwriter, 9:16 image generator, and TTS narrator."""

    def __init__(
        self,
        api_key: str,
        *,
        text_model: str = "gemini-3.5-flash",
        image_model: str = "gemini-3.1-flash-lite-image",
        tts_model: str = "gemini-3.8-flash-tts",
        default_voice: str = "Fenrir",
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiFacelessGenerator")
        self.api_key = api_key
        self.text_model = text_model
        self.image_model = image_model
        self.tts_model = tts_model
        self.default_voice = default_voice

    async def generate_plan(
        self,
        *,
        account: AccountProfile,
        assets_dir: Path,
        hook_style: str = "trending_auto",
        topic: str | None = None,
        theme_override: str | None = None,
        playbook_context: str = "",
        synthesize_assets: bool = True,
    ) -> FacelessPlan:
        return await asyncio.to_thread(
            self._generate_plan_sync,
            account=account,
            assets_dir=assets_dir,
            hook_style=hook_style,
            topic=topic,
            theme_override=theme_override,
            playbook_context=playbook_context,
            synthesize_assets=synthesize_assets,
        )

    def _fetch_trending_context(self, client: Any, topic: str | None) -> str:
        """Best-effort live Google Search lookup for currently popular TikTok hooks & angles."""
        from google.genai import types

        query = (
            f"What are the top trending TikTok faceless video hooks, angles, and discussions right now "
            f"related to '{topic}'?"
            if topic
            else "What are the most viral faceless TikTok topics, hooks, and curiosity-gap story angles "
            "performing best right now in tech, psychology, productivity, or internet culture?"
        )
        try:
            resp = client.models.generate_content(
                model=self.text_model,
                contents=(
                    f"{query} Give 3 concise bullet points with concrete hook openings and themes "
                    "that stop scrolling in the first 2 seconds."
                ),
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())]
                ),
            )
            return (getattr(resp, "text", None) or "").strip()
        except Exception:
            logger.warning("Live Google Search trend lookup unavailable; using built-in viral hooks", exc_info=True)
            return ""

    @staticmethod
    def _extract_image_bytes(response: Any) -> bytes | None:
        parts = getattr(response, "parts", None)
        if not parts:
            candidates = getattr(response, "candidates", None) or []
            if candidates and getattr(candidates[0], "content", None):
                parts = candidates[0].content.parts
        for part in parts or []:
            inline = getattr(part, "inline_data", None)
            if inline is not None and getattr(inline, "data", None):
                data = inline.data
                if isinstance(data, str):
                    return base64.b64decode(data)
                return bytes(data)
        return None

    @staticmethod
    def _extract_audio_bytes(response: Any) -> bytes | None:
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                inline = getattr(part, "inline_data", None)
                if inline is not None and getattr(inline, "data", None):
                    data = inline.data
                    if isinstance(data, str):
                        return base64.b64decode(data)
                    return bytes(data)
        return None

    def _synthesize_scene_tts(self, client: Any, text: str, voice_name: str) -> bytes:
        from google.genai import types

        cfg = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                )
            ),
        )
        models_to_try = [self.tts_model]
        if self.tts_model != "gemini-2.5-flash-preview-tts":
            models_to_try.append("gemini-2.5-flash-preview-tts")

        last_exc: Exception | None = None
        for model_name in models_to_try:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=text,
                    config=cfg,
                )
                audio_bytes = self._extract_audio_bytes(resp)
                if audio_bytes:
                    return audio_bytes
            except Exception as exc:
                last_exc = exc
                logger.warning("Gemini TTS call failed on %s: %s", model_name, exc)
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Gemini TTS returned empty audio payload")

    def _generate_plan_sync(
        self,
        *,
        account: AccountProfile,
        assets_dir: Path,
        hook_style: str = "trending_auto",
        topic: str | None = None,
        theme_override: str | None = None,
        playbook_context: str = "",
        synthesize_assets: bool = True,
    ) -> FacelessPlan:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel, Field

        class _SceneSchema(BaseModel):
            narration: str = Field(
                description="Spoken voiceover line for this scene (8-22 words, conversational, zero fluff)."
            )
            visual_prompt: str = Field(
                description=(
                    "Detailed vertical 9:16 scene image prompt matching the narration. "
                    "MUST explicitly specify no text, no letters, no watermarks."
                )
            )
            motion: str = Field(
                default="zoom_in",
                description="Camera motion: zoom_in, zoom_out, pan_left, pan_right, or drift_up.",
            )
            overlay_text: str = Field(
                default="",
                description="Short punchy 2-5 word on-screen hook callout (leave empty on calm beats).",
            )
            overlay_position: str = Field(
                default="top_hook",
                description="top_hook, center_impact, or lower_callout.",
            )
            effect: str = Field(
                default="none",
                description=(
                    "Optional visual FX: none, bw_noir, dreamy_glow, mirror, vibrant_pop, "
                    "vintage_film, warm_glow, or cinematic_teal."
                ),
            )

        class _FacelessScriptSchema(BaseModel):
            title: str
            theme_id: str
            voice_name: str = Field(
                default="Fenrir",
                description="Gemini TTS prebuilt voice: Fenrir, Charon, Puck, Kore, or Aoede.",
            )
            scenes: list[_SceneSchema]
            caption: str
            hashtags: list[str]
            edit_notes: str

        fmt = TRENDING_HOOK_FORMATS.get(hook_style, TRENDING_HOOK_FORMATS["trending_auto"])
        client = genai.Client(api_key=self.api_key)

        trend_notes = ""
        if fmt.style_id == "trending_auto" or not topic:
            trend_notes = self._fetch_trending_context(client, topic)

        theme_rule = (
            f"Use exact theme_id '{theme_override}'."
            if theme_override
            else f"Choose one theme_id from: {account.visual_theme_pool}."
        )
        topic_line = (
            f"User requested topic/idea: {topic.strip()}"
            if topic and topic.strip()
            else "No custom topic supplied — choose a highly engaging, timely viral TikTok topic right now."
        )
        trend_block = (
            f"\n<LIVE_TRENDING_TIKTOK_CONTEXT>\n{trend_notes}\n</LIVE_TRENDING_TIKTOK_CONTEXT>\n"
            if trend_notes
            else ""
        )
        memory_block = f"\n{playbook_context.strip()}\n" if playbook_context.strip() else ""

        prompt = (
            f"You are the UNRESTRICTED Faceless Creative Director for '{account.display_name}'.\n"
            f"Persona: {account.persona}\n"
            f"Tone: {account.tone}\n"
            f"Selected viral hook style: {fmt.label} — {fmt.description}\n"
            f"Example viral openings: {list(fmt.example_hooks)}\n"
            f"{topic_line}\n"
            f"{trend_block}{memory_block}\n"
            "Requirements:\n"
            "- Write 4 to 6 tight, high-retention scenes (total runtime ~18 to 30 seconds).\n"
            "- Scene 1 MUST start mid-thought on word 1 with an irresistible scroll-stopping hook "
            "(no 'hey guys' or slow intros).\n"
            "- Sound natural and spoken, like a sharp creator telling a story fast.\n"
            "- Every scene's visual_prompt must describe vivid vertical 9:16 imagery tailored directly "
            "to that line and MUST avoid generating text/letters inside the artwork.\n"
            f"- {theme_rule}\n"
            f"- Default voice_name to '{self.default_voice}' unless another Gemini voice (Fenrir, Charon, Puck, Kore, Aoede) fits clearly better.\n"
            "- Write an engaging native TikTok caption and 5 relevant hashtags.\n"
        )

        script_resp = client.models.generate_content(
            model=account.ai_model or self.text_model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": _FacelessScriptSchema,
            },
        )
        payload = (
            script_resp.parsed.model_dump()
            if getattr(script_resp, "parsed", None) is not None
            else json.loads(script_resp.text)
        )

        theme_id = _pick_theme(account, theme_override or payload.get("theme_id"))
        voice_name = str(payload.get("voice_name") or self.default_voice)
        scenes = [FacelessScene.from_dict(s) for s in payload.get("scenes", [])][:6]
        if not scenes:
            raise RuntimeError("Gemini returned no scenes for faceless script.")

        if synthesize_assets:
            assets_dir.mkdir(parents=True, exist_ok=True)
            for idx, scene in enumerate(scenes):
                img_path = assets_dir / f"scene_{idx}.png"
                try:
                    img_resp = client.models.generate_content(
                        model=self.image_model,
                        contents=f"{scene.visual_prompt}. Vertical 9:16 aspect ratio, no text or watermarks.",
                        config=types.GenerateContentConfig(
                            response_modalities=["IMAGE"],
                            image_config=types.ImageConfig(aspect_ratio="9:16"),
                        ),
                    )
                    img_bytes = self._extract_image_bytes(img_resp)
                    if img_bytes:
                        img_path.write_bytes(img_bytes)
                    else:
                        logger.warning("Gemini image response had no inline bytes for scene %d; using solid fallback", idx)
                        write_solid_png(img_path)
                except Exception:
                    logger.warning("Scene %d image generation failed; using solid fallback", idx, exc_info=True)
                    write_solid_png(img_path)
                scene.image_path = str(img_path)

                wav_path = assets_dir / f"scene_{idx}.wav"
                tts_bytes = self._synthesize_scene_tts(client, scene.narration, voice_name)
                write_wav_bytes(tts_bytes, wav_path)
                scene.audio_path = str(wav_path)
                scene.duration_sec = max(1.5, round(read_wav_duration(wav_path, default_sec=3.5) + 0.15, 3))

        return FacelessPlan(
            account_id=account.account_id,
            theme_id=theme_id,
            title=str(payload.get("title") or topic or fmt.label)[:80],
            hook_style=fmt.style_id,
            voice_name=voice_name,
            scenes=scenes,
            caption=str(payload.get("caption") or ""),
            hashtags=[str(h) for h in payload.get("hashtags", [])],
            assets_dir=str(assets_dir),
            edit_notes=str(payload.get("edit_notes") or f"Gemini faceless ({fmt.style_id})"),
        )


def build_faceless_generator(
    provider_name: str,
    *,
    api_key: str = "",
    text_model: str = "gemini-3.5-flash",
    image_model: str = "gemini-3.1-flash-lite-image",
    tts_model: str = "gemini-3.8-flash-tts",
    default_voice: str = "Fenrir",
) -> FacelessGenerator:
    """Instantiate the configured FacelessGenerator backend."""
    if provider_name.strip().lower() == "gemini" and api_key:
        return GeminiFacelessGenerator(
            api_key=api_key,
            text_model=text_model,
            image_model=image_model,
            tts_model=tts_model,
            default_voice=default_voice,
        )
    return RuleBasedFacelessGenerator(voice_name=default_voice)


def _scene_motion_filter(scene: FacelessScene, index: int, *, input_idx: int) -> str:
    dur = max(1.2, float(scene.duration_sec))
    frames = max(15, int(round(dur * 30)))
    motion = scene.motion if scene.motion in VALID_MOTIONS else "zoom_in"

    stages = ["scale=1296:2304:force_original_aspect_ratio=increase", "crop=1296:2304"]
    if motion == "zoom_in":
        stages.append(
            f"zoompan=z='min(1.0+0.0012*on,1.18)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            f":d={frames}:s=1080x1920:fps=30"
        )
        stages.append("setpts=PTS-STARTPTS")
    elif motion == "zoom_out":
        stages.append(
            f"zoompan=z='max(1.18-0.0012*on,1.0)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            f":d={frames}:s=1080x1920:fps=30"
        )
        stages.append("setpts=PTS-STARTPTS")
    elif motion == "pan_left":
        stages.extend(
            [
                "fps=30",
                f"crop=1080:1920:x='max(0,min(216,216*(1-t/{dur:.3f})))':y=192",
                f"trim=duration={dur:.3f}",
                "setpts=PTS-STARTPTS",
            ]
        )
    elif motion == "pan_right":
        stages.extend(
            [
                "fps=30",
                f"crop=1080:1920:x='max(0,min(216,216*(t/{dur:.3f})))':y=192",
                f"trim=duration={dur:.3f}",
                "setpts=PTS-STARTPTS",
            ]
        )
    else:  # drift_up
        stages.extend(
            [
                "fps=30",
                f"crop=1080:1920:x=108:y='max(0,min(384,384*(1-t/{dur:.3f})))'",
                f"trim=duration={dur:.3f}",
                "setpts=PTS-STARTPTS",
            ]
        )

    stages.append("setsar=1")
    if scene.effect in EFFECT_FILTERS:
        stages.append(EFFECT_FILTERS[scene.effect])
    return f"[{input_idx}:v]{','.join(stages)}[v{index}]"


def build_faceless_ffmpeg_command(
    plan: FacelessPlan,
    output_path: str | Path,
    theme: ThemePreset | None = None,
    *,
    ass_path: str | Path | None = None,
    music_path: str | Path | None = None,
) -> list[str]:
    """Compile a FacelessPlan (scene PNGs + TTS WAVs + optional music) into an FFmpeg command."""
    if not plan.scenes:
        raise ValueError("FacelessPlan must contain at least one scene.")

    preset = theme or get_theme(plan.theme_id)
    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    total_out_sec = 0.0

    for idx, scene in enumerate(plan.scenes):
        dur = max(1.2, float(scene.duration_sec))
        total_out_sec += dur
        img_in = 2 * idx
        aud_in = 2 * idx + 1
        filter_parts.append(_scene_motion_filter(scene, idx, input_idx=img_in))
        filter_parts.append(
            f"[{aud_in}:a]apad,atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates=44100:channel_layouts=stereo[a{idx}]"
        )
        concat_inputs.append(f"[v{idx}][a{idx}]")

    n_scenes = len(plan.scenes)
    filter_parts.append(f"{''.join(concat_inputs)}concat=n={n_scenes}:v=1:a=1[v_cat][a_cat]")

    video_post = list(preset.to_ffmpeg_filters())
    if ass_path is not None:
        escaped_ass = escape_ffmpeg_filter_path(ass_path)
        video_post.append(f"ass='{escaped_ass}'")
    video_post.append("format=yuv420p")
    filter_parts.append(f"[v_cat]{','.join(video_post)}[vout]")

    music_input_idx = 2 * n_scenes
    append_audio_mix_filters(
        filter_parts,
        has_audio=True,
        music_path=music_path,
        music_input_idx=music_input_idx,
        total_out_sec=max(0.5, total_out_sec),
    )
    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg",
        "-y",
        "-threads",
        "2",
        "-filter_threads",
        "2",
        "-filter_complex_threads",
        "2",
    ]
    for scene in plan.scenes:
        dur = max(1.2, float(scene.duration_sec))
        cmd.extend(["-loop", "1", "-t", f"{dur:.3f}", "-i", scene.image_path])
        cmd.extend(["-i", scene.audio_path])

    if music_path is not None:
        cmd.extend(["-stream_loop", "-1", "-i", str(music_path)])

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-x264-params",
            "threads=2:lookahead_threads=1:rc-lookahead=15",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return cmd


async def render_faceless_video(
    plan: FacelessPlan,
    output_path: str | Path,
    account_profile: AccountProfile,
) -> Path:
    """Render a FacelessPlan into a TikTok-ready vertical MP4 using FFmpeg."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    theme = get_theme(plan.theme_id)

    ass_target: Path | None = None
    if account_profile.text_mode != TextMode.CAPTION_ONLY:
        overlays, subtitles = build_scene_subtitles_and_overlays(plan.scenes)
        if account_profile.text_mode == TextMode.SUBTITLES_ONLY:
            overlays = []
        if overlays or subtitles:
            ass_text = generate_ass_subtitles(
                overlays,
                subtitles,
                theme=theme,
                highlight_words=True,
            )
            ass_target = out.with_suffix(".ass")
            ass_target.write_text(ass_text, encoding="utf-8")

    music_file: Path | None = None
    if plan.music_path:
        cand = Path(plan.music_path)
        if cand.exists():
            music_file = cand
        else:
            logger.warning("Configured faceless music file not found at %s; rendering without music", cand)

    cmd = build_faceless_ffmpeg_command(
        plan,
        out,
        theme=theme,
        ass_path=ass_target,
        music_path=music_file,
    )
    async with _get_render_lock():
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
    if proc.returncode != 0:
        err_text = stderr.decode("utf-8", errors="replace")[-1200:]
        raise RuntimeError(f"FFmpeg faceless render failed (exit {proc.returncode}): {err_text}")
    return out
