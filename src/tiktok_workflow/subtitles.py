"""ASS subtitle & on-screen overlay generator inside TikTok's 1080x1920 safe zone."""

from __future__ import annotations

from tiktok_workflow.models import SubtitleCue, TextOverlayCue, VideoSegment
from tiktok_workflow.themes import ThemePreset, get_theme


def format_ass_timestamp(seconds: float) -> str:
    """Format non-negative seconds as H:MM:SS.cc for ASS dialogue lines."""
    clamped = max(0.0, float(seconds))
    total_centis = int(round(clamped * 100))
    hours, rem = divmod(total_centis, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, centis = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def escape_ass_text(text: str) -> str:
    """Escape ASS override characters and convert newlines to ASS line breaks."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = cleaned.replace("\\", "\\\\")
    cleaned = cleaned.replace("{", r"\{").replace("}", r"\}")
    return cleaned.replace("\n", r"\N")


def remap_time_to_edited(source_sec: float, segments: list[VideoSegment]) -> float | None:
    """Map a timestamp from the raw video into the concatenated output timeline."""
    if not segments:
        return source_sec
    offset = 0.0
    for seg in segments:
        if seg.start_sec <= source_sec <= seg.end_sec:
            return offset + (source_sec - seg.start_sec)
        offset += seg.duration()
    return None


def remap_cues_to_segments(
    overlays: list[TextOverlayCue],
    subtitles: list[SubtitleCue],
    segments: list[VideoSegment],
) -> tuple[list[TextOverlayCue], list[SubtitleCue]]:
    """Project source-video overlay and subtitle intervals onto edited jump-cut segments."""
    if not segments:
        return list(overlays), list(subtitles)

    mapped_overlays: list[TextOverlayCue] = []
    mapped_subtitles: list[SubtitleCue] = []

    def _project_span(start_sec: float, end_sec: float) -> list[tuple[float, float]]:
        spans: list[tuple[float, float]] = []
        offset = 0.0
        for seg in segments:
            speed = max(0.5, min(2.0, float(seg.speed)))
            overlap_start = max(start_sec, seg.start_sec)
            overlap_end = min(end_sec, seg.end_sec)
            if overlap_end > overlap_start + 0.05:
                spans.append(
                    (
                        offset + (overlap_start - seg.start_sec) / speed,
                        offset + (overlap_end - seg.start_sec) / speed,
                    )
                )
            offset += seg.duration() / speed
        return spans

    for ov in overlays:
        for out_start, out_end in _project_span(ov.start_sec, ov.end_sec):
            mapped_overlays.append(
                TextOverlayCue(
                    start_sec=round(out_start, 3),
                    end_sec=round(out_end, 3),
                    text=ov.text,
                    position=ov.position,
                )
            )

    for sub in subtitles:
        for out_start, out_end in _project_span(sub.start_sec, sub.end_sec):
            mapped_subtitles.append(
                SubtitleCue(
                    start_sec=round(out_start, 3),
                    end_sec=round(out_end, 3),
                    text=sub.text,
                )
            )

    return mapped_overlays, mapped_subtitles


def format_karaoke_ass_text(text: str, duration_sec: float) -> str:
    """Build word-by-word ASS karaoke fill tags ({\\kf}) across duration_sec."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    words = cleaned.split()
    if not words:
        return escape_ass_text(text)

    total_cs = max(len(words) * 8, int(round(max(0.2, float(duration_sec)) * 100)))
    base_cs, rem = divmod(total_cs, len(words))
    parts: list[str] = []
    for idx, word in enumerate(words):
        cs = base_cs + (1 if idx < rem else 0)
        parts.append(rf"{{\kf{cs}}}{escape_ass_text(word)}")
    return " ".join(parts)


def generate_ass_subtitles(
    overlays: list[TextOverlayCue],
    subtitles: list[SubtitleCue],
    theme: ThemePreset | None = None,
    *,
    highlight_words: bool = False,
) -> str:
    """Build a complete ASS script sized for 1080x1920 TikTok vertical video."""
    preset = theme or get_theme("bold_pop")

    # Safe margins keep text clear of TikTok top nav, right-side action buttons,
    # and bottom caption/sound bar.
    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            "PlayResX: 1080",
            "PlayResY: 1920",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            (
                f"Style: HookOverlay,{preset.font_name},62,{preset.overlay_primary_ass},"
                f"&H000000FF,&H00000000,{preset.overlay_back_ass},-1,0,0,0,"
                "100,100,0,0,3,14,0,8,90,160,240,1"
            ),
            (
                f"Style: CenterImpact,{preset.font_name},74,{preset.overlay_primary_ass},"
                f"&H000000FF,&H00000000,&HB0000000,-1,0,0,0,"
                "100,100,1,0,1,6,3,5,90,160,0,1"
            ),
            (
                f"Style: LowerCallout,{preset.font_name},58,{preset.overlay_primary_ass},"
                f"&H000000FF,&H00000000,{preset.overlay_back_ass},-1,0,0,0,"
                "100,100,0,0,3,12,0,2,90,160,560,1"
            ),
            (
                f"Style: BottomSubtitle,{preset.font_name},56,{preset.subtitle_primary_ass},"
                f"&H000000FF,{preset.subtitle_outline_ass},&H80000000,-1,0,0,0,"
                "100,100,0,0,1,4,2,2,90,160,420,1"
            ),
            (
                f"Style: KaraokeSubtitle,{preset.font_name},60,&H0000E5FF,"
                f"&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,"
                "100,100,0,0,1,5,2,2,90,160,420,1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    events: list[str] = []
    for ov in overlays:
        if ov.end_sec <= ov.start_sec or not ov.text.strip():
            continue
        start = format_ass_timestamp(ov.start_sec)
        end = format_ass_timestamp(ov.end_sec)
        escaped = escape_ass_text(ov.text)
        if ov.position == "center_impact":
            style = "CenterImpact"
            text_payload = r"{\fad(120,120)}" + escaped
        elif ov.position == "lower_callout":
            style = "LowerCallout"
            text_payload = r"{\fad(120,120)}" + escaped
        else:
            style = "HookOverlay"
            text_payload = escaped
        events.append(
            f"Dialogue: 1,{start},{end},{style},,0,0,0,,{text_payload}"
        )

    for sub in subtitles:
        if sub.end_sec <= sub.start_sec or not sub.text.strip():
            continue
        start = format_ass_timestamp(sub.start_sec)
        end = format_ass_timestamp(sub.end_sec)
        if highlight_words:
            sub_style = "KaraokeSubtitle"
            sub_text = format_karaoke_ass_text(sub.text, sub.end_sec - sub.start_sec)
        else:
            sub_style = "BottomSubtitle"
            sub_text = escape_ass_text(sub.text)
        events.append(
            f"Dialogue: 0,{start},{end},{sub_style},,0,0,0,,{sub_text}"
        )

    return header + "\n" + "\n".join(events) + ("\n" if events else "")
