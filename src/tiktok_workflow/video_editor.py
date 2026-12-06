"""FFmpeg command builder and renderer for AI-directed TikTok vertical edits."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
from pathlib import Path
from weakref import WeakKeyDictionary

from tiktok_workflow.models import AccountProfile, EditPlan, TextMode, VideoSegment
from tiktok_workflow.subtitles import generate_ass_subtitles, remap_cues_to_segments
from tiktok_workflow.themes import ThemePreset, get_theme

logger = logging.getLogger(__name__)

_RENDER_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()


def _get_render_lock() -> asyncio.Lock:
    """Return a per-event-loop lock so FFmpeg processes never run concurrently."""
    loop = asyncio.get_running_loop()
    lock = _RENDER_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _RENDER_LOCKS[loop] = lock
    return lock


def escape_ffmpeg_filter_path(path: str | Path) -> str:
    """Escape a local file path for use inside an FFmpeg filtergraph argument."""
    posix = Path(path).as_posix()
    return posix.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


EFFECT_FILTERS: dict[str, str] = {
    "bw_noir": "hue=s=0,eq=contrast=1.28:brightness=-0.02",
    "dreamy_glow": "eq=brightness=0.04:saturation=1.22:gamma=1.08",
    "mirror": "hflip",
    "vibrant_pop": "eq=contrast=1.20:saturation=1.42",
    "vintage_film": "colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131",
    "warm_glow": "eq=brightness=0.03:contrast=1.12:saturation=1.25,colorbalance=rs=0.05:rh=0.08:bh=-0.05",
    "cinematic_teal": "eq=contrast=1.16:saturation=1.08,colorbalance=rs=-0.04:bs=0.06:rh=0.05:bh=-0.02",
}


def _segment_video_filter(
    seg: VideoSegment,
    index: int,
    *,
    input_idx: int = 0,
    use_trim: bool = True,
) -> str:
    """Trim, apply dynamic crop/zoom, speed, creative FX, normalize to 1080x1920 30fps, and reset PTS."""
    zoom = max(1.0, min(1.65, float(seg.zoom_factor)))
    crop_x_offset = max(-0.25, min(0.25, float(seg.crop_x_offset)))
    crop_y_offset = max(-0.25, min(0.25, float(seg.crop_y_offset)))
    speed = max(0.75, min(1.5, float(seg.speed)))

    zoom_w = int(round(1080 * zoom))
    zoom_h = int(round(1920 * zoom))
    max_shift_x = max(0, (zoom_w - 1080) // 2)
    max_shift_y = max(0, (zoom_h - 1920) // 2)
    crop_x = int(round((zoom_w - 1080) / 2 + crop_x_offset * max_shift_x))
    crop_x = max(0, min(zoom_w - 1080, crop_x))
    crop_y = int(round((zoom_h - 1920) / 2 + crop_y_offset * max_shift_y))
    crop_y = max(0, min(zoom_h - 1920, crop_y))

    stages: list[str] = []
    if use_trim:
        stages.append(f"trim=start={seg.start_sec:.3f}:end={seg.end_sec:.3f}")
    if abs(speed - 1.0) > 0.01:
        stages.append(f"setpts=(PTS-STARTPTS)/{speed:.4f}")
    else:
        stages.append("setpts=PTS-STARTPTS")
    stages.extend(
        [
            "fps=30",
            f"scale={zoom_w}:{zoom_h}:force_original_aspect_ratio=increase",
            f"crop=1080:1920:{crop_x}:{crop_y}",
            "setsar=1",
        ]
    )
    if seg.effect in EFFECT_FILTERS:
        stages.append(EFFECT_FILTERS[seg.effect])
    return f"[{input_idx}:v]{','.join(stages)}[v{index}]"


def _segment_audio_filter(
    seg: VideoSegment,
    index: int,
    *,
    input_idx: int = 0,
    use_trim: bool = True,
) -> str:
    speed = max(0.75, min(1.5, float(seg.speed)))
    stages: list[str] = []
    if use_trim:
        stages.append(f"atrim=start={seg.start_sec:.3f}:end={seg.end_sec:.3f}")
    stages.append("asetpts=PTS-STARTPTS")
    if abs(speed - 1.0) > 0.01:
        stages.append(f"atempo={speed:.4f}")
    stages.append("aformat=sample_rates=44100:channel_layouts=stereo")
    return f"[{input_idx}:a]{','.join(stages)}[a{index}]"


def append_audio_mix_filters(
    filter_parts: list[str],
    *,
    has_audio: bool,
    music_path: str | Path | None,
    music_input_idx: int,
    total_out_sec: float,
    edit_style: str = "standard",
) -> None:
    """Append FFmpeg audio mixing filters with 44.1kHz resampling and balanced ducking."""
    fade_dur = min(1.0, total_out_sec * 0.2)
    fade_start = max(0.0, total_out_sec - fade_dur)
    music_trim_sec = total_out_sec + 0.5
    has_music = music_path is not None

    if has_music and has_audio and edit_style == "edit":
        # TikTok mixtape edit: music is the primary soundtrack, subtle source texture underneath.
        filter_parts.append(
            f"[{music_input_idx}:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,"
            f"asetpts=PTS-STARTPTS,atrim=duration={total_out_sec:.3f},asetpts=PTS-STARTPTS,"
            "loudnorm=I=-14:TP=-1.5:LRA=11,"
            "aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,"
            f"volume=0.92,afade=t=out:st={fade_start:.3f}:d={fade_dur:.3f}[music_main]"
        )
        filter_parts.append(
            "[a_cat]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,"
            "highpass=f=120,volume=0.18[orig_subtle]"
        )
        filter_parts.append(
            "[music_main][orig_subtle]amix=inputs=2:duration=first:"
            "dropout_transition=2:normalize=0,alimiter=limit=0.95[aout]"
        )
    elif has_music and has_audio:
        # Standard mode: highlight spoken vocals, normalize music, and gently duck underneath.
        filter_parts.append(
            "[a_cat]highpass=f=85,lowpass=f=12000,afftdn=nf=-22:tn=1,"
            "equalizer=f=300:t=q:w=1.0:g=-2,equalizer=f=3000:t=q:w=1.2:g=3.0,"
            "acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120:makeup=2,"
            "loudnorm=I=-14:TP=-1.5:LRA=11,"
            "aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,"
            "asplit=2[voice_mix][voice_sc]"
        )
        filter_parts.append(
            f"[{music_input_idx}:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,"
            f"asetpts=PTS-STARTPTS,atrim=duration={music_trim_sec:.3f},asetpts=PTS-STARTPTS,"
            "loudnorm=I=-16:TP=-2.0:LRA=11,"
            "aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,"
            "highpass=f=45,equalizer=f=2800:t=q:w=1.0:g=-2,volume=0.38,"
            f"afade=t=out:st={fade_start:.3f}:d={fade_dur:.3f}[music_bed]"
        )
        filter_parts.append(
            "[music_bed][voice_sc]sidechaincompress=threshold=0.10:ratio=2.2:"
            "attack=25:release=250:makeup=1[music_ducked]"
        )
        filter_parts.append(
            "[voice_mix][music_ducked]amix=inputs=2:duration=first:"
            "dropout_transition=2:normalize=0,alimiter=limit=0.95[aout]"
        )
    elif has_music and not has_audio:
        filter_parts.append(
            f"[{music_input_idx}:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,"
            f"asetpts=PTS-STARTPTS,atrim=duration={total_out_sec:.3f},asetpts=PTS-STARTPTS,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11,"
            "aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,"
            f"afade=t=out:st={fade_start:.3f}:d={fade_dur:.3f}[aout]"
        )
    elif has_audio:
        # Preserve original voice audio loudness-normalized to -14 LUFS at 44.1 kHz.
        filter_parts.append(
            "[a_cat]loudnorm=I=-14:TP=-1.5:LRA=11,"
            "aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo[aout]"
        )


def build_ffmpeg_command(
    source_path: str | Path,
    output_path: str | Path,
    edit_plan: EditPlan,
    theme: ThemePreset | None = None,
    *,
    ass_path: str | Path | None = None,
    account_profile: AccountProfile | None = None,
    has_audio: bool = True,
    music_path: str | Path | None = None,
) -> list[str]:
    """Compile an EditPlan + ThemePreset into a deterministic FFmpeg render command."""
    preset = theme or get_theme(edit_plan.theme_id)
    segments = edit_plan.segments or [VideoSegment(start_sec=0.0, end_sec=30.0)]
    is_monotonic = all(
        segments[i].start_sec >= segments[i - 1].end_sec for i in range(1, len(segments))
    )
    use_trim = is_monotonic

    total_out_sec = max(
        0.5,
        sum(
            max(0.05, seg.duration() / max(0.75, min(1.5, float(seg.speed))))
            for seg in segments
        ),
    )

    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    for idx, seg in enumerate(segments):
        in_idx = 0 if use_trim else idx
        filter_parts.append(_segment_video_filter(seg, idx, input_idx=in_idx, use_trim=use_trim))
        if has_audio:
            filter_parts.append(
                _segment_audio_filter(seg, idx, input_idx=in_idx, use_trim=use_trim)
            )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        else:
            concat_inputs.append(f"[v{idx}]")

    n_segs = len(segments)
    if has_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n_segs}:v=1:a=1[v_cat][a_cat]")
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n_segs}:v=1:a=0[v_cat]")

    # Apply theme look + optional burned-in ASS subtitles (skipped in mixtape edit mode).
    video_post = list(preset.to_ffmpeg_filters())
    allow_burned_text = (
        edit_plan.edit_style != "edit"
        and (
            account_profile is None
            or account_profile.text_mode
            in (TextMode.SUBTITLES_ONLY, TextMode.OVERLAYS_AND_SUBTITLES)
        )
    )
    if allow_burned_text and ass_path is not None:
        escaped_ass = escape_ffmpeg_filter_path(ass_path)
        video_post.append(f"ass='{escaped_ass}'")
    video_post.append("format=yuv420p")

    filter_parts.append(f"[v_cat]{','.join(video_post)}[vout]")

    next_input_idx = 1 if use_trim else n_segs
    has_music = music_path is not None
    music_input_idx = next_input_idx
    null_audio_input_idx = next_input_idx

    append_audio_mix_filters(
        filter_parts,
        has_audio=has_audio,
        music_path=music_path,
        music_input_idx=music_input_idx,
        total_out_sec=total_out_sec,
        edit_style=edit_plan.edit_style,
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
    if use_trim:
        cmd.extend(["-i", str(source_path)])
    else:
        # Per-segment fast seek keeps RAM flat for nonlinear cold-open or replay cuts.
        for seg in segments:
            cmd.extend(
                [
                    "-ss",
                    f"{seg.start_sec:.3f}",
                    "-t",
                    f"{max(0.2, seg.duration()):.3f}",
                    "-i",
                    str(source_path),
                ]
            )

    if has_music:
        cmd.extend(["-stream_loop", "-1", "-i", str(music_path)])
    elif not has_audio:
        cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"])

    audio_map = "[aout]" if (has_audio or has_music) else f"{null_audio_input_idx}:a"
    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            audio_map,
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
        ]
    )
    if not has_audio:
        cmd.append("-shortest")
    cmd.extend(["-movflags", "+faststart", str(output_path)])
    return cmd


def probe_has_audio(source_path: str | Path) -> bool:
    """Return True if the source video contains at least one audio stream (defaults True on probe error)."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "json",
        str(source_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
        payload = json.loads(proc.stdout)
        return bool(payload.get("streams"))
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return True


def parse_silencedetect_stderr(stderr_text: str) -> list[tuple[float, float]]:
    """Parse FFmpeg silencedetect log output into (start_sec, end_sec) tuples."""
    ranges: list[tuple[float, float]] = []
    pending_start: float | None = None
    for line in stderr_text.splitlines():
        start_m = re.search(r"silence_start:\s*([-+]?\d+(?:\.\d+)?)", line)
        if start_m:
            pending_start = max(0.0, float(start_m.group(1)))
            continue
        end_m = re.search(r"silence_end:\s*([-+]?\d+(?:\.\d+)?)", line)
        if end_m and pending_start is not None:
            end_val = float(end_m.group(1))
            if end_val > pending_start + 0.1:
                ranges.append((round(pending_start, 3), round(end_val, 3)))
            pending_start = None
    return ranges


def detect_silences(
    source_path: str | Path,
    *,
    noise_db: str = "-32dB",
    min_duration: float = 0.35,
) -> list[tuple[float, float]]:
    """Run FFmpeg silencedetect and return silent pause ranges, or [] if unavailable."""
    cmd = [
        "ffmpeg",
        "-threads",
        "2",
        "-i",
        str(source_path),
        "-af",
        f"silencedetect=noise={noise_db}:d={min_duration:.2f}",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return parse_silencedetect_stderr(proc.stderr or "")
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        return []


def probe_video_duration(source_path: str | Path, default_sec: float = 30.0) -> float:
    """Return video duration in seconds via ffprobe, or default_sec if unavailable."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        str(source_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
        payload = json.loads(proc.stdout)
        return float(payload["format"]["duration"])
    except (FileNotFoundError, subprocess.SubprocessError, KeyError, ValueError, json.JSONDecodeError):
        return default_sec


def prepare_ass_file(
    edit_plan: EditPlan,
    theme: ThemePreset,
    ass_path: str | Path,
    account_profile: AccountProfile,
    *,
    has_audio: bool = True,
) -> Path | None:
    """Write .ass bottom spoken subtitles with yellow word highlight for Standard mode."""
    if edit_plan.edit_style == "edit" or account_profile.text_mode == TextMode.CAPTION_ONLY:
        return None
    overlays: list = []
    subtitles = edit_plan.subtitles if has_audio else []
    if not subtitles:
        return None

    mapped_overlays, mapped_subtitles = remap_cues_to_segments(
        overlays,
        subtitles,
        edit_plan.segments,
    )
    if not mapped_subtitles:
        return None

    ass_text = generate_ass_subtitles(
        mapped_overlays,
        mapped_subtitles,
        theme=theme,
        highlight_words=True,
    )
    target = Path(ass_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ass_text, encoding="utf-8")
    return target


async def render_video(
    source_path: str | Path,
    output_path: str | Path,
    edit_plan: EditPlan,
    account_profile: AccountProfile,
) -> Path:
    """Render an EditPlan into a TikTok-ready MP4 file using FFmpeg."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    theme = get_theme(edit_plan.theme_id)
    ass_target = out.with_suffix(".ass")
    has_audio = probe_has_audio(source_path)
    prepared_ass = prepare_ass_file(
        edit_plan,
        theme,
        ass_target,
        account_profile,
        has_audio=has_audio,
    )

    music_file: Path | None = None
    if edit_plan.music_path:
        cand = Path(edit_plan.music_path)
        if cand.exists():
            music_file = cand
        else:
            logger.warning("Configured music file not found at %s; rendering without music", cand)

    logger.info(
        "Rendering video: account=%s edit_style=%s theme=%s segments=%d has_audio=%s music=%s",
        account_profile.account_id,
        edit_plan.edit_style,
        edit_plan.theme_id,
        len(edit_plan.segments),
        has_audio,
        str(music_file) if music_file else "none",
    )

    cmd = build_ffmpeg_command(
        source_path=source_path,
        output_path=out,
        edit_plan=edit_plan,
        theme=theme,
        ass_path=prepared_ass,
        account_profile=account_profile,
        has_audio=has_audio,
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
        raise RuntimeError(f"FFmpeg render failed (exit {proc.returncode}): {err_text}")
    return out
