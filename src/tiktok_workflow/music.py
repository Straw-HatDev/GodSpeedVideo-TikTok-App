"""Saved background music library management and track display helpers."""

from __future__ import annotations

import array
import hashlib
import math
import re
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".m4a", ".wav", ".aac", ".ogg", ".flac", ".opus"}
)

MIME_TO_EXTENSION: dict[str, str] = {
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/opus": ".opus",
}


def _track_id_for_filename(filename: str) -> str:
    return hashlib.sha1(filename.encode("utf-8")).hexdigest()[:10]


def format_track_label(music_path: str | Path | None) -> str:
    """Return a clean human-readable label for a music file path or None."""
    if music_path is None:
        return "None (Original Audio / TikTok Drafts)"
    raw = str(music_path).strip()
    if not raw:
        return "None (Original Audio / TikTok Drafts)"
    path = Path(raw)
    cleaned = re.sub(r"\s+", " ", path.stem.replace("_", " ").replace("-", " ")).strip()
    return cleaned or path.name


@dataclass(frozen=True, slots=True)
class MusicTrack:
    """Metadata for a reusable background audio track stored in the music library."""

    track_id: str
    name: str
    filename: str
    path: Path


class MusicLibrary:
    """Manages persistent background music files under data/music/."""

    def __init__(self, music_dir: str | Path) -> None:
        self.music_dir = Path(music_dir)

    def ensure_dir(self) -> Path:
        self.music_dir.mkdir(parents=True, exist_ok=True)
        return self.music_dir

    def track_from_path(self, path: str | Path) -> MusicTrack:
        p = Path(path)
        return MusicTrack(
            track_id=_track_id_for_filename(p.name),
            name=format_track_label(p),
            filename=p.name,
            path=p,
        )

    def list_tracks(self) -> list[MusicTrack]:
        if not self.music_dir.exists():
            return []
        entries: list[tuple[float, str, MusicTrack]] = []
        for entry in self.music_dir.iterdir():
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                continue
            track = self.track_from_path(entry)
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                mtime = 0.0
            entries.append((mtime, track.name.lower(), track))
        entries.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in entries]

    def get_track(self, track_id: str) -> MusicTrack | None:
        for track in self.list_tracks():
            if track.track_id == track_id:
                return track
        return None

    def allocate_upload_path(
        self,
        *,
        original_filename: str | None = None,
        title: str | None = None,
        mime_type: str | None = None,
    ) -> Path:
        """Choose a collision-free file path inside music_dir for a newly uploaded audio file."""
        self.ensure_dir()

        ext = ""
        if original_filename:
            cand_ext = Path(original_filename).suffix.lower()
            if cand_ext in SUPPORTED_AUDIO_EXTENSIONS:
                ext = cand_ext
        if not ext and mime_type:
            ext = MIME_TO_EXTENSION.get(mime_type.strip().lower(), "")
        if not ext:
            ext = ".mp3"

        raw_stem = (title or "").strip()
        if not raw_stem and original_filename:
            raw_stem = Path(original_filename).stem
        sanitized = re.sub(r"[^\w\s-]", "", raw_stem, flags=re.UNICODE)
        sanitized = re.sub(r"\s+", "_", sanitized).strip("._-")
        if len(sanitized) > 48:
            sanitized = sanitized[:48].rstrip("._-")
        if not sanitized:
            sanitized = f"track_{uuid.uuid4().hex[:8]}"

        candidate = self.music_dir / f"{sanitized}{ext}"
        counter = 2
        while candidate.exists():
            candidate = self.music_dir / f"{sanitized}_{counter}{ext}"
            counter += 1
        return candidate


@dataclass(frozen=True, slots=True)
class MusicBeatAnalysis:
    """Detected hook/chorus beat drop timestamp and beat grids for an audio track."""

    beat_drop_sec: float
    post_drop_beats: list[float]
    bpm: float
    duration_sec: float
    all_beats: list[float] = field(default_factory=list)


def analyze_pcm_beats(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 8000,
    min_cut_interval_sec: float = 0.55,
    target_duration_sec: float | None = None,
) -> MusicBeatAnalysis | None:
    """Detect the song's main beat drop / chorus surge and beat timestamps from mono s16le PCM."""
    usable_len = (len(pcm_bytes) // 2) * 2
    if usable_len < sample_rate * 2 * 3:
        return None

    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable_len])
    total_samples = len(samples)
    frame_size = max(1, sample_rate // 40)  # 25 ms frames
    n_frames = total_samples // frame_size
    if n_frames < 120:
        return None

    hop_sec = frame_size / float(sample_rate)
    duration_sec = total_samples / float(sample_rate)

    rms: list[float] = []
    bass: list[float] = []
    lp = 0.0
    alpha = 0.14
    for f_idx in range(n_frames):
        base = f_idx * frame_size
        sum_sq = 0.0
        bass_sq = 0.0
        for j in range(base, base + frame_size):
            val = samples[j] / 32768.0
            lp = lp + alpha * (val - lp)
            sum_sq += val * val
            bass_sq += lp * lp
        rms.append(math.sqrt(sum_sq / frame_size))
        bass.append(math.sqrt(bass_sq / frame_size))

    flux: list[float] = [0.0]
    for i in range(1, n_frames):
        diff_rms = max(0.0, rms[i] - rms[i - 1])
        diff_bass = max(0.0, bass[i] - bass[i - 1])
        flux.append(diff_rms + 1.5 * diff_bass)

    # Detect the strongest pre-drop -> post-drop sustained energy + bass surge within playable span.
    win = max(1, int(round(1.5 / hop_sec)))
    start_idx = max(win, int(round(1.5 / hop_sec)))
    max_search_sec = (
        min(35.0, max(3.0, float(target_duration_sec) * 0.65))
        if target_duration_sec is not None and target_duration_sec > 3.0
        else 35.0
    )
    end_idx = min(n_frames - win, int(round(max_search_sec / hop_sec)))

    best_score = 0.0
    fallback_drop_sec = min(duration_sec * 0.25, max_search_sec * 0.5, 4.0)
    drop_idx = min(n_frames - 1, int(round(fallback_drop_sec / hop_sec)))

    if end_idx > start_idx:
        for i in range(start_idx, end_idx):
            prev_e = sum(rms[i - win : i]) / win
            next_e = sum(rms[i : i + win]) / win
            prev_b = sum(bass[i - win : i]) / win
            next_b = sum(bass[i : i + win]) / win
            score = max(0.0, next_e - prev_e) * (next_e / (prev_e + 0.015)) + 0.6 * max(
                0.0, next_b - prev_b
            ) * (next_b / (prev_b + 0.015))
            if score > best_score:
                best_score = score
                drop_idx = i

        if best_score > 1e-4:
            snap_rad = max(1, int(round(0.25 / hop_sec)))
            s_lo = max(1, drop_idx - snap_rad)
            s_hi = min(n_frames, drop_idx + snap_rad + 1)
            drop_idx = max(range(s_lo, s_hi), key=lambda idx: flux[idx])
        else:
            drop_idx = min(n_frames - 1, int(round(fallback_drop_sec / hop_sec)))

    beat_drop_sec = round(drop_idx * hop_sec, 3)

    # Adaptive local onset peak picking across the full track (from 0.4s onward).
    half_win = max(4, int(round(1.0 / hop_sec)))
    min_raw_gap = max(1, int(round(0.35 / hop_sec)))
    scan_start_idx = max(1, int(round(0.4 / hop_sec)))
    raw_peaks: list[int] = []
    for i in range(scan_start_idx, max(1, n_frames - 3)):
        f_val = flux[i]
        if f_val <= 0.0:
            continue
        nbr_lo = max(0, i - 3)
        nbr_hi = min(n_frames, i + 4)
        if f_val < max(flux[nbr_lo:nbr_hi]):
            continue
        win_lo = max(scan_start_idx, i - half_win)
        win_hi = min(n_frames, i + half_win + 1)
        seg = flux[win_lo:win_hi]
        local_mean = sum(seg) / len(seg)
        var = sum((x - local_mean) ** 2 for x in seg) / len(seg)
        local_std = math.sqrt(var)
        if f_val > local_mean + 0.85 * local_std:
            if not raw_peaks or (i - raw_peaks[-1]) >= min_raw_gap:
                raw_peaks.append(i)

    raw_times = [round(idx * hop_sec, 3) for idx in raw_peaks]

    # Estimate dominant BPM from inter-peak intervals folded into [0.38s, 0.90s].
    folded: list[float] = []
    for k in range(1, len(raw_times)):
        delta = raw_times[k] - raw_times[k - 1]
        if delta <= 0.05:
            continue
        while delta < 0.38:
            delta *= 2.0
        while delta > 0.90:
            delta *= 0.5
        folded.append(delta)

    if folded:
        folded.sort()
        period = folded[len(folded) // 2]
    else:
        period = 0.5
    bpm = round(60.0 / period, 1)

    all_beats: list[float] = []
    for t in raw_times:
        if t < 0.4:
            continue
        if not all_beats or (t - all_beats[-1]) >= min_cut_interval_sec:
            all_beats.append(t)
    if beat_drop_sec >= 0.4 and all(abs(b - beat_drop_sec) >= 0.25 for b in all_beats):
        all_beats.append(beat_drop_sec)
        all_beats.sort()

    step = period if period >= min_cut_interval_sec else period * 2.0
    if len(all_beats) < 4:
        anchor = all_beats[-1] if all_beats else beat_drop_sec
        cursor = anchor + step
        while cursor < duration_sec - 0.3 and len(all_beats) < 64:
            all_beats.append(round(cursor, 3))
            cursor += step
        # Also backfill pre-anchor beats if needed
        back_cursor = anchor - step
        while back_cursor >= 0.45 and len(all_beats) < 64:
            all_beats.append(round(back_cursor, 3))
            back_cursor -= step
        all_beats = sorted(set(all_beats))

    post_drop_beats: list[float] = [beat_drop_sec]
    for t in raw_times:
        if t >= beat_drop_sec + min_cut_interval_sec and (t - post_drop_beats[-1]) >= min_cut_interval_sec:
            post_drop_beats.append(t)

    if len(post_drop_beats) < 4:
        cursor = post_drop_beats[-1] + step
        while cursor < duration_sec - 0.3 and len(post_drop_beats) < 64:
            post_drop_beats.append(round(cursor, 3))
            cursor += step

    return MusicBeatAnalysis(
        beat_drop_sec=beat_drop_sec,
        post_drop_beats=post_drop_beats,
        bpm=bpm,
        duration_sec=round(duration_sec, 3),
        all_beats=all_beats,
    )


def analyze_music_beats(
    music_path: str | Path,
    *,
    max_duration_sec: float = 90.0,
    target_duration_sec: float | None = None,
) -> MusicBeatAnalysis | None:
    """Decode up to max_duration_sec of an audio file via FFmpeg and detect its beat drop & beats."""
    cmd = [
        "ffmpeg",
        "-threads",
        "2",
        "-i",
        str(music_path),
        "-t",
        f"{max_duration_sec:.2f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        if proc.returncode != 0 or not proc.stdout:
            return None
        return analyze_pcm_beats(
            proc.stdout,
            sample_rate=8000,
            target_duration_sec=target_duration_sec,
        )
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        return None


def build_audio_preview_command(
    source_path: str | Path,
    output_path: str | Path,
    *,
    duration_sec: float = 5.0,
) -> list[str]:
    """Build the FFmpeg command to clip the opening seconds of a track into a lightweight MP3."""
    dur = max(0.5, float(duration_sec))
    return [
        "ffmpeg",
        "-y",
        "-ss",
        "0",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(source_path),
        "-vn",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "128k",
        str(output_path),
    ]


def render_audio_preview(
    source_path: str | Path,
    output_path: str | Path,
    *,
    duration_sec: float = 5.0,
    timeout_sec: float = 20.0,
) -> Path:
    """Clip the first duration_sec seconds of an audio file into a preview MP3."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_audio_preview_command(source_path, out, duration_sec=duration_sec)
    subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return out
