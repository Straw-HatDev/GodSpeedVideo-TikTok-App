"""Saved background music library management and track display helpers."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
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
