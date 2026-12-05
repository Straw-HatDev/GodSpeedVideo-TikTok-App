"""Visual theme presets mapped to FFmpeg color/look filters and subtitle styles."""

from __future__ import annotations

from dataclasses import dataclass

from tiktok_workflow.models import AccountProfile


@dataclass(frozen=True, slots=True)
class ThemePreset:
    """Visual grading, sharpening, vignette, and typography look for an edit."""

    theme_id: str
    name: str
    pool: str
    description: str
    brightness: float
    contrast: float
    saturation: float
    rs: float  # red shadows
    gs: float  # green shadows
    bs: float  # blue shadows
    rh: float  # red highlights
    bh: float  # blue highlights
    sharpen_amount: float
    vignette_angle: float | None
    font_name: str
    overlay_primary_ass: str
    overlay_back_ass: str
    subtitle_primary_ass: str
    subtitle_outline_ass: str

    def to_ffmpeg_filters(self) -> list[str]:
        """Build portable FFmpeg color-grading and finishing filter stages."""
        filters = [
            f"eq=brightness={self.brightness:.3f}:contrast={self.contrast:.3f}:saturation={self.saturation:.3f}",
            (
                f"colorbalance=rs={self.rs:.3f}:gs={self.gs:.3f}:bs={self.bs:.3f}"
                f":rh={self.rh:.3f}:bh={self.bh:.3f}"
            ),
            f"unsharp=5:5:{self.sharpen_amount:.2f}:5:5:0.0",
        ]
        if self.vignette_angle is not None:
            filters.append(f"vignette=angle={self.vignette_angle:.4f}")
        return filters


THEMES: dict[str, ThemePreset] = {
    # ------------------------------------------------------------------
    # Pool A: Face Account 1 (Warm, authentic, conversational)
    # ------------------------------------------------------------------
    "warm_cinematic": ThemePreset(
        theme_id="warm_cinematic",
        name="Warm Cinematic",
        pool="A",
        description="Golden highlights, rich skin tones, gentle cinema vignette",
        brightness=0.01,
        contrast=1.08,
        saturation=1.12,
        rs=0.03,
        gs=0.01,
        bs=-0.03,
        rh=0.06,
        bh=-0.04,
        sharpen_amount=0.45,
        vignette_angle=0.35,
        font_name="DejaVu Sans",
        overlay_primary_ass="&H00FFFFFF",
        overlay_back_ass="&H70000000",
        subtitle_primary_ass="&H00FFFFFF",
        subtitle_outline_ass="&H00000000",
    ),
    "crisp_studio": ThemePreset(
        theme_id="crisp_studio",
        name="Crisp Studio",
        pool="A",
        description="Balanced studio lighting with natural contrast and clean skin detail",
        brightness=0.02,
        contrast=1.06,
        saturation=1.05,
        rs=0.01,
        gs=0.00,
        bs=0.00,
        rh=0.02,
        bh=0.01,
        sharpen_amount=0.60,
        vignette_angle=None,
        font_name="DejaVu Sans",
        overlay_primary_ass="&H00FFFFFF",
        overlay_back_ass="&H70000000",
        subtitle_primary_ass="&H00FFFFFF",
        subtitle_outline_ass="&H00000000",
    ),
    "clean_minimal": ThemePreset(
        theme_id="clean_minimal",
        name="Clean Minimal",
        pool="A",
        description="Soft daylight lift with muted filmic saturation",
        brightness=0.04,
        contrast=1.03,
        saturation=0.96,
        rs=0.02,
        gs=0.01,
        bs=-0.01,
        rh=0.03,
        bh=-0.02,
        sharpen_amount=0.35,
        vignette_angle=None,
        font_name="Liberation Sans",
        overlay_primary_ass="&H00FFFFFF",
        overlay_back_ass="&H70000000",
        subtitle_primary_ass="&H00FFFFFF",
        subtitle_outline_ass="&H00000000",
    ),
    # ------------------------------------------------------------------
    # Pool B: Face Account 2 (Cool, sharp, high-contrast analyst)
    # ------------------------------------------------------------------
    "cool_editorial": ThemePreset(
        theme_id="cool_editorial",
        name="Cool Editorial",
        pool="B",
        description="Crisp cool shadows, punchy clarity, modern analytical look",
        brightness=0.00,
        contrast=1.14,
        saturation=0.95,
        rs=-0.03,
        gs=0.00,
        bs=0.05,
        rh=-0.02,
        bh=0.04,
        sharpen_amount=0.75,
        vignette_angle=0.30,
        font_name="DejaVu Sans",
        overlay_primary_ass="&H00FFFFFF",
        overlay_back_ass="&H80101820",
        subtitle_primary_ass="&H00FFFFFF",
        subtitle_outline_ass="&H00000000",
    ),
    "moody_contrast": ThemePreset(
        theme_id="moody_contrast",
        name="Moody Contrast",
        pool="B",
        description="Deep shadows, strong micro-contrast, dramatic frame",
        brightness=-0.03,
        contrast=1.20,
        saturation=0.88,
        rs=-0.02,
        gs=-0.01,
        bs=0.04,
        rh=0.01,
        bh=0.03,
        sharpen_amount=0.80,
        vignette_angle=0.50,
        font_name="DejaVu Sans",
        overlay_primary_ass="&H00FFFFFF",
        overlay_back_ass="&H90000000",
        subtitle_primary_ass="&H00FFFFFF",
        subtitle_outline_ass="&H00000000",
    ),
    "bright_daylight": ThemePreset(
        theme_id="bright_daylight",
        name="Bright Daylight",
        pool="B",
        description="High-key bright whites, cool crisp neutrality, energetic feel",
        brightness=0.05,
        contrast=1.10,
        saturation=1.08,
        rs=-0.01,
        gs=0.01,
        bs=0.03,
        rh=0.00,
        bh=0.04,
        sharpen_amount=0.65,
        vignette_angle=None,
        font_name="Liberation Sans",
        overlay_primary_ass="&H00FFFFFF",
        overlay_back_ass="&H70000000",
        subtitle_primary_ass="&H00FFFFFF",
        subtitle_outline_ass="&H00000000",
    ),
    # ------------------------------------------------------------------
    # Pool C: Account 3 (High-retention visual + overlays & subtitles)
    # ------------------------------------------------------------------
    "bold_pop": ThemePreset(
        theme_id="bold_pop",
        name="Bold Pop",
        pool="C",
        description="Vibrant punchy colors built for attention-grabbing captions",
        brightness=0.02,
        contrast=1.15,
        saturation=1.22,
        rs=0.01,
        gs=0.00,
        bs=0.01,
        rh=0.04,
        bh=-0.01,
        sharpen_amount=0.70,
        vignette_angle=0.25,
        font_name="DejaVu Sans",
        overlay_primary_ass="&H0000E5FF",  # vibrant yellow-gold in BGR
        overlay_back_ass="&HC0000000",
        subtitle_primary_ass="&H00FFFFFF",
        subtitle_outline_ass="&H00000000",
    ),
    "neon_highlight": ThemePreset(
        theme_id="neon_highlight",
        name="Neon Highlight",
        pool="C",
        description="High-contrast electric teal & cyan accents with sharp detail",
        brightness=-0.01,
        contrast=1.18,
        saturation=1.20,
        rs=-0.03,
        gs=0.02,
        bs=0.06,
        rh=0.02,
        bh=0.05,
        sharpen_amount=0.85,
        vignette_angle=0.40,
        font_name="DejaVu Sans",
        overlay_primary_ass="&H00FFF000",  # electric cyan in BGR
        overlay_back_ass="&HC80B0B14",
        subtitle_primary_ass="&H0000FFFF",  # crisp yellow highlight subtitles
        subtitle_outline_ass="&H00000000",
    ),
    "editorial_frame": ThemePreset(
        theme_id="editorial_frame",
        name="Editorial Frame",
        pool="C",
        description="Clean magazine look with high legibility boxed hook titles",
        brightness=0.01,
        contrast=1.10,
        saturation=1.04,
        rs=0.00,
        gs=0.00,
        bs=0.02,
        rh=0.01,
        bh=0.02,
        sharpen_amount=0.55,
        vignette_angle=0.20,
        font_name="Liberation Sans",
        overlay_primary_ass="&H00FFFFFF",
        overlay_back_ass="&HD0181818",
        subtitle_primary_ass="&H00FFFFFF",
        subtitle_outline_ass="&H00101010",
    ),
}


def get_theme(theme_id: str) -> ThemePreset:
    """Return a ThemePreset by ID or raise KeyError."""
    if theme_id not in THEMES:
        raise KeyError(f"Unknown theme_id: {theme_id!r}")
    return THEMES[theme_id]


def list_themes_for_account(account: AccountProfile) -> list[ThemePreset]:
    """Return the ThemePresets configured for a given account."""
    return [get_theme(tid) for tid in account.visual_theme_pool if tid in THEMES]
