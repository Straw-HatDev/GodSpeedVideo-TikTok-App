"""Tests for ASS subtitle/overlay generation, cue remapping, and FFmpeg command compilation."""

from __future__ import annotations

import unittest
from pathlib import Path

from tiktok_workflow.config import load_accounts_config
from tiktok_workflow.models import (
    AccountProfile,
    EditPlan,
    SubtitleCue,
    TextMode,
    TextOverlayCue,
    VideoSegment,
)
from tiktok_workflow.subtitles import (
    escape_ass_text,
    format_ass_timestamp,
    generate_ass_subtitles,
    remap_cues_to_segments,
)
from tiktok_workflow.themes import get_theme
from tiktok_workflow.video_editor import (
    build_ffmpeg_command,
    escape_ffmpeg_filter_path,
    prepare_ass_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SubtitlesAndFFmpegTests(unittest.TestCase):
    def setUp(self) -> None:
        self.accounts_cfg = load_accounts_config(PROJECT_ROOT / "config" / "accounts.json")

    def test_ass_timestamp_and_escaping(self) -> None:
        self.assertEqual(format_ass_timestamp(0.0), "0:00:00.00")
        self.assertEqual(format_ass_timestamp(65.25), "0:01:05.25")
        self.assertEqual(escape_ass_text("Hello {world}\nLine 2"), r"Hello \{world\}\NLine 2")

    def test_remap_cues_across_jump_cuts(self) -> None:
        segments = [
            VideoSegment(start_sec=1.0, end_sec=4.0),  # output [0.0, 3.0]
            VideoSegment(start_sec=6.0, end_sec=10.0), # output [3.0, 7.0]
        ]
        overlays = [TextOverlayCue(start_sec=1.5, end_sec=3.5, text="HOOK")]
        subtitles = [SubtitleCue(start_sec=6.5, end_sec=8.5, text="Second segment")]
        mapped_ov, mapped_sub = remap_cues_to_segments(overlays, subtitles, segments)

        self.assertEqual(len(mapped_ov), 1)
        self.assertAlmostEqual(mapped_ov[0].start_sec, 0.5)
        self.assertAlmostEqual(mapped_ov[0].end_sec, 2.5)

        self.assertEqual(len(mapped_sub), 1)
        self.assertAlmostEqual(mapped_sub[0].start_sec, 3.5)
        self.assertAlmostEqual(mapped_sub[0].end_sec, 5.5)

    def test_generate_ass_uses_tiktok_safe_zones(self) -> None:
        ass = generate_ass_subtitles(
            overlays=[TextOverlayCue(0.0, 3.0, "WAIT FOR THIS")],
            subtitles=[SubtitleCue(0.5, 2.5, "Watch how this works")],
            theme=get_theme("bold_pop"),
        )
        self.assertIn("PlayResX: 1080", ass)
        self.assertIn("PlayResY: 1920", ass)
        self.assertIn("Style: HookOverlay", ass)
        self.assertIn("Style: BottomSubtitle", ass)
        self.assertIn("Dialogue: 1,0:00:00.00,0:00:03.00,HookOverlay,,0,0,0,,WAIT FOR THIS", ass)
        self.assertIn("Dialogue: 0,0:00:00.50,0:00:02.50,BottomSubtitle,,0,0,0,,Watch how this works", ass)

    def test_ffmpeg_command_respects_text_modes(self) -> None:
        plan = EditPlan(
            account_id="cap_only",
            theme_id="warm_cinematic",
            segments=[
                VideoSegment(start_sec=0.0, end_sec=5.0, zoom_factor=1.05),
                VideoSegment(start_sec=6.0, end_sec=12.0, zoom_factor=1.15),
            ],
        )
        ass_path = Path("C:/data/rendered/test.ass")
        caption_only_profile = AccountProfile(
            account_id="cap_only",
            display_name="Caption Only",
            short_label="CapOnly",
            content_type="face_talking",
            text_mode=TextMode.CAPTION_ONLY,
            persona="Direct",
            tone="warm",
            visual_theme_pool=["warm_cinematic"],
            default_theme_id="warm_cinematic",
            hashtag_pool=["#storytime"],
        )

        # caption_only must NEVER embed ass= filter
        cmd_cap = build_ffmpeg_command(
            source_path="raw.mp4",
            output_path="out_cap.mp4",
            edit_plan=plan,
            theme=get_theme("warm_cinematic"),
            ass_path=ass_path,
            account_profile=caption_only_profile,
        )
        fc_cap = cmd_cap[cmd_cap.index("-filter_complex") + 1]
        self.assertIn("concat=n=2:v=1:a=1[v_cat][a_cat]", fc_cap)
        self.assertIn("loudnorm=I=-14", fc_cap)
        self.assertNotIn("ass='", fc_cap)

        # SimulaCode (subtitles_only) & Quantum Carrot (overlays_and_subtitles) MUST embed ass= filter
        for acc_id, theme_id in (("face_a", "warm_cinematic"), ("face_b", "bold_pop")):
            plan_acc = EditPlan(
                account_id=acc_id,
                theme_id=theme_id,
                segments=plan.segments,
            )
            cmd_acc = build_ffmpeg_command(
                source_path="raw.mp4",
                output_path=f"out_{acc_id}.mp4",
                edit_plan=plan_acc,
                theme=get_theme(theme_id),
                ass_path=ass_path,
                account_profile=self.accounts_cfg.get(acc_id),
            )
            fc_acc = cmd_acc[cmd_acc.index("-filter_complex") + 1]
            self.assertIn("ass='C\\:/data/rendered/test.ass'", fc_acc)
            self.assertEqual(cmd_acc[cmd_acc.index("-filter_threads") + 1], "2")
            self.assertEqual(cmd_acc[cmd_acc.index("-filter_complex_threads") + 1], "2")
            self.assertEqual(cmd_acc[cmd_acc.index("-preset") + 1], "veryfast")
            self.assertIn("threads=2:lookahead_threads=1:rc-lookahead=15", cmd_acc)
        self.assertEqual(escape_ffmpeg_filter_path("C:\\tmp\\a'b.ass"), r"C\:/tmp/a\'b.ass")

    def test_creative_nonlinear_ffmpeg_and_speed_remapped_ass(self) -> None:
        segments = [
            VideoSegment(
                start_sec=8.0,
                end_sec=10.0,
                zoom_factor=1.3,
                crop_y_offset=-0.1,
                speed=1.25,
                effect="bw_noir",
            ),
            VideoSegment(
                start_sec=0.0,
                end_sec=5.0,
                zoom_factor=1.1,
                speed=1.0,
                effect="dreamy_glow",
            ),
        ]
        plan = EditPlan(
            account_id="face_b",
            theme_id="neon_highlight",
            segments=segments,
        )
        cmd = build_ffmpeg_command(
            source_path="raw.mp4",
            output_path="creative.mp4",
            edit_plan=plan,
            theme=get_theme("neon_highlight"),
            account_profile=self.accounts_cfg.get("face_b"),
        )
        fc = cmd[cmd.index("-filter_complex") + 1]
        # Nonlinear cold-open segments use per-segment -ss / -t fast-seek inputs instead of trim=
        self.assertIn("-ss", cmd)
        self.assertIn("8.000", cmd)
        self.assertIn("2.000", cmd)
        self.assertIn("setpts=(PTS-STARTPTS)/1.2500", fc)
        self.assertIn("atempo=1.2500", fc)
        self.assertIn("hue=s=0,eq=contrast=1.28:brightness=-0.02", fc)
        self.assertIn("concat=n=2:v=1:a=1[v_cat][a_cat]", fc)

        # Speed-scaled ASS cue projection + center_impact / lower_callout styles
        mapped_ov, mapped_sub = remap_cues_to_segments(
            overlays=[
                TextOverlayCue(8.0, 9.25, "WAIT FOR IT", position="center_impact"),
                TextOverlayCue(1.0, 3.0, "NOTE", position="lower_callout"),
            ],
            subtitles=[SubtitleCue(0.0, 2.0, "Speed scaled line")],
            segments=segments,
        )
        self.assertAlmostEqual(mapped_ov[0].end_sec, 1.0)  # 1.25s at 1.25x = 1.0s
        self.assertAlmostEqual(mapped_ov[1].start_sec, 2.6)  # cold open output 1.6s + 1.0s
        self.assertAlmostEqual(mapped_sub[0].start_sec, 1.6)
        ass = generate_ass_subtitles(mapped_ov, mapped_sub, theme=get_theme("neon_highlight"))
        self.assertIn("Style: CenterImpact", ass)
        self.assertIn("Style: LowerCallout", ass)
        self.assertIn(r"{\fad(120,120)}WAIT FOR IT", ass)
        self.assertIn(r"{\fad(120,120)}NOTE", ass)

    def test_ffmpeg_command_silent_video_fallback(self) -> None:
        plan = EditPlan(
            account_id="account_c",
            theme_id="bold_pop",
            segments=[
                VideoSegment(start_sec=0.0, end_sec=4.0, zoom_factor=1.05),
                VideoSegment(start_sec=5.0, end_sec=9.0, zoom_factor=1.12),
            ],
        )
        cmd = build_ffmpeg_command(
            source_path="muted.mp4",
            output_path="out_muted.mp4",
            edit_plan=plan,
            theme=get_theme("bold_pop"),
            account_profile=self.accounts_cfg.get("account_c"),
            has_audio=False,
        )
        fc = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("anullsrc=channel_layout=stereo:sample_rate=44100", cmd)
        self.assertIn("-shortest", cmd)
        self.assertIn("1:a", cmd)
        self.assertIn("concat=n=2:v=1:a=0[v_cat]", fc)
        self.assertNotIn("[0:a]", fc)
        self.assertNotIn("loudnorm", fc)

    def test_ffmpeg_command_mixes_music_with_vocal_highlight_and_noise_reduction(self) -> None:
        plan = EditPlan(
            account_id="face_a",
            theme_id="warm_cinematic",
            segments=[
                VideoSegment(start_sec=0.0, end_sec=5.0, zoom_factor=1.05),
                VideoSegment(start_sec=6.0, end_sec=12.0, zoom_factor=1.12),
            ],
            music_path="data/music/lofi_beat.mp3",
            edit_style="standard",
        )
        cmd = build_ffmpeg_command(
            source_path="raw.mp4",
            output_path="out_music.mp4",
            edit_plan=plan,
            theme=get_theme("warm_cinematic"),
            account_profile=self.accounts_cfg.get("face_a"),
            has_audio=True,
            music_path="data/music/lofi_beat.mp3",
        )
        fc = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("-stream_loop", cmd)
        self.assertIn("data/music/lofi_beat.mp3", cmd)
        self.assertIn("highpass=f=85,lowpass=f=12000,afftdn=nf=-22:tn=1", fc)
        self.assertIn("equalizer=f=3000:t=q:w=1.2:g=3.0", fc)
        self.assertIn("acompressor=", fc)
        self.assertIn("loudnorm=I=-14", fc)
        self.assertIn("loudnorm=I=-16", fc)
        self.assertIn("aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo", fc)
        self.assertIn("asetpts=PTS-STARTPTS,atrim=duration=11.500", fc)
        self.assertIn("volume=0.38", fc)
        self.assertIn("sidechaincompress=threshold=0.10:ratio=2.2", fc)
        self.assertIn("amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.95[aout]", fc)
        self.assertEqual(cmd[cmd.index("-map", cmd.index("-map") + 1) + 1], "[aout]")

    def test_ffmpeg_edit_mode_music_mix_and_no_subtitles(self) -> None:
        import tempfile

        plan = EditPlan(
            account_id="face_b",
            theme_id="bold_pop",
            segments=[
                VideoSegment(start_sec=0.0, end_sec=3.0, zoom_factor=1.20),
                VideoSegment(start_sec=4.0, end_sec=8.0, zoom_factor=1.10),
            ],
            subtitles=[SubtitleCue(0.0, 2.0, "Should be omitted in edit mode")],
            music_path="data/music/hype.mp3",
            edit_style="edit",
        )
        with tempfile.TemporaryDirectory() as tmp:
            ass_out = Path(tmp) / "edit.ass"
            res = prepare_ass_file(
                plan,
                get_theme("bold_pop"),
                ass_out,
                self.accounts_cfg.get("face_b"),
                has_audio=True,
            )
            self.assertIsNone(res)
            self.assertFalse(ass_out.exists())

            # Standard mode produces bottom black-box ASS with yellow spoken karaoke highlight
            plan_std = EditPlan(
                account_id="face_a",
                theme_id="warm_cinematic",
                segments=[VideoSegment(start_sec=0.0, end_sec=5.0)],
                subtitles=[SubtitleCue(0.2, 2.8, "Spoken words here")],
                edit_style="standard",
            )
            std_ass_out = Path(tmp) / "std.ass"
            std_res = prepare_ass_file(
                plan_std,
                get_theme("warm_cinematic"),
                std_ass_out,
                self.accounts_cfg.get("face_a"),
                has_audio=True,
            )
            self.assertIsNotNone(std_res)
            ass_content = std_ass_out.read_text(encoding="utf-8")
            self.assertIn("Style: KaraokeSubtitle", ass_content)
            self.assertIn("&H0000E5FF,&H00FFFFFF,&HC0000000", ass_content)
            self.assertIn(r"\kf", ass_content)

        cmd = build_ffmpeg_command(
            source_path="raw.mp4",
            output_path="out_mixtape.mp4",
            edit_plan=plan,
            theme=get_theme("bold_pop"),
            ass_path=Path("ignored.ass"),
            account_profile=self.accounts_cfg.get("face_b"),
            has_audio=True,
            music_path="data/music/hype.mp3",
        )
        fc = cmd[cmd.index("-filter_complex") + 1]
        self.assertNotIn("ass='", fc)
        self.assertIn("volume=0.92", fc)
        self.assertIn("volume=0.18[orig_subtle]", fc)
        self.assertIn("[music_main][orig_subtle]amix=inputs=2", fc)

    def test_ffmpeg_command_silent_source_with_music_and_nonlinear_idx(self) -> None:
        # Silent clip + music uses music directly as [aout] without anullsrc
        plan_silent = EditPlan(
            account_id="face_a",
            theme_id="warm_cinematic",
            segments=[VideoSegment(start_sec=0.0, end_sec=8.0)],
            music_path="data/music/bed.mp3",
        )
        cmd_silent = build_ffmpeg_command(
            source_path="muted.mp4",
            output_path="muted_music.mp4",
            edit_plan=plan_silent,
            theme=get_theme("warm_cinematic"),
            account_profile=self.accounts_cfg.get("face_a"),
            has_audio=False,
            music_path="data/music/bed.mp3",
        )
        fc_silent = cmd_silent[cmd_silent.index("-filter_complex") + 1]
        self.assertNotIn("anullsrc", " ".join(cmd_silent))
        self.assertIn("[1:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,asetpts=PTS-STARTPTS,atrim=duration=8.000", fc_silent)
        self.assertIn("loudnorm=I=-14:TP=-1.5:LRA=11", fc_silent)
        self.assertIn("-shortest", cmd_silent)
        self.assertIn("[aout]", cmd_silent)

        # Nonlinear 2-segment edit -> music input index is 2
        plan_nl = EditPlan(
            account_id="face_b",
            theme_id="neon_highlight",
            segments=[
                VideoSegment(start_sec=8.0, end_sec=10.0, speed=1.25),
                VideoSegment(start_sec=0.0, end_sec=5.0, speed=1.0),
            ],
            music_path="data/music/bed.mp3",
        )
        cmd_nl = build_ffmpeg_command(
            source_path="raw.mp4",
            output_path="nl_music.mp4",
            edit_plan=plan_nl,
            theme=get_theme("neon_highlight"),
            account_profile=self.accounts_cfg.get("face_b"),
            has_audio=True,
            music_path="data/music/bed.mp3",
        )
        fc_nl = cmd_nl[cmd_nl.index("-filter_complex") + 1]
        self.assertIn("[2:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo", fc_nl)

    def test_prepare_ass_file_omits_subtitles_when_video_has_no_audio(self) -> None:
        import tempfile

        plan = EditPlan(
            account_id="face_a",
            theme_id="warm_cinematic",
            segments=[VideoSegment(start_sec=0.0, end_sec=6.0)],
            subtitles=[SubtitleCue(0.0, 2.5, "Should not render on muted video")],
        )
        with tempfile.TemporaryDirectory() as tmp:
            ass_out = Path(tmp) / "muted.ass"
            res = prepare_ass_file(
                plan,
                get_theme("warm_cinematic"),
                ass_out,
                self.accounts_cfg.get("face_a"),
                has_audio=False,
            )
            self.assertIsNone(res)
            self.assertFalse(ass_out.exists())


if __name__ == "__main__":
    unittest.main()
