"""Tests for ASS subtitle/overlay generation, cue remapping, and FFmpeg command compilation."""

from __future__ import annotations

import unittest
from pathlib import Path

from tiktok_workflow.config import load_accounts_config
from tiktok_workflow.models import EditPlan, SubtitleCue, TextOverlayCue, VideoSegment
from tiktok_workflow.subtitles import (
    escape_ass_text,
    format_ass_timestamp,
    generate_ass_subtitles,
    remap_cues_to_segments,
)
from tiktok_workflow.themes import get_theme
from tiktok_workflow.video_editor import build_ffmpeg_command, escape_ffmpeg_filter_path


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

    def test_ffmpeg_command_respects_caption_only_vs_overlays(self) -> None:
        plan = EditPlan(
            account_id="face_a",
            theme_id="warm_cinematic",
            segments=[
                VideoSegment(start_sec=0.0, end_sec=5.0, zoom_factor=1.05),
                VideoSegment(start_sec=6.0, end_sec=12.0, zoom_factor=1.15),
            ],
        )
        ass_path = Path("C:/data/rendered/test.ass")

        # Face A: caption_only must NEVER embed ass= filter
        cmd_face_a = build_ffmpeg_command(
            source_path="raw.mp4",
            output_path="out_a.mp4",
            edit_plan=plan,
            theme=get_theme("warm_cinematic"),
            ass_path=ass_path,
            account_profile=self.accounts_cfg.get("face_a"),
        )
        fc_a = cmd_face_a[cmd_face_a.index("-filter_complex") + 1]
        self.assertIn("concat=n=2:v=1:a=1[v_cat][a_cat]", fc_a)
        self.assertIn("loudnorm=I=-14", fc_a)
        self.assertNotIn("ass='", fc_a)

        # Account C: overlays_and_subtitles MUST include escaped ass= filter
        plan_c = EditPlan(
            account_id="account_c",
            theme_id="bold_pop",
            segments=plan.segments,
        )
        cmd_acc_c = build_ffmpeg_command(
            source_path="raw.mp4",
            output_path="out_c.mp4",
            edit_plan=plan_c,
            theme=get_theme("bold_pop"),
            ass_path=ass_path,
            account_profile=self.accounts_cfg.get("account_c"),
        )
        fc_c = cmd_acc_c[cmd_acc_c.index("-filter_complex") + 1]
        self.assertIn("ass='C\\:/data/rendered/test.ass'", fc_c)
        self.assertEqual(escape_ffmpeg_filter_path("C:\\tmp\\a'b.ass"), r"C\:/tmp/a\'b.ass")
        self.assertEqual(cmd_acc_c[cmd_acc_c.index("-filter_threads") + 1], "2")
        self.assertEqual(cmd_acc_c[cmd_acc_c.index("-filter_complex_threads") + 1], "2")
        self.assertEqual(cmd_acc_c[cmd_acc_c.index("-preset") + 1], "veryfast")
        self.assertIn("threads=2:lookahead_threads=1:rc-lookahead=15", cmd_acc_c)
        self.assertIn("-threads", cmd_acc_c)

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


if __name__ == "__main__":
    unittest.main()
