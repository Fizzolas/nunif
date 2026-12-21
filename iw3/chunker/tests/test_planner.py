import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from iw3.chunker.config_loader import load_iw3_settings
from iw3.chunker.planner import (
    VideoInfo,
    check_disk_space,
    compute_temp_budget_plan,
    format_hhmmss,
    plan_chunks,
)
from iw3.chunker.tests.test_config_loader import SAMPLE_CFG


def _make_info(duration_sec: float, fps: int = 24) -> VideoInfo:
    return VideoInfo(
        path=Path("movie.mkv"),
        width=1920,
        height=1080,
        source_fps=Fraction(fps, 1),
        effective_fps=Fraction(fps, 1),
        duration_sec=duration_sec,
        estimated_frames=int(round(duration_sec * fps)),
        has_audio=True,
        audio_codecs=["aac"],
    )


class TestPlanner(unittest.TestCase):
    def test_short_video_single_chunk(self) -> None:
        info = _make_info(300.0)
        chunks = plan_chunks(info, {1000, 2000}, chunk_minutes=15.0, padding_sec=2.0)
        self.assertEqual(len(chunks), 1)
        self.assertIsNone(chunks[0].keep_start_pts)
        self.assertIsNone(chunks[0].keep_end_pts)
        self.assertIsNone(chunks[0].export_start_time)
        self.assertIsNone(chunks[0].export_end_time)

    def test_scene_aligned_disjoint_contiguous(self) -> None:
        # 45 minutes @ 24fps = 64800 frames; scene cuts near 14.5m and 30.2m
        info = _make_info(45 * 60.0, fps=24)
        cut1 = int(14.5 * 60 * 24)
        cut2 = int(30.2 * 60 * 24)
        chunks = plan_chunks(info, {cut1, cut2, 500}, chunk_minutes=15.0, padding_sec=2.0)
        self.assertEqual(len(chunks), 3)
        self.assertIsNone(chunks[0].keep_start_pts)
        self.assertEqual(chunks[0].keep_end_pts, cut1)
        self.assertEqual(chunks[1].keep_start_pts, cut1 + 1)
        self.assertEqual(chunks[1].keep_end_pts, cut2)
        self.assertEqual(chunks[2].keep_start_pts, cut2 + 1)
        self.assertIsNone(chunks[2].keep_end_pts)
        self.assertTrue(all(c.aligned_to_scene for c in chunks))
        # Export time strings must be strictly integer-second HH:MM:SS
        for c in chunks:
            for t in (c.export_start_time, c.export_end_time):
                if t is not None:
                    self.assertRegex(t, r"^\d{2}:\d{2}:\d{2}$")

    def test_fallback_when_no_scene_cuts(self) -> None:
        info = _make_info(40 * 60.0, fps=24)
        chunks = plan_chunks(info, set(), chunk_minutes=15.0, padding_sec=2.0)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertFalse(chunks[0].aligned_to_scene)
        for i in range(1, len(chunks)):
            prev_end = chunks[i - 1].keep_end_pts
            assert prev_end is not None
            self.assertEqual(chunks[i].keep_start_pts, prev_end + 1)

    def test_tail_absorption(self) -> None:
        # 17 minutes with 15 min target -> fits within 1.15x = 17.25 min -> 1 chunk
        info = _make_info(17 * 60.0, fps=24)
        chunks = plan_chunks(info, set(), chunk_minutes=15.0, padding_sec=2.0)
        self.assertEqual(len(chunks), 1)

    def test_disk_check_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "test.cfg"
            cfg.write_text(SAMPLE_CFG, encoding="utf-8")
            settings = load_iw3_settings(cfg)
            info = _make_info(30 * 60.0, fps=24)
            chunks = plan_chunks(info, set(), chunk_minutes=15.0, padding_sec=2.0)

            with mock.patch("iw3.chunker.planner.shutil.disk_usage") as m_du:
                m_du.return_value = mock.Mock(free=100 * 1024**2)  # 100 MiB
                res_fail = check_disk_space(info, settings, chunks, chunks, Path(td), Path(td))
                self.assertFalse(res_fail.temp_ok)
                self.assertIsNotNone(res_fail.error_message)

                m_du.return_value = mock.Mock(free=500 * 1024**3)  # 500 GiB
                res_ok = check_disk_space(info, settings, chunks, chunks, Path(td), Path(td))
                self.assertTrue(res_ok.temp_ok)
                self.assertTrue(res_ok.output_ok)
                self.assertIsNone(res_ok.error_message)

    def test_format_hhmmss(self) -> None:
        self.assertEqual(format_hhmmss(0), "00:00:00")
        self.assertEqual(format_hhmmss(3661), "01:01:01")

    def test_temp_budget_scales_with_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "test.cfg"
            cfg.write_text(SAMPLE_CFG, encoding="utf-8")
            settings = load_iw3_settings(cfg)
            dur = 60 * 60.0
            i720 = VideoInfo(
                Path("a.mkv"), 1280, 720, Fraction(24, 1), Fraction(24, 1), dur, int(dur * 24), True, ["aac"]
            )
            i1080 = VideoInfo(
                Path("b.mkv"), 1920, 1080, Fraction(24, 1), Fraction(24, 1), dur, int(dur * 24), True, ["aac"]
            )
            i4k = VideoInfo(
                Path("c.mkv"), 3840, 2160, Fraction(24, 1), Fraction(24, 1), dur, int(dur * 24), True, ["aac"]
            )

            p720 = compute_temp_budget_plan(i720, settings, max_temp_gb=40.0, padding_sec=2.0)
            p1080 = compute_temp_budget_plan(i1080, settings, max_temp_gb=40.0, padding_sec=2.0)
            p4k = compute_temp_budget_plan(i4k, settings, max_temp_gb=40.0, padding_sec=2.0)

            self.assertGreater(p720.target_chunk_minutes, p1080.target_chunk_minutes)
            self.assertGreater(p1080.target_chunk_minutes, p4k.target_chunk_minutes)
            self.assertLessEqual(p720.est_chunks, p1080.est_chunks)
            self.assertLessEqual(p1080.est_chunks, p4k.est_chunks)

    def test_plan_chunks_respects_max_chunk_frames_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "test.cfg"
            cfg.write_text(SAMPLE_CFG, encoding="utf-8")
            settings = load_iw3_settings(cfg)
            info = _make_info(45 * 60.0, fps=24)
            budget = compute_temp_budget_plan(info, settings, max_temp_gb=25.0, padding_sec=2.0)
            scene_pts = set(range(1000, info.estimated_frames - 1000, 1200))
            chunks = plan_chunks(
                info,
                scene_pts=scene_pts,
                chunk_minutes=budget.target_chunk_minutes,
                padding_sec=2.0,
                max_chunk_frames=budget.max_chunk_frames,
            )
            self.assertGreater(len(chunks), 1)
            for c in chunks:
                self.assertLessEqual(c.est_frames, budget.max_chunk_frames)
            for i in range(1, len(chunks)):
                prev_end = chunks[i - 1].keep_end_pts
                assert prev_end is not None
                self.assertEqual(chunks[i].keep_start_pts, prev_end + 1)

            with mock.patch("iw3.chunker.planner.shutil.disk_usage") as m_du:
                m_du.return_value = mock.Mock(free=500 * 1024**3)
                est = check_disk_space(info, settings, chunks, chunks, Path(td), Path(td), padding_sec=2.0)
                self.assertLessEqual(est.chunk_export_bytes, 25.0 * (1024**3))

    def test_temp_budget_too_small_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "test.cfg"
            cfg.write_text(SAMPLE_CFG, encoding="utf-8")
            settings = load_iw3_settings(cfg)
            info = _make_info(30 * 60.0, fps=24)
            with self.assertRaises(ValueError) as ctx:
                compute_temp_budget_plan(info, settings, max_temp_gb=0.5, padding_sec=2.0)
            self.assertIn("Minimum feasible budget", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
