import tempfile
import unittest
from pathlib import Path

import yaml

from iw3.chunker.trimmer import trim_exported_chunk


def _make_fake_export(export_dir: Path, pts_list: list[int], scene_pts: list[int]) -> None:
    (export_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (export_dir / "depth").mkdir(parents=True, exist_ok=True)
    for p in pts_list:
        (export_dir / "rgb" / f"{p:08d}.png").write_bytes(b"rgb" * 10)
        (export_dir / "depth" / f"{p:08d}.png").write_bytes(b"dep" * 10)
    (export_dir / "audio.m4a").write_bytes(b"audio")
    data = {
        "type": "video",
        "basename": "movie",
        "fps": 24,
        "rgb_dir": "rgb",
        "depth_dir": "depth",
        "audio_file": "audio.m4a",
        "user_data": {
            "scene_boundary": ",".join(f"{p:08d}" for p in scene_pts),
        },
    }
    (export_dir / "iw3_export.yml").write_text(yaml.dump(data, sort_keys=False), encoding="utf-8")


class TestTrimmer(unittest.TestCase):
    def test_trim_removes_padding_audio_and_filters_scene_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exp = Path(td) / "movie"
            _make_fake_export(exp, list(range(10, 30)), scene_pts=[12, 18, 22, 28])
            res = trim_exported_chunk(exp, keep_start_pts=15, keep_end_pts=24)

            self.assertEqual(res.kept_count, 10)
            self.assertEqual(res.trimmed_count, 10)
            self.assertEqual(res.first_pts, 15)
            self.assertEqual(res.last_pts, 24)
            self.assertEqual(res.gap_count, 0)
            self.assertFalse((exp / "audio.m4a").exists())

            rgb_pts = sorted(int(p.stem, 10) for p in (exp / "rgb").glob("*.png"))
            self.assertEqual(rgb_pts, list(range(15, 25)))

            yml = yaml.safe_load((exp / "iw3_export.yml").read_text(encoding="utf-8"))
            self.assertIsNone(yml.get("audio_file"))
            self.assertEqual(yml["user_data"]["scene_boundary"], "00000018,00000022")

    def test_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exp = Path(td) / "movie"
            _make_fake_export(exp, list(range(0, 5)), scene_pts=[])
            (exp / "depth" / "00000002.png").unlink()
            with self.assertRaises(ValueError):
                trim_exported_chunk(exp, None, None)

    def test_missing_leading_frame_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exp = Path(td) / "movie"
            _make_fake_export(exp, list(range(10, 20)), scene_pts=[])
            with self.assertRaises(ValueError):
                trim_exported_chunk(exp, keep_start_pts=5, keep_end_pts=15)


if __name__ == "__main__":
    unittest.main()
