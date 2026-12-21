import tempfile
import unittest
from pathlib import Path

from iw3.chunker.command_builder import (
    build_pass1_args,
    build_pass2_args,
    compute_final_output_path,
    validate_iw3_args,
)
from iw3.chunker.config_loader import load_iw3_settings
from iw3.chunker.tests.test_config_loader import SAMPLE_CFG


class TestCommandBuilder(unittest.TestCase):
    def test_flag_split_and_live_iw3_parser_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "test.cfg"
            cfg_path.write_text(SAMPLE_CFG, encoding="utf-8")
            settings = load_iw3_settings(cfg_path)

            p1 = build_pass1_args(
                settings,
                input_video=r"C:\Movies\film.mkv",
                export_output_root=Path(td) / "exp",
                start_time="00:10:00",
                end_time="00:20:00",
                scene_cache_file=Path(td) / "scene.json",
                extra_vf="crop=x=0:y=140:w=1920:h=800",
            )
            p2 = build_pass2_args(
                settings,
                export_yaml=Path(td) / "exp" / "film" / "iw3_export.yml",
                chunk_output_video=Path(td) / "chunk_0000.mkv",
            )

            # Pass 1 assertions
            self.assertIn("--export", p1)
            self.assertIn("--foreground-scale", p1)
            self.assertIn("--tta", p1)
            self.assertIn("--scene-cache-file", p1)
            self.assertNotIn("--convergence-mode", p1)
            self.assertNotIn("--edge-dilation", p1)
            self.assertNotIn("--method", p1)
            self.assertNotIn("--inpaint-model", p1)
            self.assertNotIn("--crf", p1)

            # Pass 2 assertions
            self.assertIn("--edge-dilation", p2)
            self.assertIn("--convergence-mode", p2)
            self.assertIn("--method", p2)
            self.assertIn("--inpaint-model", p2)
            self.assertIn("--crf", p2)
            self.assertNotIn("--export", p2)
            self.assertNotIn("--depth-model", p2)
            self.assertNotIn("--tta", p2)
            self.assertNotIn("--start-time", p2)
            self.assertNotIn("--hwaccel", p2)

            # Validate against live iw3 parser
            self.assertEqual(validate_iw3_args(p1), [])
            self.assertEqual(validate_iw3_args(p2), [])

            out_path = compute_final_output_path(settings, r"C:\Movies\film.mkv", td)
            self.assertTrue(out_path.name.endswith("_LRF_Full_SBS.mkv"))

    def test_non_inpaint_method_omits_inpaint_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "test.cfg"
            cfg_path.write_text(SAMPLE_CFG.replace("'monobw_inpaint'", "'mlbw_l2s'"), encoding="utf-8")
            settings = load_iw3_settings(cfg_path)
            p2 = build_pass2_args(settings, Path(td) / "iw3_export.yml", Path(td) / "out.mkv")
            self.assertNotIn("--inpaint-model", p2)
            self.assertNotIn("--inpaint-overlap-frames", p2)
            self.assertEqual(validate_iw3_args(p2), [])


if __name__ == "__main__":
    unittest.main()
