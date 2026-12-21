import tempfile
import unittest
from pathlib import Path

from iw3.chunker.config_loader import load_iw3_settings


def _write_cfg(tmpdir: Path, text: str, name: str = "test.cfg") -> Path:
    p = tmpdir / name
    p.write_text(text, encoding="utf-8")
    return p


SAMPLE_CFG = """[Persistence_Options]
[Persistence_Options/Window/iw3-gui]
x=('int', '10')
[Persistence_Options/TextCtrl/txt_input]
Value=('str', 'C:\\\\Movies\\\\film.mkv')
[Persistence_Options/TextCtrl/txt_output]
Value=('str', 'C:\\\\Out')
[Persistence_Options/CheckBox/chk_metadata]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_limit_resolution]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_depth_aa]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_ema_normalize]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_frame_offload]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_scene_detect]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_scene_detect_cache]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_preserve_screen_border]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_software_fallback]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_tune_fastdecode]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_tune_zerolatency]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_start_time]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_end_time]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_low_vram]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_tta]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_fp16]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_cuda_stream]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_compile]
Value=('bool', 'False')
[Persistence_Options/ComboBox/cbo_method]
Selection=('str', 'monobw_inpaint')
[Persistence_Options/ComboBox/cbo_inpaint_model]
Selection=('str', 'light_inpaint_v1')
[Persistence_Options/ComboBox/cbo_overlap_frames_pre]
Selection=('str', '3')
[Persistence_Options/ComboBox/cbo_overlap_frames_post]
Selection=('str', '3')
[Persistence_Options/ComboBox/cbo_depth_model]
Selection=('str', 'VDA_Stream_L')
[Persistence_Options/ComboBox/cbo_stereo_format]
Selection=('str', 'Full SBS')
[Persistence_Options/ComboBox/cbo_hwaccel]
Selection=('str', 'cuda')
[Persistence_Options/ComboBox/cbo_video_format]
Selection=('str', 'mkv')
[Persistence_Options/ComboBox/cbo_pix_fmt]
Selection=('str', 'yuv420p')
[Persistence_Options/ComboBox/cbo_colorspace]
Selection=('str', 'auto')
[Persistence_Options/ComboBox/cbo_preset]
Selection=('str', 'slow')
[Persistence_Options/ComboBox/cbo_tune]
Selection=('str', 'film')
[Persistence_Options/ComboBox/cbo_rotate]
Selection=('str', '左に90°回転 (半時計回り)')
[Persistence_Options/ComboBox/cbo_device]
Selection=('str', '0:NVIDIA GeForce RTX 4070 Laptop GPU')
[Persistence_Options/ComboBox/cbo_zoed_batch_size]
Selection=('str', '2')
[Persistence_Options/ComboBox/cbo_max_workers]
Selection=('str', '8')
[Persistence_Options/nunif.EditableComboBox/cbo_divergence]
Value=('str', '2.0')
[Persistence_Options/nunif.EditableComboBox/cbo_convergence]
Value=('str', '0.25')
[Persistence_Options/nunif.EditableComboBox/cbo_zoed_resolution]
Value=('str', '512')
[Persistence_Options/nunif.EditableComboBox/cbo_stereo_width]
Value=('str', '1920')
[Persistence_Options/nunif.EditableComboBox/cbo_edge_dilation]
Value=('str', '2')
[Persistence_Options/nunif.EditableComboBox/cbo_edge_dilation_y]
Value=('str', '1')
[Persistence_Options/nunif.EditableComboBox/cbo_fps]
Value=('str', '24')
[Persistence_Options/nunif.EditableComboBox/cbo_crf]
Value=('str', '20')
[Persistence_Options/nunif.EditableComboBox/cbo_video_codec]
Value=('str', 'libx264')
[Persistence_Options/nunif.EditableComboBox/cbo_foreground_scale]
Value=('str', '1')
[Persistence_Options/CheckBox/chk_some_future_option]
Value=('bool', 'True')
"""


class TestConfigLoader(unittest.TestCase):
    def test_parses_sample_and_warns_unknown_and_start_time(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _write_cfg(Path(td), SAMPLE_CFG)
            s = load_iw3_settings(cfg)
            self.assertEqual(s.errors, [])
            self.assertIn("chk_some_future_option", s.unknown_keys)
            self.assertTrue(any("Start Time" in w for w in s.warnings))
            self.assertEqual(s.depth_stage.depth_model, "VDA_Stream_L")
            self.assertEqual(s.depth_stage.resolution, 512)
            self.assertEqual(s.depth_stage.foreground_scale, 1.0)
            self.assertEqual(s.depth_stage.rotate, "left")
            self.assertEqual(s.depth_stage.gpu, [0])
            self.assertEqual(s.stereo_stage.method, "monobw_inpaint")
            self.assertEqual(s.stereo_stage.inpaint_overlap_frames, [3, 3])
            self.assertEqual(s.stereo_stage.edge_dilation, [2, 1])
            self.assertEqual(s.stereo_stage.tune, ["film"])
            self.assertEqual(s.io_defaults.input_path, r"C:\Movies\film.mkv")

    def test_export_stereo_format_is_blocking_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            text = SAMPLE_CFG.replace("'Full SBS'", "'Export'")
            cfg = _write_cfg(Path(td), text)
            s = load_iw3_settings(cfg)
            self.assertTrue(any("Export" in e for e in s.errors))

    def test_libx265_strips_film_tune_and_warns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            text = SAMPLE_CFG.replace("'libx264'", "'libx265'")
            cfg = _write_cfg(Path(td), text)
            s = load_iw3_settings(cfg)
            self.assertEqual(s.stereo_stage.tune, [])
            self.assertTrue(any("libx265" in w for w in s.warnings))

    def test_avi_disables_crf_preset_tune(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            text = SAMPLE_CFG.replace("'mkv'", "'avi'").replace("'libx264'", "'utvideo'")
            cfg = _write_cfg(Path(td), text)
            s = load_iw3_settings(cfg)
            self.assertIsNone(s.stereo_stage.crf)
            self.assertIsNone(s.stereo_stage.preset)
            self.assertEqual(s.stereo_stage.tune, [])

    def test_missing_core_keys_warns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _write_cfg(
                Path(td),
                (
                    "[Persistence_Options]\n"
                    "[Persistence_Options/ComboBox/cbo_stereo_format]\n"
                    "Selection=('str', 'Full SBS')\n"
                ),
            )
            s = load_iw3_settings(cfg)
            self.assertTrue(len(s.missing_keys) > 0)
            self.assertTrue(any("Missing expected" in w for w in s.warnings))


if __name__ == "__main__":
    unittest.main()
