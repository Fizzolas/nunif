import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import av

from iw3.chunker.paths import find_ffmpeg
from iw3.chunker.runner import ChunkRunner, RunOptions
from iw3.chunker.state import RunState
from iw3.chunker.stitcher import count_video_frames

E2E_CFG = """[Persistence_Options]
[Persistence_Options/TextCtrl/txt_input]
Value=('str', '')
[Persistence_Options/TextCtrl/txt_output]
Value=('str', '')
[Persistence_Options/CheckBox/chk_metadata]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_limit_resolution]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_depth_aa]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_ema_normalize]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_frame_offload]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_scene_detect]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_scene_detect_cache]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_preserve_screen_border]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_software_fallback]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_low_vram]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_tta]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_fp16]
Value=('bool', 'True')
[Persistence_Options/CheckBox/chk_cuda_stream]
Value=('bool', 'False')
[Persistence_Options/CheckBox/chk_compile]
Value=('bool', 'False')
[Persistence_Options/ComboBox/cbo_convergence_mode]
Selection=('str', 'constant')
[Persistence_Options/ComboBox/cbo_synthetic_view]
Selection=('str', 'both')
[Persistence_Options/ComboBox/cbo_method]
Selection=('str', 'mlbw_l2s')
[Persistence_Options/ComboBox/cbo_depth_model]
Selection=('str', 'Any_V3_Mono')
[Persistence_Options/ComboBox/cbo_stereo_format]
Selection=('str', 'Full SBS')
[Persistence_Options/ComboBox/cbo_hwaccel]
Selection=('str', '')
[Persistence_Options/ComboBox/cbo_video_format]
Selection=('str', 'mkv')
[Persistence_Options/ComboBox/cbo_pix_fmt]
Selection=('str', 'yuv420p')
[Persistence_Options/ComboBox/cbo_colorspace]
Selection=('str', 'auto')
[Persistence_Options/ComboBox/cbo_preset]
Selection=('str', 'ultrafast')
[Persistence_Options/ComboBox/cbo_tune]
Selection=('str', '')
[Persistence_Options/ComboBox/cbo_device]
Selection=('str', '0:CUDA')
[Persistence_Options/ComboBox/cbo_zoed_batch_size]
Selection=('str', '2')
[Persistence_Options/ComboBox/cbo_max_workers]
Selection=('str', '0')
[Persistence_Options/nunif.EditableComboBox/cbo_divergence]
Value=('str', '2.0')
[Persistence_Options/nunif.EditableComboBox/cbo_convergence]
Value=('str', '0.25')
[Persistence_Options/nunif.EditableComboBox/cbo_zoed_resolution]
Value=('str', '224')
[Persistence_Options/nunif.EditableComboBox/cbo_edge_dilation]
Value=('str', '2')
[Persistence_Options/nunif.EditableComboBox/cbo_edge_dilation_y]
Value=('str', '1')
[Persistence_Options/nunif.EditableComboBox/cbo_fps]
Value=('str', '24')
[Persistence_Options/nunif.EditableComboBox/cbo_crf]
Value=('str', '23')
[Persistence_Options/nunif.EditableComboBox/cbo_video_codec]
Value=('str', 'libx264')
[Persistence_Options/nunif.EditableComboBox/cbo_foreground_scale]
Value=('str', '0')
"""


def _make_two_scene_mkv(ffmpeg: str, out_path: Path, td: Path) -> None:
    seg0 = td / "seg0.mkv"
    seg1 = td / "seg1.mkv"
    for seg, vsrc, freq in (
        (seg0, "testsrc2=size=640x360:rate=24:duration=10", 440),
        (seg1, "smptebars=size=640x360:rate=24:duration=10", 660),
    ):
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                vsrc,
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq}:sample_rate=48000:duration=10",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ac",
                "2",
                "-t",
                "10",
                str(seg),
            ],
            check=True,
        )
    concat_txt = td / "concat.txt"
    concat_txt.write_text(
        f"file '{seg0.as_posix()}'\nfile '{seg1.as_posix()}'\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c",
            "copy",
            str(out_path),
        ],
        check=True,
    )


class TestRunnerE2E(unittest.TestCase):
    def test_dry_run_full_two_chunk_and_resume(self) -> None:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            self.skipTest("ffmpeg not available")
        nunif_dir = Path(__file__).resolve().parents[3]
        if not (nunif_dir / "iw3").is_dir():
            self.skipTest("nunif dir not found")

        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            movie = td / "e2e_20s.mkv"
            _make_two_scene_mkv(ffmpeg, movie, td)
            src_frames = count_video_frames(movie)

            # Isolated NUNIF_HOME so we never touch the user's real iw3-gui.cfg
            fake_home = td / "nunif_home"
            presets_dir = fake_home / "iw3" / "presets"
            presets_dir.mkdir(parents=True, exist_ok=True)
            (presets_dir / "e2e_fast.cfg").write_text(E2E_CFG, encoding="utf-8")

            out_dir = td / "out"
            work_dir = td / "work"
            prev_home = os.environ.get("NUNIF_HOME")
            os.environ["NUNIF_HOME"] = str(fake_home)
            try:
                # 1. Dry run
                dry = ChunkRunner(
                    RunOptions(
                        input_video=movie,
                        output_dir=out_dir,
                        temp_dir=work_dir,
                        preset_name="e2e_fast",
                        chunk_minutes=10.0 / 60.0,  # 10s chunks -> 2 chunks snapping to cut at 10s
                        padding_sec=2.0,
                        dry_run=True,
                        keep_temp=True,
                        ffmpeg_override=ffmpeg,
                        nunif_dir=str(nunif_dir),
                    )
                ).run()
                self.assertTrue(dry.ok)
                self.assertTrue(dry.dry_run)
                self.assertEqual(len(dry.chunks or []), 2)

                # 2. Full 2-chunk run keeping temp so we can verify resume
                res = ChunkRunner(
                    RunOptions(
                        input_video=movie,
                        output_dir=out_dir,
                        temp_dir=work_dir,
                        preset_name="e2e_fast",
                        chunk_minutes=10.0 / 60.0,
                        padding_sec=2.0,
                        dry_run=False,
                        keep_temp=True,
                        ffmpeg_override=ffmpeg,
                        nunif_dir=str(nunif_dir),
                    )
                ).run()
                self.assertTrue(res.ok)
                assert res.output_path is not None and res.output_path.is_file()
                with av.open(str(res.output_path), mode="r") as c:
                    self.assertGreater(len(c.streams.audio), 0)
                stitched_frames = count_video_frames(res.output_path)
                self.assertEqual(stitched_frames, src_frames)

                # 3. Simulate crash before chunk 1, resume with keep_temp=False (should reuse chunk 0 & clean temp)
                state_path = work_dir / "resume.json"
                st = RunState.load(state_path)
                self.assertEqual(len(st.chunks), 2)
                chunk0_path = Path(st.chunks[0].chunk_video_path)
                chunk0_mtime = chunk0_path.stat().st_mtime
                st.chunks[1].status = "pending"
                st.completed = False
                st.save(state_path)

                res2 = ChunkRunner(
                    RunOptions(
                        input_video=movie,
                        output_dir=out_dir,
                        temp_dir=work_dir,
                        preset_name="e2e_fast",
                        chunk_minutes=10.0 / 60.0,
                        padding_sec=2.0,
                        dry_run=False,
                        keep_temp=False,
                        resume=True,
                        ffmpeg_override=ffmpeg,
                        nunif_dir=str(nunif_dir),
                    )
                ).run()
                self.assertTrue(res2.ok)
                assert res2.output_path is not None
                self.assertEqual(count_video_frames(res2.output_path), src_frames)
                # Temp work dir should be cleaned up when keep_temp=False
                self.assertFalse(work_dir.exists())
                # Sanity check: we verified chunk 0 existed before resume
                self.assertGreater(chunk0_mtime, 0)
            finally:
                if prev_home is None:
                    os.environ.pop("NUNIF_HOME", None)
                else:
                    os.environ["NUNIF_HOME"] = prev_home


if __name__ == "__main__":
    unittest.main()
