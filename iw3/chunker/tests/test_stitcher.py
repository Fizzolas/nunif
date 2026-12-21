import tempfile
import unittest
from pathlib import Path

import av

from iw3.chunker.stitcher import count_video_frames


def _write_test_mkv(out_path: Path, num_frames: int) -> None:
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            frame = av.VideoFrame(64, 64, "yuv420p")
            frame.pts = i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


class TestStitcher(unittest.TestCase):
    def test_count_video_frames_matches_decode_mkv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mkv = Path(td) / "sample.mkv"
            _write_test_mkv(mkv, 30)

            with av.open(str(mkv), mode="r") as container:
                decoded_count = sum(1 for _ in container.decode(video=0))

            self.assertEqual(decoded_count, 30)
            self.assertEqual(count_video_frames(mkv), 30)
            self.assertEqual(count_video_frames(mkv, verify_first_frame=True), 30)

    def test_count_video_frames_single_frame_mkv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mkv = Path(td) / "single.mkv"
            _write_test_mkv(mkv, 1)

            self.assertEqual(count_video_frames(mkv, verify_first_frame=True), 1)


if __name__ == "__main__":
    unittest.main()
