import unittest
from fractions import Fraction

import av

from iw3.chunker.fps_patch import install_fps_filter_patch


class TestFPSPatch(unittest.TestCase):
    def test_mkv_24fps_unique_contiguous_pts(self) -> None:
        install_fps_filter_patch()
        from nunif.utils.video.video_filter.fps import FPSFilter

        tb = Fraction(1, 1000)
        ff = FPSFilter(Fraction(24, 1), tb, Fraction(24, 1))
        emitted: list[av.VideoFrame] = []

        # Simulate MKV 1ms-rounded 24fps timestamps starting at 21ms (same pattern that broke upstream)
        for i in range(120):
            f = av.VideoFrame(16, 16, "yuv420p")
            f.pts = int(round((i + 0.5) * 1000 / 24))
            f.duration = 42
            f.time_base = tb
            # Materialize via list() to verify distinct objects & distinct PTS on software frames
            emitted.extend(list(ff.update(f)))
        emitted.extend(list(ff.flush()))

        pts = [fr.pts for fr in emitted]
        self.assertEqual(len(pts), 120)
        self.assertEqual(len(set(pts)), 120, f"Duplicate PTS detected: {pts[:20]}")
        self.assertIsNotNone(pts[0])
        assert pts[0] is not None
        self.assertEqual(pts, list(range(pts[0], pts[0] + 120)))
        # Verify software frame objects are distinct when cloned
        ids = [id(fr) for fr in emitted]
        self.assertEqual(len(set(ids)), len(emitted))


if __name__ == "__main__":
    unittest.main()
