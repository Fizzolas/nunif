"""Runtime patch for nunif's FPSFilter in-place PTS mutation bug (zero edits to nunif/)."""

from __future__ import annotations

from fractions import Fraction
from typing import Iterator

import av

_PATCHED = False


def _clone_sw_video_frame(frame: av.VideoFrame) -> av.VideoFrame:
    """Create a distinct software av.VideoFrame with copied plane buffers and metadata."""
    cloned = av.VideoFrame(frame.width, frame.height, frame.format.name)
    for dst_plane, src_plane in zip(cloned.planes, frame.planes):
        dst_plane.update(bytes(src_plane))
    cloned.colorspace = frame.colorspace
    cloned.color_primaries = frame.color_primaries
    cloned.color_trc = frame.color_trc
    cloned.color_range = frame.color_range
    cloned.dts = frame.dts
    cloned.duration = frame.duration
    cloned.key_frame = frame.key_frame  # type: ignore[misc]
    cloned.pict_type = frame.pict_type
    cloned.time_base = frame.time_base
    cloned.pts = frame.pts
    return cloned


def _iter_stamped_frames(
    src_frame: av.VideoFrame,
    start_pts: int,
    nb_frames: int,
    output_time_base: Fraction,
) -> Iterator[av.VideoFrame]:
    """Yield nb_frames frames with distinct sequential PTS starting at start_pts."""
    is_cuda = src_frame.format is not None and src_frame.format.name == "cuda"
    for i in range(nb_frames):
        pts = start_pts + i
        if i == 0 or is_cuda:
            target = src_frame
        else:
            target = _clone_sw_video_frame(src_frame)
        target.pts = pts
        target.time_base = output_time_base
        yield target


def install_fps_filter_patch() -> None:
    """Idempotently patch FPSFilter.update/flush to stop mutating duplicate-frame PTS in place.

    On MKV files with 1/1000 timebase at 24fps, timestamp jitter causes FPSFilter to emit
    nb_frames=0 then nb_frames=2. Upstream calls _create_out_frame(self.last_frame, pts) twice
    on the same av.VideoFrame object, producing [pts=3, pts=3] instead of [pts=2, pts=3], which
    causes iw3 --export to overwrite PNG files and silently drop ~1/3 of frames.
    """
    global _PATCHED
    if _PATCHED:
        return

    from nunif.utils.video.video_filter.fps import FPSFilter

    def _patched_update(self: FPSFilter, frame: av.VideoFrame):
        assert frame.pts is not None
        time_seconds = frame.pts * self.input_time_base
        expected_total_out = int(time_seconds * self.target_fps + Fraction(1, 2))

        if self.frames_out is None:
            self.frames_out = expected_total_out

        prev_frame = self.last_frame
        self.last_frame = frame

        if prev_frame is not None:
            nb_frames = expected_total_out - self.frames_out
            if nb_frames > 0:
                start_pts = self.frames_out
                self.frames_out += nb_frames
                return _iter_stamped_frames(prev_frame, start_pts, nb_frames, self.output_time_base)
        return []

    def _patched_flush(self: FPSFilter):
        if self.last_frame is None:
            return []

        prev_frame = self.last_frame
        self.last_frame = None

        assert prev_frame.pts is not None
        duration = prev_frame.duration if prev_frame.duration else self.default_duration
        time_seconds = (prev_frame.pts + duration) * self.input_time_base
        expected_total_out = int(time_seconds * self.target_fps + Fraction(1, 2))

        if self.frames_out is not None:
            nb_frames = expected_total_out - self.frames_out
            if nb_frames > 0:
                start_pts = self.frames_out
                self.frames_out += nb_frames
                return _iter_stamped_frames(prev_frame, start_pts, nb_frames, self.output_time_base)
        return []

    FPSFilter.update = _patched_update  # type: ignore[method-assign]
    FPSFilter.flush = _patched_flush  # type: ignore[method-assign]
    _PATCHED = True
