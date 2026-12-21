"""Load and validate iw3 GUI persistence files (iw3-gui.cfg and presets/*.cfg)."""

from __future__ import annotations

import ast
import configparser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Every control name persisted by iw3/gui.py, VideoEncodingBox, VideoDecodingBox, and IOPathPanel.
KNOWN_CFG_KEYS: frozenset[str] = frozenset(
    {
        # IOPathPanel
        "txt_input",
        "txt_output",
        # File options panel
        "chk_resume",
        "chk_recursive",
        "chk_skip_erro",  # upstream typo in iw3/gui.py
        "chk_exif_transpose",
        "chk_metadata",
        "cbo_image_format",
        # Stereo generation panel
        "cbo_divergence",
        "cbo_convergence_mode",
        "cbo_convergence",
        "sld_ipd_offset",
        "cbo_synthetic_view",
        "cbo_method",
        "cbo_inpaint_model",
        "cbo_overlap_frames_pre",
        "cbo_overlap_frames_post",
        "cbo_mask_inner_dilation",
        "cbo_mask_outer_dilation",
        "cbo_inpaint_max_width",
        "cbo_stereo_width",
        "cbo_depth_model",
        "cbo_zoed_resolution",
        "chk_limit_resolution",
        "cbo_foreground_scale",
        "chk_depth_aa",
        "cbo_edge_dilation",
        "cbo_edge_dilation_y",
        "chk_ema_normalize",
        "cbo_ema_decay",
        "cbo_ema_buffer",
        "chk_frame_offload",
        "chk_scene_detect",
        "chk_scene_detect_cache",
        "chk_preserve_screen_border",
        "cbo_stereo_format",
        "cbo_anaglyph_method",
        "chk_export_depth_only",
        "chk_export_depth_fit",
        # VideoDecodingBox
        "cbo_hwaccel",
        "chk_software_fallback",
        # VideoEncodingBox
        "cbo_fps",
        "cbo_video_format",
        "cbo_video_codec",
        "cbo_pix_fmt",
        "cbo_colorspace",
        "cbo_crf",
        "cbo_bitrate",
        "cbo_profile_level",
        "cbo_preset",
        "cbo_tune",
        "chk_tune_fastdecode",
        "chk_tune_zerolatency",
        # Video filter panel
        "chk_start_time",
        "txt_start_time",
        "chk_end_time",
        "txt_end_time",
        "cbo_deinterlace",
        "txt_vf",
        "cbo_rotate",
        "cbo_pad_mode",
        "cbo_pad",
        "cbo_max_output_size",
        "chk_keep_aspect_ratio",
        "cbo_autocrop",
        "txt_autocrop_test",
        # Processor panel
        "cbo_device",
        "cbo_zoed_batch_size",
        "cbo_max_workers",
        "chk_low_vram",
        "chk_tta",
        "chk_fp16",
        "chk_cuda_stream",
        "chk_compile",
        # Preset & language bar
        "cbo_app_preset",
        "cbo_language",
    }
)

EXPECTED_CORE_KEYS: frozenset[str] = frozenset(
    {
        "cbo_depth_model",
        "cbo_method",
        "cbo_stereo_format",
        "cbo_divergence",
        "cbo_convergence",
        "cbo_video_format",
        "cbo_video_codec",
        "cbo_fps",
        "cbo_crf",
        "cbo_preset",
    }
)

INPAINT_METHODS: frozenset[str] = frozenset({"forward_inpaint", "mlbw_l2_inpaint", "monobw_inpaint"})

PRESERVE_BORDER_METHODS: frozenset[str] = frozenset(
    {
        "row_flow_v2",
        "row_flow_v3",
        "row_flow_v3_sym",
        "mlbw_l2",
        "mlbw_l2s",
        "mlbw_l4",
        "mlbw_l2_inpaint",
        "monobw",
        "monobw_inpaint",
    }
)

STEREO_FORMAT_FLAGS: dict[str, str | None] = {
    "Full SBS": None,
    "Half SBS": "--half-sbs",
    "Full TB": "--tb",
    "Half TB": "--half-tb",
    "VR90": "--vr180",
    "Cross Eyed": "--cross-eyed",
    "RGB-D": "--rgbd",
    "Half RGB-D": "--half-rgbd",
    "Anaglyph": "--anaglyph",
}

TUNE_LIBX264: frozenset[str] = frozenset({"film", "animation", "grain", "stillimage", "psnr"})
TUNE_LIBX265: frozenset[str] = frozenset({"grain", "animation", "psnr", "fastdecode", "zerolatency"})
TUNE_NVENC: frozenset[str] = frozenset({"hq", "ll", "ull"})

PRESET_LIBX264: list[str] = [
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
    "placebo",
]
PRESET_NVENC: list[str] = ["fast", "medium", "slow", "p1", "p2", "p3", "p4", "p5", "p6", "p7"]
PRESET_QSV: list[str] = ["veryfast", "fast", "medium", "slow", "veryslow"]
PRESET_VP9: list[str] = ["fast", "medium", "slow"]
PRESET_AMF: list[str] = ["speed", "balanced", "quality", "high_quality"]
PRESET_VAAPI: list[str] = ["veryfast", "fast", "medium", "slow", "veryslow"]

LEVEL_LIBX264: frozenset[str] = frozenset({"3.0", "3.1", "3.2", "4.0", "4.1", "4.2", "5.0", "5.1", "5.2", "6.0", "6.2"})
LEVEL_LIBX265: frozenset[str] = frozenset({"3.0", "3.1", "4.0", "4.1", "5.0", "5.1", "5.2", "6.0", "6.1", "6.2", "8.5"})

HIGH_BIT_PIX_FMTS: frozenset[str] = frozenset({"yuv420p10le", "gbrp10le", "gbrp16le", "gbrap10le", "gbrap16le"})
HDR_COLORSPACES: frozenset[str] = frozenset({"bt2020-tv", "bt2020-pq-tv"})


@dataclass
class DepthStageSettings:
    depth_model: str = "Any_V3_Mono"
    resolution: int | None = None
    limit_resolution: bool = False
    foreground_scale: float = 0.0
    depth_aa: bool = False
    tta: bool = False
    ema_normalize: bool = False
    ema_decay: float = 0.9
    ema_buffer: int = 30
    scene_detect: bool = False
    scene_detect_cache: bool = True
    frame_offload: bool = True
    low_vram: bool = False
    cuda_stream: bool = False
    hwaccel: str | None = None
    software_fallback: bool = True
    deinterlace: str = ""
    vf: str = ""
    rotate: str | None = None  # "left", "right", or None
    autocrop: str | None = None
    max_fps: float = 30.0
    max_output_height: int | None = None
    pix_fmt: str = "yuv420p"
    colorspace: str = "auto"
    gpu: list[int] = field(default_factory=lambda: [0])
    batch_size: int = 2
    max_workers: int = 0
    fp16: bool = True
    compile: bool = False
    resolution_change_supported: bool = True
    limit_resolution_supported: bool = True
    depth_aa_supported: bool = False


@dataclass
class StereoEncodeSettings:
    stereo_format: str = "Full SBS"
    anaglyph_method: str | None = None
    method: str = "mlbw_l2s"
    divergence: float = 2.0
    convergence: float = 0.25
    convergence_mode: str = "constant"
    ipd_offset: float = 0.0
    synthetic_view: str = "both"
    preserve_screen_border: bool = False
    edge_dilation: list[int] = field(default_factory=lambda: [2, 1])
    stereo_width: int | None = None
    inpaint_model: str | None = None
    inpaint_overlap_frames: list[int] | None = None
    mask_inner_dilation: int = 0
    mask_outer_dilation: int = 0
    inpaint_max_width: int | None = None
    pad_mode: str = "tblr"
    pad: float | None = None
    max_output_width: int | None = None
    max_output_height: int | None = None
    keep_aspect_ratio: bool = False
    video_format: str = "mp4"
    video_codec: str = "libx264"
    pix_fmt: str = "yuv420p"
    colorspace: str = "auto"
    crf: int | None = 20
    video_bitrate: str | None = None
    profile_level: str | None = None
    preset: str | None = "medium"
    tune: list[str] = field(default_factory=list)
    gpu: list[int] = field(default_factory=lambda: [0])
    batch_size: int = 2
    max_workers: int = 0
    fp16: bool = True
    compile: bool = False


@dataclass
class IODefaults:
    input_path: str = ""
    output_path: str = ""
    metadata_filename: bool = False


@dataclass
class ParsedIW3Settings:
    source_path: Path
    preset_name: str | None
    depth_stage: DepthStageSettings
    stereo_stage: StereoEncodeSettings
    io_defaults: IODefaults
    raw_values: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    unknown_keys: list[str] = field(default_factory=list)
    missing_keys: list[str] = field(default_factory=list)


def _decode_persisted_value(raw_entry: str) -> Any:
    parsed = ast.literal_eval(raw_entry)
    if isinstance(parsed, tuple) and len(parsed) == 2:
        type_name, val_str = parsed
        if type_name == "bool":
            return str(val_str).strip().lower() == "true"
        if type_name == "int":
            return int(val_str)
        if type_name == "float":
            return float(val_str)
        if type_name == "str":
            # wx persistence sometimes double-escapes backslashes in raw strings
            return str(val_str).replace("\\\\", "\\")
        return val_str
    return parsed


def parse_persistence_cfg(cfg_path: Path) -> dict[str, Any]:
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Settings file not found: {cfg_path}")

    parser = configparser.RawConfigParser(interpolation=None)
    parser.optionxform = str  # type: ignore[assignment]
    with open(cfg_path, "r", encoding="utf-8-sig") as f:
        parser.read_file(f)

    values: dict[str, Any] = {}
    for section in parser.sections():
        parts = section.split("/")
        if len(parts) < 3 or parts[0] != "Persistence_Options":
            continue
        widget_kind = parts[1]
        if widget_kind == "Window":
            continue
        control_name = parts[-1]
        raw_entry: str | None = None
        if parser.has_option(section, "Value"):
            raw_entry = parser.get(section, "Value")
        elif parser.has_option(section, "Selection"):
            raw_entry = parser.get(section, "Selection")
        if raw_entry is None:
            continue
        try:
            values[control_name] = _decode_persisted_value(raw_entry)
        except Exception:
            values[control_name] = raw_entry
    return values


def _build_localized_lookup() -> tuple[set[str], set[str], set[str]]:
    left_labels = {"Left 90 (counterclockwise)"}
    right_labels = {"Right 90 (clockwise)"}
    all_cuda_labels = {"All CUDA Device"}
    try:
        from iw3.locales import LOCALES

        for loc in LOCALES.values():
            if not isinstance(loc, dict):
                continue
            lv = loc.get("Left 90 (counterclockwise)")
            if lv:
                left_labels.add(str(lv))
            rv = loc.get("Right 90 (clockwise)")
            if rv:
                right_labels.add(str(rv))
            cv = loc.get("All CUDA Device")
            if cv:
                all_cuda_labels.add(str(cv))
    except Exception:
        pass
    return left_labels, right_labels, all_cuda_labels


def _parse_bool(values: dict[str, Any], key: str, default: bool) -> bool:
    if key not in values:
        return default
    v = values[key]
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"true", "1", "yes"}


def _parse_str(values: dict[str, Any], key: str, default: str = "") -> str:
    if key not in values or values[key] is None:
        return default
    return str(values[key])


def _parse_int(
    values: dict[str, Any],
    key: str,
    default: int,
    warnings: list[str],
) -> int:
    if key not in values or str(values[key]).strip() == "":
        return default
    try:
        return int(float(str(values[key]).strip()))
    except (ValueError, TypeError):
        warnings.append(f"Invalid integer for {key}={values[key]!r}; using default {default}.")
        return default


def _parse_optional_int(
    values: dict[str, Any],
    key: str,
    ignore_tokens: set[str],
    warnings: list[str],
) -> int | None:
    if key not in values:
        return None
    raw = str(values[key]).strip()
    if raw == "" or raw in ignore_tokens:
        return None
    try:
        return int(float(raw))
    except (ValueError, TypeError):
        warnings.append(f"Invalid integer for {key}={values[key]!r}; ignoring.")
        return None


def _parse_float(
    values: dict[str, Any],
    key: str,
    default: float,
    warnings: list[str],
) -> float:
    if key not in values or str(values[key]).strip() == "":
        return default
    try:
        return float(str(values[key]).strip())
    except (ValueError, TypeError):
        warnings.append(f"Invalid number for {key}={values[key]!r}; using default {default}.")
        return default


def _parse_optional_float(
    values: dict[str, Any],
    key: str,
    warnings: list[str],
) -> float | None:
    if key not in values:
        return None
    raw = str(values[key]).strip()
    if raw == "":
        return None
    try:
        return float(raw)
    except (ValueError, TypeError):
        warnings.append(f"Invalid number for {key}={values[key]!r}; ignoring.")
        return None


def _parse_device(
    raw_device: str,
    all_cuda_labels: set[str],
    warnings: list[str],
) -> list[int]:
    val = raw_device.strip()
    if not val:
        return _default_gpu_ids()
    if val.upper() == "CPU":
        return [-1]
    if val.upper() == "MPS":
        return [0]
    if val in all_cuda_labels:
        count = _cuda_device_count()
        if count > 0:
            return list(range(count))
        warnings.append("GUI selects All CUDA Device, but CUDA is unavailable; falling back to CPU.")
        return [-1]
    if ":" in val:
        prefix = val.split(":", 1)[0].strip()
        try:
            idx = int(prefix)
            return [idx]
        except ValueError:
            pass
    warnings.append(f"Unrecognized device string {val!r}; using default device.")
    return _default_gpu_ids()


def _cuda_device_count() -> int:
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.device_count())
    except Exception:
        pass
    return 0


def _default_gpu_ids() -> list[int]:
    if _cuda_device_count() > 0:
        return [0]
    return [-1]


def _query_depth_model_caps(depth_model: str) -> tuple[bool, bool, bool]:
    try:
        from iw3.depth_model_factory import (
            is_depth_aa_supported,
            is_limit_resolution_supported,
            is_resolution_change_supported,
        )

        return (
            bool(is_resolution_change_supported(depth_model)),
            bool(is_limit_resolution_supported(depth_model)),
            bool(is_depth_aa_supported(depth_model)),
        )
    except Exception:
        return True, True, False


def _filter_codec_options(
    video_format: str,
    video_codec: str,
    raw_crf: int,
    raw_bitrate: str,
    raw_profile_level: str,
    raw_preset: str,
    raw_tune: str,
    tune_fastdecode: bool,
    tune_zerolatency: bool,
    warnings: list[str],
) -> tuple[int | None, str | None, str | None, str | None, list[str]]:
    # Mirror nunif/gui/video_encoding_box.py enable/disable and codec compatibility rules.
    if video_format == "avi" or video_codec in {"ffv1", "utvideo"}:
        return None, None, None, None, []

    if video_codec == "libopenh264":
        return None, (raw_bitrate or "8M"), None, (raw_preset or "medium"), []

    crf: int | None = raw_crf
    bitrate: str | None = None
    profile_level: str | None = None if (not raw_profile_level or raw_profile_level == "auto") else raw_profile_level
    preset: str | None = raw_preset or "medium"
    tune: list[str] = []

    if video_codec == "libvpx-vp9":
        profile_level = None
        if preset not in PRESET_VP9:
            preset = "medium"
        return crf, bitrate, profile_level, preset, []

    if video_codec == "libx264":
        if preset not in PRESET_LIBX264:
            preset = "medium"
        if profile_level is not None and profile_level not in LEVEL_LIBX264:
            warnings.append(f"Profile level {profile_level!r} not valid for libx264; ignoring.")
            profile_level = None
        candidates: list[str] = []
        if raw_tune and raw_tune in TUNE_LIBX264:
            candidates.append(raw_tune)
        elif raw_tune:
            warnings.append(f"Tune {raw_tune!r} is not supported by libx264; ignoring.")
        if tune_fastdecode:
            candidates.append("fastdecode")
        if tune_zerolatency:
            candidates.append("zerolatency")
        tune = list(dict.fromkeys(candidates))
    elif video_codec == "libx265":
        if preset not in PRESET_LIBX264:
            preset = "medium"
        if profile_level is not None and profile_level not in LEVEL_LIBX265:
            warnings.append(f"Profile level {profile_level!r} not valid for libx265; ignoring.")
            profile_level = None
        if raw_tune in TUNE_LIBX265:
            tune = [raw_tune]
        elif raw_tune:
            warnings.append(f"Tune {raw_tune!r} is not supported by libx265; ignoring.")
        if tune_fastdecode or tune_zerolatency:
            warnings.append("fastdecode/zerolatency checkboxes are ignored for libx265 unless set as main tune.")
    elif video_codec in {"h264_nvenc", "hevc_nvenc"}:
        if preset not in PRESET_NVENC:
            preset = "medium"
        allowed_levels = LEVEL_LIBX264 if video_codec == "h264_nvenc" else LEVEL_LIBX265
        if profile_level is not None and profile_level not in allowed_levels:
            profile_level = None
        if raw_tune in TUNE_NVENC:
            tune = [raw_tune]
    elif video_codec in {"h264_qsv", "hevc_qsv"}:
        if preset not in PRESET_QSV:
            preset = "medium"
        profile_level = None
        tune = []
    elif video_codec in {"h264_amf", "hevc_amf", "av1_amf"}:
        if preset not in PRESET_AMF:
            preset = "balanced"
        allowed_levels = LEVEL_LIBX264 if video_codec == "h264_amf" else LEVEL_LIBX265
        if profile_level is not None and profile_level not in allowed_levels:
            profile_level = None
        tune = []
    elif video_codec in {"h264_vaapi", "hevc_vaapi", "av1_vaapi"}:
        if preset not in PRESET_VAAPI:
            preset = "medium"
        allowed_levels = LEVEL_LIBX264 if video_codec == "h264_vaapi" else LEVEL_LIBX265
        if profile_level is not None and profile_level not in allowed_levels:
            profile_level = None
        tune = []

    return crf, bitrate, profile_level, preset, tune


def load_iw3_settings(cfg_path: Path, preset_name: str | None = None) -> ParsedIW3Settings:
    values = parse_persistence_cfg(cfg_path)
    warnings: list[str] = []
    errors: list[str] = []

    unknown_keys = sorted(k for k in values.keys() if k not in KNOWN_CFG_KEYS)
    missing_keys = sorted(k for k in EXPECTED_CORE_KEYS if k not in values)
    if unknown_keys:
        warnings.append(f"Unrecognized settings keys (nunif version may have changed): {', '.join(unknown_keys)}")
    if missing_keys:
        warnings.append(f"Missing expected settings keys (using defaults): {', '.join(missing_keys)}")

    left_labels, right_labels, all_cuda_labels = _build_localized_lookup()

    # Validate stereo format
    stereo_format = _parse_str(values, "cbo_stereo_format", "Full SBS").strip()
    if stereo_format in {"Export", "Export disparity"}:
        errors.append(
            f"Stereo Format is currently '{stereo_format}' in {cfg_path.name}. "
            "Switch it to an output 3D format (e.g. Full SBS) in the iw3 GUI; "
            "iw3-chunker handles Export mode automatically for Pass 1."
        )
    elif stereo_format not in STEREO_FORMAT_FLAGS:
        errors.append(f"Unsupported Stereo Format {stereo_format!r} in {cfg_path.name}.")

    anaglyph_method = (
        _parse_str(values, "cbo_anaglyph_method", "dubois").strip() if stereo_format == "Anaglyph" else None
    )

    if _parse_bool(values, "chk_start_time", False) or _parse_bool(values, "chk_end_time", False):
        warnings.append(
            "GUI Start Time / End Time checkboxes are ignored because iw3-chunker manages chunk time ranges."
        )

    # Processor / device
    gpu = _parse_device(_parse_str(values, "cbo_device", ""), all_cuda_labels, warnings)
    batch_size = max(1, _parse_int(values, "cbo_zoed_batch_size", 2, warnings))
    max_workers = max(0, _parse_int(values, "cbo_max_workers", 0, warnings))
    low_vram = _parse_bool(values, "chk_low_vram", False)
    tta = _parse_bool(values, "chk_tta", False)
    fp16 = _parse_bool(values, "chk_fp16", True)
    cuda_stream = _parse_bool(values, "chk_cuda_stream", False)
    compile_enabled = _parse_bool(values, "chk_compile", False)
    if gpu == [-1]:
        compile_enabled = False
    if len(gpu) > 1:
        compile_enabled = False

    # Depth settings
    depth_model = _parse_str(values, "cbo_depth_model", "Any_V3_Mono").strip()
    res_supported, limit_supported, aa_supported = _query_depth_model_caps(depth_model)
    resolution = _parse_optional_int(values, "cbo_zoed_resolution", {"Default"}, warnings) if res_supported else None
    limit_resolution = _parse_bool(values, "chk_limit_resolution", False) if limit_supported else False
    foreground_scale = _parse_float(values, "cbo_foreground_scale", 0.0, warnings)
    depth_aa = _parse_bool(values, "chk_depth_aa", False) if aa_supported else False
    ema_normalize = _parse_bool(values, "chk_ema_normalize", False)
    ema_decay = _parse_float(values, "cbo_ema_decay", 0.9, warnings)
    ema_buffer = max(1, _parse_int(values, "cbo_ema_buffer", 30, warnings))
    scene_detect = _parse_bool(values, "chk_scene_detect", False)
    scene_detect_cache = _parse_bool(values, "chk_scene_detect_cache", True)
    frame_offload = _parse_bool(values, "chk_frame_offload", True)

    # Video decoding
    hwaccel_raw = _parse_str(values, "cbo_hwaccel", "").strip()
    hwaccel = hwaccel_raw if hwaccel_raw else None
    software_fallback = _parse_bool(values, "chk_software_fallback", True)

    # Video filters & geometry
    deinterlace = _parse_str(values, "cbo_deinterlace", "").strip()
    user_vf = _parse_str(values, "txt_vf", "").strip()
    vf_parts = [p for p in (deinterlace, user_vf) if p]
    vf = ",".join(vf_parts)

    rotate_raw = _parse_str(values, "cbo_rotate", "").strip()
    if rotate_raw in left_labels or rotate_raw == "left":
        rotate: str | None = "left"
    elif rotate_raw in right_labels or rotate_raw == "right":
        rotate = "right"
    else:
        rotate = None

    autocrop_raw = _parse_str(values, "cbo_autocrop", "").strip().upper()
    autocrop = autocrop_raw if autocrop_raw else None

    pad_mode_raw = _parse_str(values, "cbo_pad_mode", "").strip()
    pad_mode = pad_mode_raw if pad_mode_raw else "tblr"
    pad = None if ":" in pad_mode else _parse_optional_float(values, "cbo_pad", warnings)

    max_output_width: int | None = None
    max_output_height: int | None = None
    max_out_raw = _parse_str(values, "cbo_max_output_size", "").strip()
    if max_out_raw and "x" in max_out_raw.lower():
        parts = max_out_raw.lower().split("x", 1)
        try:
            max_output_width = int(parts[0].strip())
            max_output_height = int(parts[1].strip())
        except ValueError:
            warnings.append(f"Invalid Output Size Limit {max_out_raw!r}; ignoring.")
    keep_aspect_ratio = _parse_bool(values, "chk_keep_aspect_ratio", False)

    # Video encoding
    max_fps = max(0.25, _parse_float(values, "cbo_fps", 30.0, warnings))
    video_format = _parse_str(values, "cbo_video_format", "mp4").strip() or "mp4"
    video_codec = _parse_str(values, "cbo_video_codec", "libx264").strip() or "libx264"
    pix_fmt = _parse_str(values, "cbo_pix_fmt", "yuv420p").strip() or "yuv420p"
    colorspace = _parse_str(values, "cbo_colorspace", "auto").strip() or "auto"
    raw_crf = _parse_int(values, "cbo_crf", 20, warnings)
    raw_bitrate = _parse_str(values, "cbo_bitrate", "8M").strip()
    raw_level = _parse_str(values, "cbo_profile_level", "auto").strip()
    raw_preset = _parse_str(values, "cbo_preset", "medium").strip()
    raw_tune = _parse_str(values, "cbo_tune", "").strip()
    tune_fastdecode = _parse_bool(values, "chk_tune_fastdecode", False)
    tune_zerolatency = _parse_bool(values, "chk_tune_zerolatency", False)

    crf, video_bitrate, profile_level, preset, tune = _filter_codec_options(
        video_format=video_format,
        video_codec=video_codec,
        raw_crf=raw_crf,
        raw_bitrate=raw_bitrate,
        raw_profile_level=raw_level,
        raw_preset=raw_preset,
        raw_tune=raw_tune,
        tune_fastdecode=tune_fastdecode,
        tune_zerolatency=tune_zerolatency,
        warnings=warnings,
    )

    if pix_fmt in HIGH_BIT_PIX_FMTS:
        warnings.append(
            f"Pixel format '{pix_fmt}' is >8-bit: iw3 --export saves 8-bit RGB PNG frames, "
            "so precision above 8-bit will not be preserved in two-pass mode."
        )
    if colorspace in HDR_COLORSPACES:
        warnings.append(
            f"Colorspace '{colorspace}' is HDR: iw3 --export writes 8-bit RGB PNGs and does not "
            "carry HDR10 mastering metadata into Pass 2."
        )
    if ema_normalize and max_fps < 15:
        warnings.append(
            f"Flicker Reduction (EMA) is enabled in GUI, but iw3 disables it when Max FPS ({max_fps}) < 15."
        )

    # Stereo / Inpaint settings
    method = _parse_str(values, "cbo_method", "mlbw_l2s").strip()
    divergence = _parse_float(values, "cbo_divergence", 2.0, warnings)
    convergence = _parse_float(values, "cbo_convergence", 0.25, warnings)
    convergence_mode = _parse_str(values, "cbo_convergence_mode", "constant").strip() or "constant"
    ipd_offset = _parse_float(values, "sld_ipd_offset", 0.0, warnings)
    synthetic_view = _parse_str(values, "cbo_synthetic_view", "both").strip() or "both"
    preserve_screen_border = (
        _parse_bool(values, "chk_preserve_screen_border", False) and method in PRESERVE_BORDER_METHODS
    )
    stereo_width = _parse_optional_int(values, "cbo_stereo_width", {"Default"}, warnings)

    ed_x = max(0, _parse_int(values, "cbo_edge_dilation", 2, warnings))
    ed_y = _parse_optional_int(values, "cbo_edge_dilation_y", set(), warnings)
    edge_dilation = [ed_x, max(0, ed_y)] if ed_y is not None else [ed_x]

    if method in INPAINT_METHODS:
        inpaint_model: str | None = _parse_str(values, "cbo_inpaint_model", "").strip() or None
        ov_pre = max(0, _parse_int(values, "cbo_overlap_frames_pre", 3, warnings))
        ov_post = max(0, _parse_int(values, "cbo_overlap_frames_post", 3, warnings))
        inpaint_overlap_frames: list[int] | None = [ov_pre, ov_post]
        mask_inner_dilation = max(0, _parse_int(values, "cbo_mask_inner_dilation", 0, warnings))
        mask_outer_dilation = max(0, _parse_int(values, "cbo_mask_outer_dilation", 0, warnings))
        inpaint_max_width = _parse_optional_int(values, "cbo_inpaint_max_width", set(), warnings)
    else:
        inpaint_model = None
        inpaint_overlap_frames = None
        mask_inner_dilation = 0
        mask_outer_dilation = 0
        inpaint_max_width = None

    depth_stage = DepthStageSettings(
        depth_model=depth_model,
        resolution=resolution,
        limit_resolution=limit_resolution,
        foreground_scale=foreground_scale,
        depth_aa=depth_aa,
        tta=tta,
        ema_normalize=ema_normalize,
        ema_decay=ema_decay,
        ema_buffer=ema_buffer,
        scene_detect=scene_detect,
        scene_detect_cache=scene_detect_cache,
        frame_offload=frame_offload,
        low_vram=low_vram,
        cuda_stream=cuda_stream,
        hwaccel=hwaccel,
        software_fallback=software_fallback,
        deinterlace=deinterlace,
        vf=vf,
        rotate=rotate,
        autocrop=autocrop,
        max_fps=max_fps,
        max_output_height=max_output_height,
        pix_fmt=pix_fmt,
        colorspace=colorspace,
        gpu=gpu,
        batch_size=batch_size,
        max_workers=max_workers,
        fp16=fp16,
        compile=compile_enabled,
        resolution_change_supported=res_supported,
        limit_resolution_supported=limit_supported,
        depth_aa_supported=aa_supported,
    )

    stereo_stage = StereoEncodeSettings(
        stereo_format=stereo_format,
        anaglyph_method=anaglyph_method,
        method=method,
        divergence=divergence,
        convergence=convergence,
        convergence_mode=convergence_mode,
        ipd_offset=ipd_offset,
        synthetic_view=synthetic_view,
        preserve_screen_border=preserve_screen_border,
        edge_dilation=edge_dilation,
        stereo_width=stereo_width,
        inpaint_model=inpaint_model,
        inpaint_overlap_frames=inpaint_overlap_frames,
        mask_inner_dilation=mask_inner_dilation,
        mask_outer_dilation=mask_outer_dilation,
        inpaint_max_width=inpaint_max_width,
        pad_mode=pad_mode,
        pad=pad,
        max_output_width=max_output_width,
        max_output_height=max_output_height,
        keep_aspect_ratio=keep_aspect_ratio,
        video_format=video_format,
        video_codec=video_codec,
        pix_fmt=pix_fmt,
        colorspace=colorspace,
        crf=crf,
        video_bitrate=video_bitrate,
        profile_level=profile_level,
        preset=preset,
        tune=tune,
        gpu=gpu,
        batch_size=batch_size,
        max_workers=max_workers,
        fp16=fp16,
        compile=compile_enabled,
    )

    io_defaults = IODefaults(
        input_path=_parse_str(values, "txt_input", ""),
        output_path=_parse_str(values, "txt_output", ""),
        metadata_filename=_parse_bool(values, "chk_metadata", False),
    )

    return ParsedIW3Settings(
        source_path=cfg_path,
        preset_name=preset_name,
        depth_stage=depth_stage,
        stereo_stage=stereo_stage,
        io_defaults=io_defaults,
        raw_values=values,
        warnings=warnings,
        errors=errors,
        unknown_keys=unknown_keys,
        missing_keys=missing_keys,
    )


def format_settings_summary(settings: ParsedIW3Settings) -> str:
    d = settings.depth_stage
    s = settings.stereo_stage
    source = f"preset '{settings.preset_name}'" if settings.preset_name else settings.source_path.name

    depth_bits = [d.depth_model]
    if d.resolution is not None:
        res_txt = f"res={d.resolution}" + (" (limit)" if d.limit_resolution else "")
        depth_bits.append(res_txt)
    if d.foreground_scale != 0:
        depth_bits.append(f"fg={d.foreground_scale:g}")
    if d.tta:
        depth_bits.append("TTA")
    if d.depth_aa:
        depth_bits.append("AA")
    if d.ema_normalize:
        depth_bits.append(f"EMA({d.ema_decay:g}, buf={d.ema_buffer})")
    if d.scene_detect:
        depth_bits.append("SceneDetect")
    if d.hwaccel:
        depth_bits.append(f"hwaccel={d.hwaccel}")
    if d.autocrop:
        depth_bits.append(f"autocrop={d.autocrop}")
    if d.rotate:
        depth_bits.append(f"rotate={d.rotate}")
    if d.vf:
        depth_bits.append(f"vf={d.vf}")

    stereo_bits = [s.stereo_format]
    if s.anaglyph_method:
        stereo_bits[-1] = f"Anaglyph({s.anaglyph_method})"
    stereo_bits.append(s.method)
    if s.inpaint_model:
        ov = s.inpaint_overlap_frames or [3, 3]
        stereo_bits.append(f"inpaint={s.inpaint_model}({ov[0]}/{ov[1]})")
    stereo_bits.append(f"div={s.divergence:g}")
    conv_lbl = f"{s.convergence_mode}:" if s.convergence_mode != "constant" else ""
    stereo_bits.append(f"conv={conv_lbl}{s.convergence:g}")
    stereo_bits.append(f"edge={'x'.join(str(v) for v in s.edge_dilation)}")
    if s.ipd_offset != 0:
        stereo_bits.append(f"ipd={s.ipd_offset:g}")
    if s.synthetic_view != "both":
        stereo_bits.append(f"view={s.synthetic_view}")
    if s.preserve_screen_border:
        stereo_bits.append("preserve-border")

    enc_bits = [f"{s.video_format}/{s.video_codec}"]
    if s.crf is not None:
        enc_bits.append(f"crf={s.crf}")
    elif s.video_bitrate:
        enc_bits.append(f"br={s.video_bitrate}")
    if s.preset:
        enc_bits.append(s.preset)
    if s.tune:
        enc_bits.append(f"tune={','.join(s.tune)}")
    enc_bits.append(f"max_fps={d.max_fps:g}")
    enc_bits.append(s.pix_fmt)
    if s.colorspace != "auto":
        enc_bits.append(s.colorspace)

    gpu_str = "CPU" if d.gpu == [-1] else f"GPU {','.join(str(g) for g in d.gpu)}"
    proc_bits = [gpu_str, f"bs={d.batch_size}", f"workers={d.max_workers}"]
    if d.low_vram:
        proc_bits.append("low-vram")
    if d.fp16:
        proc_bits.append("fp16")
    if d.cuda_stream:
        proc_bits.append("cuda-stream")
    if d.compile:
        proc_bits.append("compile")

    lines = [
        f"Source:   {source}",
        f"Pass 1:   {', '.join(depth_bits)}",
        f"Pass 2:   {', '.join(stereo_bits)}",
        f"Encode:   {', '.join(enc_bits)}",
        f"Compute:  {', '.join(proc_bits)}",
    ]
    return "\n".join(lines)
