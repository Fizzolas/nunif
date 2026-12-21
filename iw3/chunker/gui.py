"""Single-window wxPython front end for iw3-chunker (no duplicated iw3 settings)."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path

import wx

from .config_loader import ParsedIW3Settings, format_settings_summary, load_iw3_settings
from .paths import NunifPaths, discover_paths, list_presets, resolve_cfg_path
from .planner import (
    VideoInfo,
    check_disk_space,
    compute_temp_budget_plan,
    format_bytes,
    format_hhmmss,
    plan_chunks,
    probe_video,
)
from .runner import ChunkRunner, RunOptions, default_work_dir

CURRENT_CFG_LABEL = "(Current iw3-gui.cfg)"
CHUNK_MODE_MAX_TEMP = "Max Temp / Chunk (GiB)"
CHUNK_MODE_FIXED_MIN = "Fixed Length (min)"


class _FileDropTarget(wx.FileDropTarget):
    def __init__(self, on_drop):
        super().__init__()
        self._on_drop = on_drop

    def OnDropFiles(self, x: int, y: int, filenames: list[str]) -> bool:
        if filenames:
            self._on_drop(filenames[0])
        return True


class MainFrame(wx.Frame):
    def __init__(self, paths: NunifPaths):
        super().__init__(
            None,
            title="iw3 Chunk Runner",
            size=(780, 680),
            style=wx.DEFAULT_FRAME_STYLE,
        )
        self.SetMinSize((680, 560))
        self.paths = paths
        self._runner: ChunkRunner | None = None
        self._worker: threading.Thread | None = None
        self._running = False
        self._icon_loaded = False
        self._syncing_size = False
        self._settings_cache: ParsedIW3Settings | None = None
        self._video_info_cache: tuple[tuple[str, int, int, float], VideoInfo] | None = None

        self._build_ui()
        self._apply_icon_and_theme()
        self._refresh_presets(select_current=True)
        self._prefill_io_from_cfg()
        self._refresh_settings_summary()
        self._adapt_slider_range()
        self._update_chunk_mode_ui()
        self._update_chunk_preview()
        self._update_resume_hint()
        self.Bind(wx.EVT_CLOSE, self._on_close)

    def _apply_icon_and_theme(self) -> None:
        icon_path = self.paths.nunif_dir / "iw3" / "icon.ico"
        if icon_path.is_file():
            try:
                from nunif.gui import set_icon_ex

                set_icon_ex(self, str(icon_path), "iw3-chunker")
                self._icon_loaded = True
            except Exception:
                pass
        try:
            from nunif.gui import apply_dark_mode, is_dark_mode

            if is_dark_mode():
                apply_dark_mode(self)
        except Exception:
            pass

    def _build_ui(self) -> None:
        panel = wx.Panel(self)
        root_sizer = wx.BoxSizer(wx.VERTICAL)

        # Preset / iw3 GUI bar
        grp_cfg = wx.StaticBox(panel, label="iw3 Settings (read directly from iw3 GUI)")
        sizer_cfg = wx.StaticBoxSizer(grp_cfg, wx.VERTICAL)

        row_preset = wx.BoxSizer(wx.HORIZONTAL)
        row_preset.Add(wx.StaticText(grp_cfg, label="Preset:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        self.cbo_preset = wx.ComboBox(grp_cfg, choices=[CURRENT_CFG_LABEL], style=wx.CB_READONLY)
        self.cbo_preset.SetSelection(0)
        row_preset.Add(self.cbo_preset, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)

        self.btn_refresh = wx.Button(grp_cfg, label="Refresh")
        self.btn_launch_iw3 = wx.Button(grp_cfg, label="Launch iw3 GUI")
        row_preset.Add(self.btn_refresh, 0, wx.RIGHT, 6)
        row_preset.Add(self.btn_launch_iw3, 0)
        sizer_cfg.Add(row_preset, 0, wx.EXPAND | wx.ALL, 6)

        self.txt_summary = wx.TextCtrl(
            grp_cfg,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_DONTWRAP,
            size=(-1, 108),
        )
        mono = wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL)
        self.txt_summary.SetFont(mono)
        sizer_cfg.Add(self.txt_summary, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)

        self.lbl_warnings = wx.StaticText(grp_cfg, label="")
        self.lbl_warnings.SetForegroundColour(wx.Colour(0xCC, 0x66, 0x00))
        self.lbl_warnings.Hide()
        sizer_cfg.Add(self.lbl_warnings, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)

        root_sizer.Add(sizer_cfg, 0, wx.EXPAND | wx.ALL, 8)

        # Paths & chunk options
        grp_job = wx.StaticBox(panel, label="Job")
        sizer_job = wx.StaticBoxSizer(grp_job, wx.VERTICAL)
        grid = wx.FlexGridSizer(cols=3, vgap=6, hgap=6)
        grid.AddGrowableCol(1, 1)

        grid.Add(wx.StaticText(grp_job, label="Input Movie:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.txt_input = wx.TextCtrl(grp_job)
        self.btn_browse_input = wx.Button(grp_job, label="Browse...")
        grid.Add(self.txt_input, 1, wx.EXPAND | wx.ALIGN_CENTER_VERTICAL)
        grid.Add(self.btn_browse_input, 0)

        grid.Add(wx.StaticText(grp_job, label="Output Folder:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.txt_output = wx.TextCtrl(grp_job)
        self.btn_browse_output = wx.Button(grp_job, label="Browse...")
        grid.Add(self.txt_output, 1, wx.EXPAND | wx.ALIGN_CENTER_VERTICAL)
        grid.Add(self.btn_browse_output, 0)

        grid.Add(wx.StaticText(grp_job, label="Temp Folder:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.txt_temp = wx.TextCtrl(grp_job)
        self.txt_temp.SetHint("Auto (iw3\\chunker\\temp)")
        self.btn_browse_temp = wx.Button(grp_job, label="Browse...")
        grid.Add(self.txt_temp, 1, wx.EXPAND | wx.ALIGN_CENTER_VERTICAL)
        grid.Add(self.btn_browse_temp, 0)

        sizer_job.Add(grid, 0, wx.EXPAND | wx.ALL, 6)

        row_sizing = wx.BoxSizer(wx.HORIZONTAL)
        row_sizing.Add(wx.StaticText(grp_job, label="Chunk Sizing:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        self.cbo_chunk_mode = wx.Choice(
            grp_job,
            choices=[CHUNK_MODE_MAX_TEMP, CHUNK_MODE_FIXED_MIN],
        )
        self.cbo_chunk_mode.SetSelection(0)
        row_sizing.Add(self.cbo_chunk_mode, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 10)

        self.sld_max_temp_gb = wx.Slider(
            grp_job,
            value=40,
            minValue=5,
            maxValue=200,
            style=wx.SL_HORIZONTAL,
            size=(170, -1),
        )
        self.txt_max_temp_gb = wx.TextCtrl(grp_job, value="40", size=(58, -1))
        self.lbl_max_temp_unit = wx.StaticText(grp_job, label="GiB")
        row_sizing.Add(self.sld_max_temp_gb, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        row_sizing.Add(self.txt_max_temp_gb, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        row_sizing.Add(self.lbl_max_temp_unit, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)

        self.cbo_chunk_min = wx.ComboBox(
            grp_job,
            value="15",
            choices=["5", "10", "12", "15", "18", "20"],
            style=wx.CB_DROPDOWN,
            size=(72, -1),
        )
        self.lbl_chunk_min_unit = wx.StaticText(grp_job, label="min")
        row_sizing.Add(self.cbo_chunk_min, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        row_sizing.Add(self.lbl_chunk_min_unit, 0, wx.ALIGN_CENTER_VERTICAL)
        sizer_job.Add(row_sizing, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)

        row_chunk = wx.BoxSizer(wx.HORIZONTAL)
        row_chunk.Add(wx.StaticText(grp_job, label="Padding (sec):"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        self.txt_padding = wx.TextCtrl(grp_job, value="2.0", size=(64, -1))
        row_chunk.Add(self.txt_padding, 0, wx.RIGHT, 16)

        self.chk_keep_temp = wx.CheckBox(grp_job, label="Keep temp files")
        row_chunk.Add(self.chk_keep_temp, 0, wx.ALIGN_CENTER_VERTICAL)
        sizer_job.Add(row_chunk, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)

        self.lbl_chunk_preview = wx.StaticText(grp_job, label="Select an input movie to calculate chunk size.")
        self.lbl_chunk_preview.SetForegroundColour(wx.Colour(0x55, 0x55, 0x55))
        sizer_job.Add(self.lbl_chunk_preview, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)

        self.lbl_resume_hint = wx.StaticText(grp_job, label="")
        self.lbl_resume_hint.SetForegroundColour(wx.Colour(0x22, 0x77, 0xAA))
        self.lbl_resume_hint.Hide()
        sizer_job.Add(self.lbl_resume_hint, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)

        root_sizer.Add(sizer_job, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        # Action bar
        row_actions = wx.BoxSizer(wx.HORIZONTAL)
        self.lbl_stage = wx.StaticText(panel, label="Ready")
        row_actions.Add(self.lbl_stage, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)

        self.btn_dry_run = wx.Button(panel, label="Dry Run")
        self.btn_start = wx.Button(panel, label="Start")
        self.btn_cancel = wx.Button(panel, label="Cancel")
        self.btn_cancel.Disable()
        row_actions.Add(self.btn_dry_run, 0, wx.RIGHT, 6)
        row_actions.Add(self.btn_start, 0, wx.RIGHT, 6)
        row_actions.Add(self.btn_cancel, 0)
        root_sizer.Add(row_actions, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        # Progress bar
        self.gauge = wx.Gauge(panel, range=100, style=wx.GA_HORIZONTAL)
        root_sizer.Add(self.gauge, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        # Log output
        self.txt_log = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.HSCROLL)
        self.txt_log.SetFont(mono)
        root_sizer.Add(self.txt_log, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        panel.SetSizer(root_sizer)

        # Drag-and-drop support on frame & input box
        self.SetDropTarget(_FileDropTarget(self._on_drop_file))
        self.txt_input.SetDropTarget(_FileDropTarget(self._on_drop_file))

        # Bindings
        self.cbo_preset.Bind(wx.EVT_COMBOBOX, self._on_preset_changed)
        self.btn_refresh.Bind(wx.EVT_BUTTON, self._on_refresh)
        self.btn_launch_iw3.Bind(wx.EVT_BUTTON, self._on_launch_iw3)
        self.btn_browse_input.Bind(wx.EVT_BUTTON, self._on_browse_input)
        self.btn_browse_output.Bind(wx.EVT_BUTTON, self._on_browse_output)
        self.btn_browse_temp.Bind(wx.EVT_BUTTON, self._on_browse_temp)
        self.txt_input.Bind(wx.EVT_TEXT, self._on_paths_changed)
        self.txt_output.Bind(wx.EVT_TEXT, self._on_paths_changed)
        self.txt_temp.Bind(wx.EVT_TEXT, self._on_paths_changed)
        self.cbo_chunk_mode.Bind(wx.EVT_CHOICE, self._on_chunk_mode_changed)
        self.sld_max_temp_gb.Bind(wx.EVT_SLIDER, self._on_slider_max_temp_gb)
        self.txt_max_temp_gb.Bind(wx.EVT_TEXT, self._on_text_max_temp_gb)
        self.cbo_chunk_min.Bind(wx.EVT_TEXT, lambda _e: self._update_chunk_preview())
        self.txt_padding.Bind(wx.EVT_TEXT, lambda _e: self._update_chunk_preview())
        self.btn_dry_run.Bind(wx.EVT_BUTTON, lambda _e: self._start_run(dry_run=True))
        self.btn_start.Bind(wx.EVT_BUTTON, lambda _e: self._start_run(dry_run=False))
        self.btn_cancel.Bind(wx.EVT_BUTTON, self._on_cancel)

    def _selected_preset(self) -> str | None:
        sel = self.cbo_preset.GetValue()
        if not sel or sel == CURRENT_CFG_LABEL:
            return None
        return sel

    def _refresh_presets(self, select_current: bool = False) -> None:
        prev = self.cbo_preset.GetValue()
        items = [CURRENT_CFG_LABEL, *list_presets(self.paths)]
        self.cbo_preset.SetItems(items)
        if not select_current and prev in items:
            self.cbo_preset.SetStringSelection(prev)
        else:
            self.cbo_preset.SetSelection(0)

    def _prefill_io_from_cfg(self) -> None:
        try:
            cfg_path = resolve_cfg_path(self.paths, None)
            if cfg_path.is_file():
                settings = load_iw3_settings(cfg_path, preset_name=None)
                if settings.io_defaults.input_path and os.path.isfile(settings.io_defaults.input_path):
                    self.txt_input.SetValue(settings.io_defaults.input_path)
                if settings.io_defaults.output_path:
                    self.txt_output.SetValue(settings.io_defaults.output_path)
        except Exception:
            pass

    def _refresh_settings_summary(self) -> None:
        preset = self._selected_preset()
        cfg_path = resolve_cfg_path(self.paths, preset)
        try:
            settings = load_iw3_settings(cfg_path, preset_name=preset)
            self._settings_cache = settings
            summary = format_settings_summary(settings)
            self.txt_summary.SetValue(summary)
            notes = [f"ERROR: {e}" for e in settings.errors] + [f"WARN: {w}" for w in settings.warnings]
            if notes:
                self.lbl_warnings.SetLabel("\n".join(notes))
                self.lbl_warnings.Show()
            else:
                self.lbl_warnings.SetLabel("")
                self.lbl_warnings.Hide()
            if settings.errors:
                self.lbl_warnings.SetForegroundColour(wx.Colour(0xCC, 0x22, 0x22))
            else:
                self.lbl_warnings.SetForegroundColour(wx.Colour(0xCC, 0x66, 0x00))
        except Exception as exc:
            self._settings_cache = None
            self.txt_summary.SetValue(f"Could not read {cfg_path}:\n{exc}")
            self.lbl_warnings.Hide()
        self.Layout()

    def _is_max_temp_mode(self) -> bool:
        return self.cbo_chunk_mode.GetSelection() == 0

    def _temp_anchor_dir(self) -> Path:
        tmp = self.txt_temp.GetValue().strip()
        target = Path(tmp) if tmp else self.paths.default_temp_root
        cur = target
        while not cur.exists():
            parent = cur.parent
            if parent == cur:
                break
            cur = parent
        return cur

    def _adapt_slider_range(self) -> None:
        try:
            free_gb = shutil.disk_usage(self._temp_anchor_dir()).free / (1024**3)
        except Exception:
            free_gb = 100.0
        max_gb = max(20, min(200, int(free_gb)))
        min_gb = 5
        self.sld_max_temp_gb.SetRange(min_gb, max_gb)
        default_gb = min(40, max(min_gb, int(free_gb * 0.5)))
        if not self.txt_max_temp_gb.GetValue().strip():
            self._syncing_size = True
            try:
                self.sld_max_temp_gb.SetValue(default_gb)
                self.txt_max_temp_gb.SetValue(str(default_gb))
            finally:
                self._syncing_size = False
        else:
            try:
                cur_val = int(round(float(self.txt_max_temp_gb.GetValue().strip())))
                self._syncing_size = True
                try:
                    self.sld_max_temp_gb.SetValue(max(min_gb, min(max_gb, cur_val)))
                finally:
                    self._syncing_size = False
            except ValueError:
                pass

    def _update_chunk_mode_ui(self) -> None:
        use_temp = self._is_max_temp_mode()
        for ctrl_t in (self.sld_max_temp_gb, self.txt_max_temp_gb, self.lbl_max_temp_unit):
            ctrl_t.Show(use_temp)
        for ctrl_f in (self.cbo_chunk_min, self.lbl_chunk_min_unit):
            ctrl_f.Show(not use_temp)
        self.Layout()

    def _on_preset_changed(self, _event) -> None:
        self._refresh_settings_summary()
        self._update_chunk_preview()

    def _on_paths_changed(self, _event) -> None:
        self._adapt_slider_range()
        self._update_chunk_preview()
        self._update_resume_hint()

    def _on_chunk_mode_changed(self, _event) -> None:
        self._update_chunk_mode_ui()
        self._update_chunk_preview()

    def _on_slider_max_temp_gb(self, _event) -> None:
        if self._syncing_size:
            return
        self._syncing_size = True
        try:
            self.txt_max_temp_gb.SetValue(str(self.sld_max_temp_gb.GetValue()))
        finally:
            self._syncing_size = False
        self._update_chunk_preview()

    def _on_text_max_temp_gb(self, _event) -> None:
        if self._syncing_size:
            return
        raw = self.txt_max_temp_gb.GetValue().strip()
        try:
            val = float(raw)
            lo = self.sld_max_temp_gb.GetMin()
            hi = self.sld_max_temp_gb.GetMax()
            self._syncing_size = True
            try:
                self.sld_max_temp_gb.SetValue(max(lo, min(hi, int(round(val)))))
            finally:
                self._syncing_size = False
        except ValueError:
            pass
        self._update_chunk_preview()

    def _get_cached_video_info(self, inp: str, max_fps: float) -> VideoInfo | None:
        p = Path(inp)
        if not p.is_file():
            return None
        try:
            st = p.stat()
            key = (str(p.resolve()), st.st_size, int(st.st_mtime), float(max_fps))
            if self._video_info_cache is not None and self._video_info_cache[0] == key:
                return self._video_info_cache[1]
            info = probe_video(p, max_fps=max_fps)
            self._video_info_cache = (key, info)
            return info
        except Exception:
            return None

    def _set_preview_text(self, text: str, is_warning: bool = False) -> None:
        self.lbl_chunk_preview.SetLabel(text)
        if is_warning:
            self.lbl_chunk_preview.SetForegroundColour(wx.Colour(0xCC, 0x44, 0x22))
        else:
            self.lbl_chunk_preview.SetForegroundColour(wx.Colour(0x33, 0x77, 0x44))
        self.lbl_chunk_preview.Refresh()

    def _update_chunk_preview(self) -> None:
        inp = self.txt_input.GetValue().strip()
        settings = self._settings_cache
        if not inp or not os.path.isfile(inp):
            self._set_preview_text("Select an input movie to calculate chunk size.", is_warning=False)
            return
        if settings is None:
            self._set_preview_text("Load valid iw3 settings to calculate chunk size.", is_warning=True)
            return

        info = self._get_cached_video_info(inp, settings.depth_stage.max_fps)
        if info is None:
            self._set_preview_text("Could not probe video metadata for preview.", is_warning=True)
            return

        try:
            pad_sec = float(self.txt_padding.GetValue().strip() or "2.0")
            if pad_sec < 0:
                raise ValueError
        except ValueError:
            self._set_preview_text("Padding must be a non-negative number of seconds.", is_warning=True)
            return

        temp_anchor = self._temp_anchor_dir()
        try:
            free_bytes = shutil.disk_usage(temp_anchor).free
            free_txt = format_bytes(free_bytes)
        except Exception:
            free_bytes = None
            free_txt = "unknown"

        vid_hdr = (
            f"{info.width}x{info.height} @ {float(info.effective_fps):.2f} fps "
            f"({format_hhmmss(int(round(info.duration_sec)))})"
        )
        if self._is_max_temp_mode():
            try:
                max_gb = float(self.txt_max_temp_gb.GetValue().strip())
                if max_gb <= 0:
                    raise ValueError
            except ValueError:
                self._set_preview_text("Max temp size must be a positive number (GiB).", is_warning=True)
                return
            try:
                plan = compute_temp_budget_plan(
                    video_info=info,
                    settings=settings,
                    max_temp_gb=max_gb,
                    padding_sec=pad_sec,
                    temp_dir=temp_anchor,
                )
            except ValueError as exc:
                self._set_preview_text(str(exc), is_warning=True)
                return
            exceeds = free_bytes is not None and (max_gb * (1024**3)) > free_bytes
            warn_tag = " [exceeds free space!]" if exceeds else ""
            self._set_preview_text(
                f"{vid_hdr} | {max_gb:g} GiB cap -> ~{plan.target_chunk_minutes:.1f} min/chunk "
                f"(~{plan.est_chunks} chunks) | Free: {free_txt}{warn_tag}",
                is_warning=exceeds,
            )
        else:
            try:
                chunk_min = float(self.cbo_chunk_min.GetValue().strip())
                if chunk_min <= 0:
                    raise ValueError
            except ValueError:
                self._set_preview_text("Chunk Size must be a positive number of minutes.", is_warning=True)
                return
            specs = plan_chunks(info, scene_pts=None, chunk_minutes=chunk_min, padding_sec=pad_sec)
            est = check_disk_space(
                video_info=info,
                settings=settings,
                pending_chunks=specs,
                all_chunks=specs,
                temp_dir=temp_anchor,
                output_dir=Path(self.txt_output.GetValue().strip() or str(temp_anchor)),
                padding_sec=pad_sec,
                keep_temp=self.chk_keep_temp.IsChecked(),
            )
            self._set_preview_text(
                f"{vid_hdr} | {chunk_min:g} min/chunk -> ~{len(specs)} chunks, "
                f"~{format_bytes(est.chunk_export_bytes)} peak temp | Free: {free_txt}",
                is_warning=not est.temp_ok,
            )

    def _update_resume_hint(self) -> None:
        inp = self.txt_input.GetValue().strip()
        tmp = self.txt_temp.GetValue().strip()
        if inp:
            work_dir = Path(tmp) if tmp else default_work_dir(Path(inp))
            resume_file = work_dir / "resume.json"
            if resume_file.is_file():
                self.lbl_resume_hint.SetLabel(f"Resume state found: {resume_file} (Start will resume)")
                self.lbl_resume_hint.Show()
                self.Layout()
                return
        self.lbl_resume_hint.Hide()
        self.Layout()

    def _on_refresh(self, _event) -> None:
        self._refresh_presets()
        self._refresh_settings_summary()
        self._adapt_slider_range()
        self._update_chunk_preview()
        self._update_resume_hint()

    def _on_launch_iw3(self, _event) -> None:
        try:
            env = os.environ.copy()
            subprocess.Popen(
                [str(self.paths.pythonw_exe), "-m", "iw3.gui"],
                cwd=str(self.paths.nunif_dir),
                env=env,
            )
            self._append_log("Launched iw3 GUI. Click 'Refresh' after saving changes or closing iw3 GUI.")
        except Exception as exc:
            wx.MessageBox(f"Failed to launch iw3 GUI:\n{exc}", "Error", wx.OK | wx.ICON_ERROR)

    def _on_drop_file(self, filepath: str) -> None:
        if os.path.isfile(filepath):
            self.txt_input.SetValue(filepath)
            if not self.txt_output.GetValue().strip():
                self.txt_output.SetValue(str(Path(filepath).parent / "iw3"))

    def _on_browse_input(self, _event) -> None:
        cur = self.txt_input.GetValue().strip()
        default_dir = str(Path(cur).parent) if cur and os.path.exists(cur) else ""
        wildcard = "Video files|*.mkv;*.mp4;*.m4v;*.mov;*.avi;*.webm;*.ts;*.m2ts;*.wmv|All files|*.*"
        with wx.FileDialog(
            self,
            "Select Input Movie",
            defaultDir=default_dir,
            wildcard=wildcard,
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self._on_drop_file(dlg.GetPath())

    def _on_browse_output(self, _event) -> None:
        cur = self.txt_output.GetValue().strip()
        default_dir = cur if cur and os.path.isdir(cur) else ""
        with wx.DirDialog(self, "Select Output Folder", defaultPath=default_dir) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self.txt_output.SetValue(dlg.GetPath())

    def _on_browse_temp(self, _event) -> None:
        cur = self.txt_temp.GetValue().strip()
        default_dir = cur if cur and os.path.isdir(cur) else ""
        with wx.DirDialog(self, "Select Temp Folder", defaultPath=default_dir) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self.txt_temp.SetValue(dlg.GetPath())

    def _append_log(self, msg: str) -> None:
        self.txt_log.AppendText(msg + "\n")

    def _set_running_ui(self, running: bool) -> None:
        self._running = running
        for ctrl in (
            self.btn_start,
            self.btn_dry_run,
            self.btn_refresh,
            self.cbo_preset,
            self.btn_browse_input,
            self.btn_browse_output,
            self.btn_browse_temp,
            self.cbo_chunk_mode,
            self.sld_max_temp_gb,
            self.txt_max_temp_gb,
            self.cbo_chunk_min,
            self.txt_padding,
            self.chk_keep_temp,
        ):
            ctrl.Enable(not running)
        self.btn_cancel.Enable(running)

    def _start_run(self, dry_run: bool) -> None:
        if self._running:
            return
        inp = self.txt_input.GetValue().strip()
        out = self.txt_output.GetValue().strip()
        tmp = self.txt_temp.GetValue().strip()
        if not inp or not os.path.isfile(inp):
            wx.MessageBox("Please select a valid input movie file.", "Input Missing", wx.OK | wx.ICON_WARNING)
            return
        if not out:
            wx.MessageBox("Please select an output folder.", "Output Missing", wx.OK | wx.ICON_WARNING)
            return
        chunk_min = 15.0
        max_chunk_gb: float | None = None
        if self._is_max_temp_mode():
            try:
                max_chunk_gb = float(self.txt_max_temp_gb.GetValue().strip())
                if max_chunk_gb <= 0:
                    raise ValueError
            except ValueError:
                wx.MessageBox(
                    "Max Temp / Chunk must be a positive number of GiB.",
                    "Invalid Input",
                    wx.OK | wx.ICON_WARNING,
                )
                return
        else:
            try:
                chunk_min = float(self.cbo_chunk_min.GetValue().strip())
                if chunk_min <= 0:
                    raise ValueError
            except ValueError:
                wx.MessageBox(
                    "Chunk Size must be a positive number of minutes.", "Invalid Input", wx.OK | wx.ICON_WARNING
                )
                return
        try:
            pad_sec = float(self.txt_padding.GetValue().strip())
            if pad_sec < 0:
                raise ValueError
        except ValueError:
            wx.MessageBox("Padding must be a non-negative number of seconds.", "Invalid Input", wx.OK | wx.ICON_WARNING)
            return

        self._refresh_settings_summary()
        self.txt_log.Clear()
        self.gauge.SetValue(0)
        self._set_running_ui(True)
        self.lbl_stage.SetLabel("Starting dry run..." if dry_run else "Starting...")

        options = RunOptions(
            input_video=Path(inp),
            output_dir=Path(out),
            temp_dir=Path(tmp) if tmp else None,
            preset_name=self._selected_preset(),
            chunk_minutes=chunk_min,
            max_chunk_gb=max_chunk_gb,
            padding_sec=pad_sec,
            keep_temp=self.chk_keep_temp.IsChecked(),
            dry_run=dry_run,
            scan_scenes_on_dry_run=False,
            resume=True,
            force_fresh=False,
            nunif_dir=str(self.paths.nunif_dir),
            hide_window=True,
        )

        runner = ChunkRunner(
            options,
            on_log=lambda m: wx.CallAfter(self._append_log, m),
            on_progress=lambda pct: wx.CallAfter(self.gauge.SetValue, max(0, min(100, int(pct)))),
            on_stage=lambda s: wx.CallAfter(self.lbl_stage.SetLabel, s),
        )
        self._runner = runner

        def _worker() -> None:
            status = "Finished"
            error_msg: str | None = None
            try:
                res = runner.run()
                if dry_run:
                    status = "Dry run OK" if res.ok else "Dry run failed"
                elif res.ok:
                    status = f"Done: {res.output_path.name if res.output_path else ''}"
                else:
                    status = "Failed"
            except InterruptedError:
                status = "Cancelled (progress saved)"
            except Exception as exc:
                status = "Error"
                error_msg = str(exc)
                wx.CallAfter(self._append_log, f"\nERROR: {exc}")
            finally:
                wx.CallAfter(self._on_run_finished, status, error_msg)

        self._worker = threading.Thread(target=_worker, daemon=True)
        self._worker.start()

    def _on_run_finished(self, status: str, error_msg: str | None) -> None:
        self._set_running_ui(False)
        self._runner = None
        self.lbl_stage.SetLabel(status)
        self._update_resume_hint()
        if error_msg:
            wx.MessageBox(error_msg, "iw3 Chunk Runner Error", wx.OK | wx.ICON_ERROR)

    def _on_cancel(self, _event) -> None:
        if self._runner is not None:
            self.lbl_stage.SetLabel("Cancelling...")
            self._runner.cancel()
            self.btn_cancel.Disable()

    def _on_close(self, event) -> None:
        if self._running and self._runner is not None:
            with wx.MessageDialog(
                self,
                "A chunk run is in progress. Cancel it and exit?\n(Completed chunks stay saved in resume.json.)",
                "Confirm Exit",
                wx.YES_NO | wx.NO_DEFAULT | wx.ICON_QUESTION,
            ) as dlg:
                if dlg.ShowModal() != wx.ID_YES:
                    event.Veto()
                    return
            self._runner.cancel()
        event.Skip()


def main() -> None:
    try:
        from nunif.utils.win32 import enable_win32_dpi_awareness

        enable_win32_dpi_awareness()
    except Exception:
        pass

    paths = discover_paths()
    app = wx.App(False)
    frame = MainFrame(paths)
    frame.Show()
    app.MainLoop()
