from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

from .core import (
    PRESETS,
    TARGET_MODES,
    JobState,
    JobUpdate,
    ScannedVideo,
    TranscodeConfig,
    TranscodeResult,
    batch_summary,
    parse_folder,
    processed_dir_for,
    resolve_duration,
    timing_for,
    validate_config,
    validate_folders,
)
from .encoders import ENCODERS
from .history import HISTORY_NAME, STORAGE_ERRORS, History, Retry
from .history_view import HistoryPanel, format_duration


@dataclass(frozen=True)
class BatchFinished:
    results: list[TranscodeResult]
    error: str = ""
    retries: dict[Path, Retry] = field(default_factory=dict)
    warning: str = ""


class VideoTranscoderGUI(tk.Tk):
    def __init__(self, settings_path: Path | None = None) -> None:
        super().__init__()
        self.title("PPT 视频转码器")
        self.geometry(f"{min(1140, self.winfo_screenwidth() - 45)}x{min(800, self.winfo_screenheight() - 80)}")
        self.minsize(950, 625)

        self.settings_path = settings_path or Path.cwd() / ".transcoder-settings.json"
        self.history = History(self.settings_path.with_name(HISTORY_NAME))
        self.retries: dict[Path, Retry] = {}
        self.retrying = False
        self.log_queue: queue.SimpleQueue[str | JobUpdate | BatchFinished] = queue.SimpleQueue()
        self.worker_thread: threading.Thread | None = None
        self.cancel_event = threading.Event()
        self.closing = False
        self.scan_only = False
        self.active_config: TranscodeConfig | None = None
        self.scanned: dict[Path, ScannedVideo] = {}
        self.rows: dict[Path, str] = {}
        self.completed = 0
        self.started_at = 0.0

        self.input_dir_var = tk.StringVar(value=str(Path("input").resolve()))
        self.output_dir_var = tk.StringVar(value=str(Path("output").resolve()))
        self.speed_var = tk.DoubleVar(value=1.0)
        self.auto_speed_var = tk.BooleanVar(value=False)
        self.target_duration_var = tk.DoubleVar(value=10.0)
        self.target_mode_var = tk.StringVar(value="fixed")
        self.computed_duration_var = tk.StringVar(value="待扫描")
        self.encoder_var = tk.StringVar(value="auto")
        self.fps_var = tk.StringVar(value="30")
        self.crf_var = tk.StringVar(value="20")
        self.preset_var = tk.StringVar(value="medium")
        self.volume_var = tk.DoubleVar(value=1.0)
        self.freeze_duration_var = tk.DoubleVar(value=5.0)
        self.recursive_var = tk.BooleanVar(value=False)
        self.mute_var = tk.BooleanVar(value=False)
        self.dry_run_var = tk.BooleanVar(value=False)
        self.preferences = {
            "input_dir": self.input_dir_var,
            "output_dir": self.output_dir_var,
            "speed": self.speed_var,
            "auto_speed": self.auto_speed_var,
            "target_duration": self.target_duration_var,
            "target_mode": self.target_mode_var,
            "encoder": self.encoder_var,
            "fps": self.fps_var,
            "crf": self.crf_var,
            "preset": self.preset_var,
            "volume": self.volume_var,
            "freeze_duration": self.freeze_duration_var,
            "recursive": self.recursive_var,
            "mute": self.mute_var,
            "dry_run": self.dry_run_var,
        }
        self._load_settings()
        self.status_var = tk.StringVar(value="将视频放入输入目录，点击「扫描预览」查看时长和倍速。")
        self.file_count_var = tk.StringVar(value="0 个视频")
        self.current_label = tk.StringVar(value="当前视频   0%")
        self.overall_label = tk.StringVar(value="总体进度   0 / 0")
        self.eta_var = tk.StringVar()
        self._build_widgets()
        for variable in (self.input_dir_var, self.output_dir_var, self.recursive_var):
            variable.trace_add("write", self._reset_preview)
        for variable in (self.auto_speed_var, self.target_mode_var, self.speed_var, self.freeze_duration_var,
                         self.fps_var, self.target_duration_var, self.dry_run_var, self.mute_var):
            variable.trace_add("write", self._update_speed_controls)
        self._update_speed_controls()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_id = self.after(60, self._drain_log_queue)

    def _load_settings(self) -> None:
        defaults = {name: var.get() for name, var in self.preferences.items()}
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            for name, default in defaults.items():
                value = data.get(name, default)
                if type(value) is type(default):
                    self.preferences[name].set(value)
            if self.target_mode_var.get() not in TARGET_MODES:
                self.target_mode_var.set("fixed")
            if self.encoder_var.get() not in ENCODERS:
                self.encoder_var.set("auto")
            self.make_config()
        except (ValueError, OSError, tk.TclError):
            for name, value in defaults.items():
                self.preferences[name].set(value)

    def _save_settings(self) -> None:
        temporary = self.settings_path.with_name(f".settings-{uuid4().hex}.tmp")
        try:
            self.make_config()
            values = {name: var.get() for name, var in self.preferences.items()}
            temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(self.settings_path)
        except (ValueError, tk.TclError):
            return
        except OSError as exc:
            self._log(f"无法保存设置：{exc}")
        finally:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)

    def _setup_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        family = "Microsoft YaHei UI" if sys.platform == "win32" else "TkDefaultFont"
        self.font = (family, 10)
        text, background, accent = "#172b41", "#f3f6f9", "#006d70"
        self.configure(background=background)
        style.configure(".", font=self.font, foreground=text, background=background)
        style.configure("Title.TLabel", font=(family, 16, "bold"))
        style.configure("Hint.TLabel", foreground="#51657b")
        style.configure("Batch.TMenubutton", background="white", bordercolor="#c9d3de", padding=(7, 5),
                        anchor="w", font=self.font)
        style.configure("TButton", bordercolor="#ccd6df", background="white", padding=(11, 5))
        style.map("TButton", background=[("active", "#e3eef4")])
        style.configure("Primary.TButton", font=(family, 10, "bold"), foreground="white",
                        background=accent, bordercolor=accent, lightcolor=accent, darkcolor=accent)
        style.map("Primary.TButton", background=[("disabled", "#a0b2bc"), ("active", "#00565a")],
                  foreground=[("disabled", "white")])
        for kind in ("TEntry", "TSpinbox", "TCombobox"):
            style.configure(kind, padding=(5, 4), fieldbackground="white", bordercolor="#c9d3de")
            style.map(kind, fieldbackground=[("disabled", "#e9eef3"), ("readonly", "white")])
        style.configure("TNotebook", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(15, 6), font=(family, 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", "white")], foreground=[("selected", accent)])
        style.configure("Treeview", rowheight=32, background="white", fieldbackground="white", borderwidth=0)
        style.map("Treeview", background=[("selected", "#dbecee")], foreground=[("selected", "#144753")])
        style.configure("Treeview.Heading", font=(family, 9, "bold"), padding=(5, 7), background="#e7edf3",
                        foreground="#435971", relief="flat")
        style.configure("Horizontal.TProgressbar", background=accent, troughcolor="#d8e2ea",
                        lightcolor=accent, darkcolor=accent, borderwidth=0, thickness=9)

    def _choices(self, parent: ttk.Frame, variable: tk.StringVar, labels: dict[str, str], width: int) -> ttk.Combobox:
        keys = tuple(labels)
        box = ttk.Combobox(parent, values=tuple(labels.values()), width=width, font=self.font, state="readonly")
        box.set(labels[variable.get()])
        box.bind("<<ComboboxSelected>>", lambda _: variable.set(keys[box.current()]))
        variable.trace_add("write", lambda *_: box.set(labels.get(variable.get(), "")))
        return box

    def _build_widgets(self) -> None:
        self._setup_styles()
        root = ttk.Frame(self, padding=(20, 14, 20, 16))
        root.pack(fill=tk.BOTH, expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(4, weight=1)

        header = ttk.Frame(root)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(header, text="PPT 视频转码器", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="打开输出目录", command=self.open_output_dir).pack(side="right")
        ttk.Button(header, text="打开归档目录", command=self.open_processed_dir).pack(side="right", padx=8)

        paths = ttk.Frame(root)
        paths.grid(row=1, column=0, sticky="ew")
        paths.columnconfigure(1, weight=1)
        for row, (label, variable, browse) in enumerate((
            ("输入目录", self.input_dir_var, self.choose_input_dir),
            ("输出目录", self.output_dir_var, self.choose_output_dir),
        )):
            ttk.Label(paths, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12))
            ttk.Entry(paths, textvariable=variable, font=self.font).grid(row=row, column=1, sticky="ew", pady=3)
            ttk.Button(paths, text="选择…", command=browse).grid(row=row, column=2, padx=(8, 0))
        self.folder_hint = tk.StringVar()
        self._normal_folder_hint = "成片按完成时间命名，源视频归档到输入目录旁的 processed 文件夹。"
        self._retry_folder_hint = "单项重试沿用原批次的目录和参数。上方目录用于下一批转码。"
        self.folder_hint.set(self._normal_folder_hint)
        ttk.Label(paths, style="Hint.TLabel", textvariable=self.folder_hint).grid(
            row=2, column=1, sticky="w", pady=(1, 7)
        )

        options = ttk.Frame(root)
        options.grid(row=2, column=0, sticky="ew", pady=(4, 10))
        options.columnconfigure(6, weight=1)
        ttk.Checkbutton(options, text="自动倍速", variable=self.auto_speed_var).grid(row=0, column=0, sticky="w")
        self.target_mode_box = self._choices(options, self.target_mode_var, TARGET_MODES, 10)
        self.target_mode_box.grid(row=0, column=1, padx=(10, 7))
        self.target_duration_entry = ttk.Entry(options, textvariable=self.target_duration_var, width=7, font=self.font)
        self.target_duration_entry.grid(row=0, column=2, sticky="w")
        ttk.Label(options, text="秒").grid(row=0, column=3, padx=(4, 0))
        ttk.Label(options, text="手动倍速").grid(row=0, column=4, sticky="e", padx=(16, 6))
        self.speed_spin = ttk.Spinbox(options, from_=0, to=20, increment=0.1, width=7,
                                     textvariable=self.speed_var, font=self.font)
        self.speed_spin.grid(row=0, column=5, sticky="w")
        self.speed_scale = ttk.Scale(options, from_=0.0, to=20.0, variable=self.speed_var,
                                     command=lambda value: self.speed_var.set(round(float(value), 2)))
        self.speed_scale.grid(row=0, column=6, sticky="ew", padx=(14, 8))
        ttk.Label(options, text="0 倍静帧（秒）").grid(row=0, column=7, sticky="e", padx=(6, 4))
        self.freeze_duration_spin = ttk.Spinbox(options, from_=0.1, to=3600, increment=1, width=7,
                                               textvariable=self.freeze_duration_var, font=self.font)
        self.freeze_duration_spin.grid(row=0, column=8, sticky="e")

        encoding = ttk.Frame(root)
        encoding.grid(row=3, column=0, sticky="ew", pady=(0, 14))
        for col in (1, 3, 5, 7, 9):
            encoding.columnconfigure(col, weight=1)
        ttk.Label(encoding, text="编码器").grid(row=0, column=0, padx=(0, 6))
        self.encoder_box = self._choices(encoding, self.encoder_var, ENCODERS, 15)
        self.encoder_box.grid(row=0, column=1, sticky="w", padx=(0, 10))
        for col, (label, var, low, high, step) in enumerate((
            ("FPS", self.fps_var, 1, 240, 1),
            ("画质值", self.crf_var, 1, 51, 1),
            ("音量倍率", self.volume_var, 0, 10, 0.1),
        ), start=1):
            ttk.Label(encoding, text=label).grid(row=0, column=col * 2, padx=(0, 6))
            spin = ttk.Spinbox(encoding, from_=low, to=high, increment=step, textvariable=var, font=self.font, width=6)
            spin.grid(row=0, column=col * 2 + 1, sticky="w", padx=(0, 8))
            if var is self.volume_var:
                self.volume_spin = spin
        ttk.Label(encoding, text="预设").grid(row=0, column=8, padx=(0, 6))
        ttk.Combobox(encoding, textvariable=self.preset_var, values=PRESETS, state="readonly",
                     font=self.font, width=10).grid(row=0, column=9, sticky="w", padx=(0, 10))
        ttk.Checkbutton(encoding, text="静音", variable=self.mute_var).grid(row=0, column=10, padx=(0, 12))
        ttk.Checkbutton(encoding, text="递归子目录", variable=self.recursive_var).grid(row=0, column=11)

        self.tabs = ttk.Notebook(root)
        self.tabs.grid(row=4, column=0, sticky="nsew")
        tasks = ttk.Frame(self.tabs)
        self.tasks_tab = tasks
        self.tabs.add(tasks, text="任务列表")
        tasks.columnconfigure(0, weight=1)
        tasks.rowconfigure(0, weight=1)
        columns = (
            ("name", "源视频", 220), ("source", "原时长", 100), ("target", "输出时长", 100),
            ("speed", "倍速", 80), ("encoder", "编码器", 84), ("progress", "进度", 70), ("state", "状态", 85),
            ("detail", "输出文件 / 原因", 235),
        )
        self.table = ttk.Treeview(tasks, columns=[key for key, _, _ in columns], show="headings", height=5,
                                  selectmode="browse")
        for key, label, width in columns:
            stretchy = key in ("name", "detail")
            anchor = "w" if stretchy else "center"
            self.table.heading(key, text=label, anchor=anchor)
            self.table.column(key, anchor=anchor, width=width, minwidth=105 if stretchy else width, stretch=stretchy)
        self.table.grid(row=0, column=0, sticky="nsew")
        for state, color in ((JobState.COMPLETE, "#00664c"), (JobState.ENCODING, "#125bb0"),
                             (JobState.FAILED, "#ab3526"), (JobState.CANCELLED, "#805200")):
            self.table.tag_configure(state.value, foreground=color)
        self._add_scrollbar(tasks, self.table)

        self.history_panel = HistoryPanel(self.tabs, self.history, self._update_retry_button, self.font)
        self.tabs.add(self.history_panel, text="批量历史")
        logs = ttk.Frame(self.tabs)
        self.logs_tab = logs
        self.tabs.add(logs, text="运行日志")
        logs.columnconfigure(0, weight=1)
        logs.rowconfigure(0, weight=1)
        self.log_text = tk.Text(logs, wrap="word", font=self.font, height=6, borderwidth=0, padx=10, pady=6,
                                background="white", foreground="#283f53")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        self._add_scrollbar(logs, self.log_text)
        ttk.Button(logs, text="清空日志", command=self.clear_log).grid(row=1, column=0, sticky="e", pady=4)

        status = self.status_frame = ttk.Frame(root)
        status.grid(row=5, column=0, sticky="ew", pady=(10, 6))
        status.columnconfigure(0, weight=1)
        ttk.Label(status, textvariable=self.status_var, width=1).grid(row=0, column=0, sticky="ew")
        ttk.Label(status, textvariable=self.eta_var, style="Hint.TLabel").grid(row=0, column=1, sticky="e")
        progress = self.progress_frame = ttk.Frame(root)
        progress.grid(row=6, column=0, sticky="ew", pady=(0, 12))
        progress.columnconfigure((1, 3), weight=1, uniform="progress")
        ttk.Label(progress, textvariable=self.current_label, width=17).grid(row=0, column=0, sticky="w")
        self.current_progress = ttk.Progressbar(progress)
        self.current_progress.grid(row=0, column=1, sticky="ew")
        ttk.Label(progress, textvariable=self.overall_label, width=22).grid(row=0, column=2, padx=(22, 0))
        self.overall_progress = ttk.Progressbar(progress)
        self.overall_progress.grid(row=0, column=3, sticky="ew")

        actions = ttk.Frame(root)
        actions.grid(row=7, column=0, sticky="ew")
        self.scan_button = ttk.Button(actions, text="扫描预览", command=self.scan_files)
        self.scan_button.pack(side="left")
        self.file_count_label = ttk.Label(actions, textvariable=self.file_count_var, style="Hint.TLabel")
        self.file_count_label.pack(side="left", padx=12)
        self.retry_button = ttk.Button(actions, text="重试选中项", command=self.retry_selected, state="disabled")
        self.retry_button.pack(side="left", padx=(4, 0))
        self.table.bind("<<TreeviewSelect>>", self._update_retry_button)
        self.tabs.bind("<<NotebookTabChanged>>", self._tab_changed)
        self.start_button = ttk.Button(actions, text="开始转码", style="Primary.TButton", command=self.start_transcode)
        self.start_button.pack(side="right")
        self.cancel_button = ttk.Button(actions, text="取消", command=self.cancel_transcode, state="disabled")
        self.cancel_button.pack(side="right", padx=8)
        preview = ttk.Checkbutton(actions, text="仅预览命令", variable=self.dry_run_var)
        preview.pack(side="right", padx=6)
        self.editors = [self.scan_button, self.start_button, preview]
        for frame in (paths, options, encoding):
            self.editors.extend(widget for widget in frame.winfo_children() if not isinstance(widget, ttk.Label))

    @staticmethod
    def _add_scrollbar(frame: ttk.Frame, widget: tk.Text | ttk.Treeview) -> None:
        scroll = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        widget.configure(yscrollcommand=scroll.set)

    def make_config(self) -> TranscodeConfig:
        auto = self.auto_speed_var.get()
        target_mode = self.target_mode_var.get() if auto else "fixed"
        try:
            fps = int(self.fps_var.get())
            crf = int(self.crf_var.get())
        except ValueError as exc:
            raise ValueError("帧率和画质值必须为整数。") from exc
        try:
            speed = 1.0 if auto else self.speed_var.get()
            config = TranscodeConfig(
                input_dir=parse_folder(self.input_dir_var.get()),
                output_dir=parse_folder(self.output_dir_var.get()),
                fps=fps,
                crf=crf,
                preset=self.preset_var.get(),
                recursive=self.recursive_var.get(),
                dry_run=self.dry_run_var.get(),
                speed=speed,
                mute=self.mute_var.get(),
                volume=1.0 if self.mute_var.get() or speed == 0 else self.volume_var.get(),
                freeze_duration=self.freeze_duration_var.get() if speed == 0 else 5.0,
                target_duration=self.target_duration_var.get() if auto and target_mode == "fixed" else None,
                target_mode=target_mode,
                encoder=self.encoder_var.get(),
            )
        except tk.TclError as exc:
            raise ValueError("请检查倍速、时长和音量是否为有效数字。") from exc
        validate_config(config)
        return config

    def _update_speed_controls(self, *args: str) -> None:
        if self.worker_thread:
            return
        if args and args[0] in (str(self.auto_speed_var), str(self.target_mode_var), str(self.fps_var)):
            self.computed_duration_var.set("待扫描")
        auto = self.auto_speed_var.get()
        try:
            freeze = not auto and self.speed_var.get() == 0
        except tk.TclError:
            freeze = False
        for widget in (self.speed_spin, self.speed_scale):
            widget.state(["disabled" if auto else "!disabled"])
        adaptive = auto and self.target_mode_var.get() != "fixed"
        self.target_mode_box.state(["!disabled" if auto else "disabled"])
        self.target_duration_entry.configure(
            textvariable=self.computed_duration_var if adaptive else self.target_duration_var
        )
        self.target_duration_entry.state(["!disabled" if auto and not adaptive else "disabled"])
        self.freeze_duration_spin.state(["!disabled" if freeze else "disabled"])
        self.volume_spin.state(["disabled" if self.mute_var.get() or freeze else "!disabled"])
        self.start_button.configure(text="预览命令" if self.dry_run_var.get() else "开始转码")
        self._update_retry_button()
        if self.active_config and self.active_config.dry_run and self.scanned and not self.retrying:
            try:
                config = self.make_config()
                # Muting can make a previously rejected audio track irrelevant.
                if config.mute == self.active_config.mute or len(self.scanned) == len(self.rows):
                    config = resolve_duration(config, self.scanned.values(), require_checked=True)
            except ValueError:
                return
            if adaptive:
                target = f"{config.target_frames / config.fps:.6g}" if config.target_frames else "待扫描"
                self.computed_duration_var.set(target)
            for source, video in self.scanned.items():
                self._show_timing(self.rows[source], video, config)

    def _update_tab_layout(self) -> None:
        # Leave room for the task rows and full paths on small screens.
        if self.tabs.select() == str(self.history_panel) and not self.worker_thread:
            self.progress_frame.grid_remove()
            self.status_frame.grid_remove()
            self.file_count_label.configure(textvariable=self.history_panel.file_count)
        else:
            self.progress_frame.grid()
            self.status_frame.grid()
            self.file_count_label.configure(textvariable=self.file_count_var)

    def _tab_changed(self, _event=None) -> None:
        self._update_tab_layout()
        if self.tabs.select() == str(self.history_panel):
            self.after_idle(self.history_panel.refresh)
            self.folder_hint.set("历史页的打开目录和重试操作使用所选批次的原始设置。")
        elif self.retrying:
            self.folder_hint.set(self._retry_folder_hint)
        else:
            self.folder_hint.set(self._normal_folder_hint)
        self._update_retry_button()

    def _live_retry(self) -> Retry | None:
        selection = self.table.selection()
        if not selection:
            return None
        return next((retry for path, retry in self.retries.items() if self.rows.get(path) == selection[0]), None)

    def _update_retry_button(self, _event=None) -> None:
        tab = self.tabs.select()
        task = self.history_panel.selected
        enabled = not self.worker_thread and (
            (tab == str(self.history_panel) and task and task.retryable)
            or (tab == str(self.tasks_tab) and self._live_retry())
        )
        self.retry_button.configure(text="预览重试" if self.dry_run_var.get() else "重试选中项")
        self.retry_button.state(["!disabled" if enabled else "disabled"])

    def retry_selected(self) -> None:
        if self.worker_thread:
            return
        try:
            if self.tabs.select() == str(self.history_panel):
                task = self.history_panel.selected
                if not task or not task.retryable:
                    return
                retry = self.history.retry(task.id)
            else:
                retry = self._live_retry()
                if not retry:
                    return
                if retry.task_id is not None:
                    retry = self.history.retry(retry.task_id)
            if not retry.source.is_file():
                raise ValueError(f"请先将修复后的原片放回原位置：{retry.source}")
        except STORAGE_ERRORS as exc:
            self.status_var.set(f"无法重试 · {exc}")
            self.status_frame.grid()
            self._log(f"[RETRY] {exc}")
            return
        config = replace(retry.config, dry_run=self.dry_run_var.get())
        self._start_batch(scan_only=False, retry=replace(retry, config=config))

    def choose_input_dir(self) -> None:
        directory = filedialog.askdirectory(title="选择输入目录")
        if directory:
            self.input_dir_var.set(directory)
            self.scan_files()

    def choose_output_dir(self) -> None:
        directory = filedialog.askdirectory(title="选择输出目录")
        if directory:
            self.output_dir_var.set(directory)

    def _displayed_batch_config(self) -> TranscodeConfig | None:
        if self.tabs.select() == str(self.history_panel):
            batch = self.history_panel.current_batch
            return batch.config if batch else None
        return self.active_config if self.retrying else None

    def open_output_dir(self) -> None:
        batch = self._displayed_batch_config()
        value = str(batch.output_dir) if batch else self.output_dir_var.get()
        self._open_folder(value, existing_only=batch is not None)

    def open_processed_dir(self) -> None:
        batch = self._displayed_batch_config()
        value = str(batch.input_dir) if batch else self.input_dir_var.get()
        self._open_folder(value, archive=True, existing_only=batch is not None)

    def _open_folder(self, value: str, archive: bool = False, existing_only: bool = False) -> None:
        try:
            directory = parse_folder(value)
            if archive:
                directory = processed_dir_for(directory)
            if existing_only:
                if not directory.is_dir():
                    raise ValueError(f"原批次目录不存在：{directory}")
            else:
                directory.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(directory)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(directory)])
        except (ValueError, OSError) as exc:
            messagebox.showerror("打开失败", str(exc), parent=self)

    def _reset_preview(self, *_args: str) -> None:
        self.table.delete(*self.table.get_children())
        self.rows.clear()
        self.scanned.clear()
        self.retries.clear()
        self.retrying = False
        self.computed_duration_var.set("待扫描")
        if self.tabs.select() != str(self.history_panel):
            self.folder_hint.set(self._normal_folder_hint)
        self._update_retry_button()
        self.completed = 0
        self.active_config = None
        self.file_count_var.set("0 个视频")
        self.eta_var.set("")
        self.current_label.set("当前视频   0%")
        self.overall_label.set("总体进度   0 / 0")
        self.current_progress["value"] = self.overall_progress["value"] = 0
        self.status_var.set("点击「扫描预览」查看视频列表。")

    def scan_files(self) -> None:
        self._start_batch(scan_only=True)

    def start_transcode(self) -> None:
        self._start_batch(scan_only=False)

    def _start_batch(self, scan_only: bool, retry: Retry | None = None) -> None:
        if self.worker_thread:
            return
        try:
            config = retry.config if retry else self.make_config()
            validate_folders(config)
        except (ValueError, OSError) as exc:
            messagebox.showerror("参数错误", str(exc), parent=self)
            return

        if not retry:
            self._save_settings()
        if scan_only:
            # A duration-only scan does not need to start a GPU session.
            config = replace(config, dry_run=True, encoder="cpu")
        cached = {} if retry else self.scanned.copy()
        self._reset_preview()
        self.active_config = config
        self.scan_only = scan_only
        self.retrying = retry is not None
        self.cancel_event.clear()
        self.started_at = time.monotonic()
        self.tabs.select(self.logs_tab if config.dry_run and not scan_only else self.tasks_tab)
        if retry:
            self.folder_hint.set(self._retry_folder_hint)
            self.status_var.set(f"正在按原批次设置重试 · {retry.source.name}")
            self._log(f"[RETRY] 按原批次设置单独重试：{retry.source}")
            if config.target_frames:
                self.computed_duration_var.set(f"{config.target_frames / config.fps:.6g}")
        elif config.encoder != "cpu":
            self.status_var.set("正在扫描视频并检测硬件编码器…")
        else:
            self.status_var.set("正在扫描输入目录…")
        for widget in self.editors:
            widget.state(["disabled"])
        self.retry_button.state(["disabled"])
        self.cancel_button.state(["!disabled"])

        def worker() -> None:
            try:
                run = self.history.run(
                    retry or config,
                    log=self.log_queue.put,
                    should_cancel=self.cancel_event.is_set,
                    on_progress=self.log_queue.put,
                    scanned=cached,
                    preview_both_targets=config.dry_run and not retry,
                )
                finished = BatchFinished(run.results, retries=run.retries, warning=run.warning)
            except Exception as exc:
                finished = BatchFinished([], str(exc))
            self.log_queue.put(finished)

        self.worker_thread = threading.Thread(target=worker, name="transcode-batch")
        self.worker_thread.start()

    def _show_timing(self, row: str, video: ScannedVideo, config: TranscodeConfig) -> None:
        self.table.set(row, "source", format_duration(video.info.duration))
        try:
            timing = timing_for(config, video.info.duration)
        except ValueError:
            self.table.set(row, "target", "—")
            self.table.set(row, "speed", "—")
            return
        self.table.set(row, "target", format_duration(timing.duration))
        self.table.set(row, "speed", f"{timing.speed:.5g}×" if timing.speed else "静帧")

    def _show_progress(self, event: JobUpdate) -> None:
        config = self.active_config
        assert config is not None
        path, state = event.source, event.state
        if state == JobState.WAITING:
            relative = path.relative_to(config.input_dir)
            row = self.table.insert("", "end", values=(str(relative), "—", "—", "—", "—", "—", state.value, ""))
            self.rows[path] = row
            self.file_count_var.set(f"{len(self.rows)} 个视频")
            if event.video:
                self._show_timing(row, event.video, config)
            return

        row = self.rows[path]
        if config.target_mode != "fixed" and event.target_duration is not None:
            config = replace(config, target_duration=event.target_duration, target_mode="fixed")
            self.active_config = config
            self.computed_duration_var.set(f"{config.target_frames / config.fps:.6g}")
            for source, video in self.scanned.items():
                self._show_timing(self.rows[source], video, config)
        if event.video and event.video != self.scanned.get(path):
            self.scanned[path] = event.video
            self._show_timing(row, event.video, config)
        analyzing = state in (JobState.ANALYZING, JobState.VALIDATING)
        if event.video is None and (state == JobState.FAILED or (analyzing and event.detail)):
            self.scanned.pop(path, None)
            for column in ("source", "target", "speed"):
                self.table.set(row, column, "—")
        if analyzing:
            if event.detail:
                self.table.item(row, tags=(JobState.FAILED.value,))
                self.table.set(row, "state", "原片校验失败" if state == JobState.VALIDATING else "读取失败")
                self.table.set(row, "detail", event.detail)
            else:
                self.table.set(row, "state", "已读取" if event.video else state.value)
            self.table.see(row)
            self.current_label.set(state.value)
            self.current_progress["value"] = event.fraction * 100
            if not self.cancel_event.is_set():
                self.status_var.set(f"{state.value} · {path.name}")
            return
        if event.encoder and not self.scan_only:
            self.table.set(row, "encoder", event.encoder.upper())
        if event.output_duration is not None:
            self.table.set(row, "target", format_duration(event.output_duration))
        label = "待转码" if self.scan_only and state == JobState.PREVIEW else state.value
        self.table.item(row, tags=(state.value,))
        self.table.set(row, "state", label)
        if event.detail and not (self.scan_only and state == JobState.PREVIEW):
            self.table.set(row, "detail", event.detail)
        if state == JobState.READING:
            self.table.see(row)

        percent = round(event.fraction * 100)
        if not config.dry_run and state != JobState.CANCELLED:
            self.table.set(row, "progress", "—" if state == JobState.FAILED else f"{percent}%")
        stage = "读取进度" if config.dry_run else "当前视频"
        self.current_label.set(f"{stage}   {percent}%")
        self.current_progress["value"] = percent
        total = len(self.rows)
        done = state in (JobState.PREVIEW, JobState.COMPLETE, JobState.SKIPPED, JobState.FAILED)
        if done:
            self.completed += 1
        fraction = (self.completed + (0 if done else event.fraction)) / total
        self.overall_progress["value"] = fraction * 100
        self.overall_label.set(f"总体进度   {self.completed} / {total}")
        if not self.cancel_event.is_set():
            self.status_var.set(f"{label}  ·  {path.name}")
        elapsed = time.monotonic() - self.started_at
        if elapsed >= 1 and 0 < fraction < 1:
            remaining = max(1, round(elapsed * (1 - fraction) / fraction))
            self.eta_var.set(f"预计剩余 {format_duration(remaining)}")

    def _finish_batch(self, event: BatchFinished) -> None:
        assert self.active_config is not None
        self.worker_thread = None
        self.retries = event.retries
        self._update_tab_layout()
        self.eta_var.set("")
        cancelled = self.cancel_event.is_set() and (not self.rows or self.completed < len(self.rows))
        if event.error or cancelled or any(result.disk_full for result in event.results):
            for row in self.rows.values():
                if self.table.set(row, "state") in (
                    JobState.WAITING, JobState.ANALYZING, JobState.VALIDATING, "已读取",
                    JobState.READING, JobState.ENCODING, JobState.CHECKING,
                ):
                    self.table.set(row, "state", "未处理")
        if event.error:
            self.status_var.set(f"任务失败 · {event.error}")
            self._log(f"[ERROR] {event.error}")
        elif self.scan_only and event.results and not cancelled:
            ready = sum(result.ok for result in event.results)
            self.status_var.set(f"扫描完成 · 可转码 {ready} 个，读取失败 {len(event.results) - ready} 个")
        else:
            self.status_var.set(batch_summary(event.results, self.active_config.dry_run, cancelled))
        if event.warning:
            self.status_var.set(f"{self.status_var.get()} · 历史未完整保存，请查看日志")
        elif self.retries:
            self.status_var.set(f"{self.status_var.get()} · 可选中失败项单独重试")
        if event.results and not cancelled and not event.error:
            if self.active_config.dry_run:
                self.current_progress["value"] = 100
                self.current_label.set("读取完成")
            elif not event.results[-1].ok:
                self.current_label.set("当前项失败")
            if self.retrying:
                self.status_var.set(f"单项重试 · {self.status_var.get()}")
        if self.tabs.select() == str(self.history_panel):
            self.history_panel.refresh()
        if self.closing:
            self.destroy()
            return
        self.cancel_button.state(["disabled"])
        for widget in self.editors:
            widget.state(["!disabled"])
        self._update_speed_controls()

    def cancel_transcode(self) -> None:
        self.cancel_event.set()
        self.cancel_button.state(["disabled"])
        self.status_var.set("正在取消并清理临时文件…")

    def close(self) -> None:
        self._save_settings()
        if self.worker_thread:
            self.closing = True
            self.cancel_transcode()
        else:
            self.destroy()

    def destroy(self) -> None:
        if self.poll_id:
            self.after_cancel(self.poll_id)
        super().destroy()

    def clear_log(self) -> None:
        self.log_text.delete("1.0", tk.END)

    def _log(self, message: str) -> None:
        self.log_text.insert(tk.END, message + "\n")
        if int(self.log_text.index(tk.END).split(".")[0]) > 2500:
            self.log_text.delete("1.0", "501.0")
        self.log_text.see(tk.END)

    def _drain_log_queue(self) -> None:
        self.poll_id = None
        try:
            for _ in range(150):
                event = self.log_queue.get_nowait()
                if isinstance(event, JobUpdate):
                    self._show_progress(event)
                elif isinstance(event, BatchFinished):
                    self._finish_batch(event)
                    if self.closing:
                        return
                elif not (self.scan_only and event.startswith("[DRY-RUN]")):
                    self._log(event)
        except queue.Empty:
            pass
        self.poll_id = self.after(60, self._drain_log_queue)


def main() -> None:
    app = VideoTranscoderGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
