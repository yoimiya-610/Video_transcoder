from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

from .core import JobState
from .encoders import ENCODERS
from .history import STORAGE_ERRORS, Batch, History, Task


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    minutes, millis = divmod(round(seconds * 1000), 60_000)
    hours, minutes = divmod(minutes, 60)
    value = f"{minutes:02d}:{millis / 1000:06.3f}".rstrip("0").rstrip(".")
    return f"{hours}:{value}" if hours else value


class HistoryPanel(ttk.Frame):
    PAGE_SIZE = 20

    def __init__(self, parent: ttk.Notebook, history: History, on_select: Callable[[], None], font: tuple):
        super().__init__(parent)
        self.history = history
        self.on_select = on_select
        self.batches: list[Batch] = []
        self.current_batch: Batch | None = None
        self._pages: list[int | None] = [None]
        self.items: dict[str, Task] = {}
        self.file_count = tk.StringVar(master=self, value="0 项记录")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(6, 7))
        bar.columnconfigure(1, weight=1)
        ttk.Label(bar, text="选择批次").grid(row=0, column=0, padx=(3, 9))
        self.batch_label = tk.StringVar(master=self)
        self.picker = ttk.Menubutton(bar, textvariable=self.batch_label, width=1, style="Batch.TMenubutton")
        self.menu = tk.Menu(self.picker, tearoff=False, font=font)
        self.picker.configure(menu=self.menu)
        self.picker.grid(row=0, column=1, sticky="ew")
        self.newer = ttk.Button(bar, text="较新", width=5, command=self._newer)
        self.newer.grid(row=0, column=2, padx=(8, 0))
        self.older = ttk.Button(bar, text="较早", width=5, command=self._older)
        self.older.grid(row=0, column=3, padx=(5, 0))
        ttk.Button(bar, text="刷新", width=5, command=self.refresh).grid(row=0, column=4, padx=(5, 0))
        columns = (
            ("id", "任务号", 65), ("name", "源视频", 185), ("source", "原时长", 95),
            ("target", "输出时长", 95), ("speed", "倍速", 75), ("encoder", "编码器", 86),
            ("state", "状态", 95), ("detail", "输出文件 / 原因", 230),
        )
        self.table = ttk.Treeview(self, columns=[key for key, *_ in columns], show="headings",
                                  height=3, selectmode="browse")
        for key, label, width in columns:
            flexible = key in ("name", "detail")
            anchor = "w" if flexible else "center"
            self.table.heading(key, text=label, anchor=anchor)
            self.table.column(key, width=width, minwidth=85 if flexible else width, stretch=flexible, anchor=anchor)
        self.table.tag_configure("failure", foreground="#ab3526")
        self.table.tag_configure("success", foreground="#00664c")
        self.table.grid(row=1, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.table.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scroll.set)
        self.table.bind("<<TreeviewSelect>>", self._select)
        self.details = tk.Text(self, width=1, height=3, font=font, wrap="char", state="disabled",
                               relief="flat", padx=8, pady=3, background="#eaf0f5", foreground="#283f53")
        self.details.grid(row=2, column=0, sticky="ew", pady=(5, 0))
        details_scroll = ttk.Scrollbar(self, orient="vertical", command=self.details.yview)
        details_scroll.grid(row=2, column=1, sticky="ns", pady=(5, 0))
        self.details.configure(yscrollcommand=details_scroll.set)

    def _describe(self, text: str) -> None:
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", text)
        self.details.configure(state="disabled")

    @property
    def selected(self) -> Task | None:
        selection = self.table.selection()
        return self.items.get(selection[0]) if selection else None

    def _select(self, _event=None) -> None:
        task = self.selected
        if task:
            paths = [f"原片   {task.source}"]
            if task.destination:
                paths.append(f"成片   {task.destination}")
            if task.archived:
                paths.append(f"归档   {task.archived}")
            if task.retryable:
                paths.append("修复原片后，点击「重试选中项」可按原批次参数单独重试。")
            if not task.destination:
                paths.append(task.message.removeprefix(f"[FAIL] {task.source}，"))
            self._describe("\n".join(paths))
        self.on_select()

    def _clear(self) -> None:
        self.table.delete(*self.table.get_children())
        self.items.clear()
        self.file_count.set("0 项记录")
        self.on_select()

    def refresh(self) -> None:
        self._pages = [None]
        self._load_page()

    def _older(self) -> None:
        if self.batches:
            self._pages.append(self.batches[-1].id)
            self._load_page()

    def _newer(self) -> None:
        if len(self._pages) > 1:
            self._pages.pop()
            self._load_page()

    def _load_page(self) -> None:
        self._clear()
        self.batches.clear()
        self.current_batch = None
        self.menu.delete(0, "end")
        self.batch_label.set("暂无记录")
        self.picker.state(["disabled"])
        self.newer.state(["!disabled" if len(self._pages) > 1 else "disabled"])
        self.older.state(["disabled"])
        try:
            page = self.history.batches(before=self._pages[-1], limit=self.PAGE_SIZE + 1)
        except STORAGE_ERRORS as exc:
            self._describe(f"无法读取批次记录：{exc}")
            return
        if not page:
            self._describe("暂无转码记录。完成实际转码后，可在这里查看每批结果并单独重试失败项。")
            return
        if len(page) > self.PAGE_SIZE:
            self.older.state(["!disabled"])
        self.batches = page[:self.PAGE_SIZE]
        for batch in self.batches:
            self.menu.add_command(label=batch.label, command=lambda item=batch: self.show_batch(item))
        self.picker.state(["!disabled"])
        self.show_batch(self.batches[0])

    def show_batch(self, batch: Batch) -> None:
        self._clear()
        self.current_batch = batch
        self.batch_label.set(batch.label)
        try:
            tasks = self.history.tasks(batch.id)
        except STORAGE_ERRORS as exc:
            self._describe(f"无法读取任务记录：{exc}")
            return
        for task in tasks:
            name = task.source
            if name.is_relative_to(batch.config.input_dir):
                name = name.relative_to(batch.config.input_dir)
            state = "已补转" if task.resolved else task.state.value
            tag = "failure" if task.retryable else "success" if task.state == JobState.COMPLETE else ""
            speed = "—" if task.speed is None else (f"{task.speed:.5g}×" if task.speed else "静帧")
            detail = task.destination.name if task.destination else task.message.removeprefix(f"[FAIL] {task.source}，")
            row = self.table.insert("", "end", tags=(tag,), values=(
                f"#{task.id}", str(name), format_duration(task.source_duration), format_duration(task.output_duration),
                speed, task.encoder.upper() or "—", state, detail,
            ))
            self.items[row] = task
        cfg = batch.config
        counts = f"已记录 {len(tasks)} / {batch.total} 项"
        self.file_count.set(f"{len(tasks)} 项记录")
        self._describe(
            f"{counts}   ·   {cfg.fps} FPS   ·   画质 {cfg.crf}   ·   {cfg.preset}   ·   "
            f"{ENCODERS[cfg.encoder]}   ·   选择任务可查看路径和失败原因\n"
            f"输入   {cfg.input_dir}\n输出   {cfg.output_dir}"
        )
