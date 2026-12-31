"""Local, per-file batch history shared by the desktop and command line tools."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping

from .core import (
    TARGET_MODES,
    JobState,
    ProgressCallback,
    ScannedVideo,
    TranscodeConfig,
    TranscodeResult,
    batch_summary,
    transcode_batch,
    validate_config,
)
from .media import CancelCheck


HISTORY_NAME = ".transcoder-history.sqlite3"
STORAGE_ERRORS = (OSError, sqlite3.Error, ValueError, TypeError, KeyError)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY, started TEXT NOT NULL, finished TEXT, summary TEXT NOT NULL,
    total INTEGER NOT NULL, config TEXT NOT NULL, target REAL, retry_of INTEGER
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY, batch_id INTEGER NOT NULL REFERENCES batches(id),
    source TEXT NOT NULL, destination TEXT, archived TEXT, state TEXT NOT NULL,
    message TEXT NOT NULL, encoder TEXT NOT NULL, source_duration REAL, output_duration REAL, speed REAL
);
CREATE INDEX IF NOT EXISTS tasks_by_batch ON tasks(batch_id);
CREATE INDEX IF NOT EXISTS batches_by_retry ON batches(retry_of) WHERE retry_of IS NOT NULL;
"""


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _settings(config: TranscodeConfig) -> str:
    data = asdict(config)
    for folder in ("input_dir", "output_dir"):
        data[folder] = str(data[folder].absolute())
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


def _restore(value: str) -> TranscodeConfig:
    data = json.loads(value)
    for name in ("input_dir", "output_dir"):
        data[name] = Path(data[name])
        if not data[name].is_absolute():
            raise ValueError("历史记录中的目录无效。")
    config = TranscodeConfig(**data)
    validate_config(config)
    return config


@dataclass(frozen=True)
class Batch:
    id: int
    started: str
    finished: str | None
    summary: str
    total: int
    config: TranscodeConfig
    target: float | None
    retry_of: int | None

    @property
    def label(self) -> str:
        if self.config.target_mode != "fixed" or self.target is not None:
            mode = TARGET_MODES[self.config.target_mode]
            if self.target is not None:
                mode += f" {self.target:.6g} 秒"
        elif self.config.speed == 0:
            mode = f"静帧 {self.config.freeze_duration:g} 秒"
        else:
            mode = f"手动 {self.config.speed:g}×"
        parent = f" · 重试任务 #{self.retry_of}" if self.retry_of else ""
        return f"#{self.id}   {self.started[:19].replace('T', ' ')}   {mode} · {self.summary}{parent}"


@dataclass(frozen=True)
class Task:
    id: int
    batch_id: int
    source: Path
    destination: Path | None
    archived: Path | None
    state: JobState
    message: str
    encoder: str
    source_duration: float | None
    output_duration: float | None
    speed: float | None
    resolved: bool

    @property
    def retryable(self) -> bool:
        return self.state == JobState.FAILED and not self.resolved


@dataclass(frozen=True)
class Retry:
    task_id: int | None
    source: Path
    config: TranscodeConfig


@dataclass
class Run:
    results: list[TranscodeResult] = field(default_factory=list)
    retries: dict[Path, Retry] = field(default_factory=dict)
    batch_id: int | None = None
    warning: str = ""


def _state(result: TranscodeResult) -> JobState:
    if result.cancelled:
        return JobState.CANCELLED
    if result.skipped:
        return JobState.SKIPPED
    return JobState.COMPLETE if result.ok else JobState.FAILED


class History:
    """Use short transactions so another process can read history while encoding."""

    def __init__(self, path: Path | None = None):
        self.path = path or Path.cwd() / HISTORY_NAME

    def _read(self, query: str, values: tuple = ()) -> list[sqlite3.Row]:
        if not self.path.exists():
            return []
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.5)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(query, values).fetchall()

    def batches(
        self, batch_id: int | None = None, *, before: int | None = None, limit: int | None = None
    ) -> list[Batch]:
        if batch_id is not None:
            rows = self._read("SELECT * FROM batches WHERE id = ?", (batch_id,))
        else:
            query = "SELECT * FROM batches"
            values = []
            if before is not None:
                query += " WHERE id < ?"
                values.append(before)
            query += " ORDER BY id DESC"
            if limit is not None:
                query += " LIMIT ?"
                values.append(limit)
            rows = self._read(query, tuple(values))
        batches = []
        for row in rows:
            data = dict(row)
            data["config"] = _restore(data["config"])
            batches.append(Batch(**data))
        return batches

    def tasks(self, batch_id: int | None = None, *, task_id: int | None = None) -> list[Task]:
        if task_id is None and batch_id is None:
            raise ValueError("请指定批次或任务编号。")
        field_name = "id" if task_id is not None else "batch_id"
        # Walk explicit retry links in both directions. Retrying a failed retry or
        # its original task repairs the same chain. UNION also breaks any cycles.
        rows = self._read(
            f"""WITH RECURSIVE selected AS (
                    SELECT * FROM tasks WHERE {field_name} = ?
                ), related(origin, member) AS (
                    SELECT id, id FROM selected WHERE state = ?
                    UNION
                    SELECT r.origin, b.retry_of FROM related r
                    JOIN tasks t ON t.id = r.member JOIN batches b ON b.id = t.batch_id
                    WHERE b.retry_of IS NOT NULL
                    UNION
                    SELECT r.origin, t.id FROM related r
                    JOIN batches b ON b.retry_of = r.member JOIN tasks t ON t.batch_id = b.id
                )
                SELECT s.*, s.id IN (
                    SELECT r.origin FROM related r JOIN tasks t ON t.id = r.member WHERE t.state = ?
                ) AS resolved FROM selected s ORDER BY s.id""",
            (task_id if task_id is not None else batch_id, JobState.FAILED.value, JobState.COMPLETE.value),
        )
        tasks = []
        for row in rows:
            data = dict(row)
            data["state"] = JobState(data["state"])
            data["resolved"] = bool(data["resolved"]) and data["state"] == JobState.FAILED
            for name in ("source", "destination", "archived"):
                if data[name]:
                    data[name] = Path(data[name])
            tasks.append(Task(**data))
        return tasks

    def retry(self, task_id: int) -> Retry:
        rows = self.tasks(task_id=task_id)
        if not rows:
            raise ValueError(f"没有找到任务 #{task_id}。")
        task = rows[0]
        if not task.retryable:
            raise ValueError("只能重试尚未成功处理的失败任务。")
        batches = self.batches(task.batch_id)
        if not batches:
            raise ValueError("找不到该任务的原始批次。")
        batch = batches[0]
        config = batch.config
        if batch.target is not None:
            config = replace(config, target_mode="fixed", target_duration=batch.target)
        return Retry(task.id, task.source, config)

    def run(
        self,
        request: TranscodeConfig | Retry,
        *,
        log: Callable[[str], None] = print,
        should_cancel: CancelCheck = None,
        on_progress: ProgressCallback | None = None,
        scanned: Mapping[Path, ScannedVideo] | None = None,
        preview_both_targets: bool = False,
    ) -> Run:
        retry = request if isinstance(request, Retry) else None
        config = request.config if isinstance(request, Retry) else request
        started = _now()
        run = Run()
        resolved = config
        total = 0

        def write(query: str, values: tuple, *, initialize: bool = False) -> int | None:
            if run.warning or config.dry_run:
                return None
            try:
                with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
                    if initialize:
                        db.executescript(_SCHEMA)
                    return db.execute(query, values).lastrowid
            except (OSError, sqlite3.Error) as exc:
                run.warning = f"无法写入历史记录，转码仍会继续。{exc}"
                log(f"[HISTORY] {run.warning}")
                return None

        def plan(effective: TranscodeConfig, count: int) -> None:
            nonlocal resolved, total
            resolved, total = effective, count
            if config.dry_run:
                return
            target = effective.target_frames / effective.fps if effective.target_frames is not None else None
            run.batch_id = write(
                "INSERT INTO batches (started,summary,total,config,target,retry_of) VALUES (?,?,?,?,?,?)",
                (started, "尚未结束", total, _settings(config), target, retry.task_id if retry else None),
                initialize=True,
            )
            if run.batch_id:
                log(f"[HISTORY] 批次 #{run.batch_id}")

        def record(result: TranscodeResult) -> None:
            if config.dry_run:
                return
            state = _state(result)
            task_id = write(
                """INSERT INTO tasks (batch_id,source,destination,archived,state,message,encoder,
                   source_duration,output_duration,speed) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (run.batch_id, str(result.source.absolute()),
                 str(result.destination.absolute()) if result.ok else None,
                 str(result.archived.absolute()) if result.archived else None,
                 state.value, result.message, result.encoder, result.source_duration, result.output_duration, result.speed),
            )
            if state == JobState.FAILED:
                run.retries[result.source] = Retry(task_id, result.source.absolute(), resolved)
                if task_id:
                    log(f"[RETRY] 修复原片后可单独重试此任务：ppt-transcode --retry {task_id}")

        summary = "意外中断"
        try:
            run.results = transcode_batch(
                config, log=log, should_cancel=should_cancel, on_progress=on_progress, scanned=scanned,
                only_source=retry.source if retry else None, on_plan=plan, on_result=record,
                preview_both_targets=preview_both_targets,
            )
            summary = batch_summary(run.results, config.dry_run, cancelled=len(run.results) < total)
        except KeyboardInterrupt:
            summary = "已取消"
            raise
        finally:
            if run.batch_id:
                write("UPDATE batches SET finished = ?, summary = ? WHERE id = ?", (_now(), summary, run.batch_id))
        return run
