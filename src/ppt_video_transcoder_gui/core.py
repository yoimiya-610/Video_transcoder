from __future__ import annotations

import os
import shlex
import shutil
from concurrent.futures import CancelledError
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from errno import ENOSPC, EXDEV
from itertools import count
from math import isfinite
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping
from uuid import uuid4

import imageio_ffmpeg

from .encoders import ENCODERS, PRESETS, FailureKind, encoder_options, failure_kind, pixel_format, select_encoder
from .media import (
    CancelCheck, VideoInfo, check_cancel, is_ffmpeg_error, probe_video, run_subprocess_streaming, verify_decoding,
)


VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".m4v",
    ".webm",
    ".wmv",
    ".flv",
    ".mts",
    ".m2ts",
}


TARGET_MODES = {"fixed": "指定秒数", "longest": "按最长视频", "shortest": "按最短视频"}


@dataclass(frozen=True)
class TranscodeConfig:
    input_dir: Path
    output_dir: Path
    fps: int = 30
    crf: int = 20
    preset: str = "medium"
    overwrite: bool = False
    recursive: bool = False
    speed: float = 1.0
    mute: bool = False
    volume: float = 1.0
    dry_run: bool = False
    freeze_duration: float = 5.0
    target_duration: float | None = None
    target_mode: str = "fixed"
    encoder: str = "cpu"

    @property
    def target_frames(self) -> int | None:
        if self.target_duration is None:
            return None
        return max(1, round(self.target_duration * self.fps))


@dataclass(frozen=True)
class TranscodeResult:
    source: Path
    destination: Path
    ok: bool
    skipped: bool = False
    message: str = ""
    cancelled: bool = False
    archived: Path | None = None
    encoder: str = ""
    source_duration: float | None = None
    output_duration: float | None = None
    speed: float | None = None
    disk_full: bool = False


@dataclass(frozen=True)
class ScannedVideo:
    info: VideoInfo
    signature: tuple[int, int, int, int]
    video_checked: bool = False
    audio_checked: bool = False

    def checked_for(self, mute: bool) -> bool:
        return self.video_checked and (mute or self.audio_checked)


@dataclass(frozen=True)
class Timing:
    speed: float
    frames: int
    duration: float


class JobState(StrEnum):
    WAITING = "等待中"
    ANALYZING = "分析时长"
    VALIDATING = "校验原片"
    READING = "读取中"
    ENCODING = "转码中"
    CHECKING = "校验中"
    PREVIEW = "已预览"
    COMPLETE = "已完成"
    SKIPPED = "已跳过"
    FAILED = "失败"
    CANCELLED = "已取消"


@dataclass(frozen=True)
class JobUpdate:
    source: Path
    state: JobState
    fraction: float = 0.0
    video: ScannedVideo | None = None
    detail: str = ""
    output_duration: float | None = None
    encoder: str = ""
    target_duration: float | None = None


ProgressCallback = Callable[[JobUpdate], None]


def parse_folder(value: str) -> Path:
    if not value.strip():
        raise ValueError("文件夹路径不能为空。")
    return Path(value.strip()).expanduser().resolve()


def validate_config(config: TranscodeConfig) -> None:
    if config.encoder not in ENCODERS:
        raise ValueError("不支持的编码器。")
    if config.target_mode not in TARGET_MODES:
        raise ValueError("请选择指定秒数、按最长视频或按最短视频。")
    if config.target_mode != "fixed" and config.target_duration is not None:
        raise ValueError("按最长或最短视频统一时长时，不能同时指定秒数。")
    if not 1 <= config.fps <= 240:
        raise ValueError("帧率必须在 1 到 240 之间。")
    if not 1 <= config.crf <= 51:
        raise ValueError("画质参数必须在 1 到 51 之间。")
    if config.preset not in PRESETS:
        raise ValueError(f"编码预设必须是以下选项之一：{', '.join(PRESETS)}")
    if config.target_duration is None and not 0 <= config.speed <= 20:
        raise ValueError("手动倍速必须在 0 到 20 之间。")
    if not isfinite(config.volume) or config.volume < 0:
        raise ValueError("音量倍率必须是非负的有限数值。")
    for label, seconds in (("目标时长", config.target_duration), ("静帧时长", config.freeze_duration)):
        if seconds is None:
            continue
        if not isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{label}必须是大于 0 的有限秒数。")
        if seconds * config.fps > 2_147_483_647:
            raise ValueError(f"{label}超过了编码器支持的帧数范围。")


def resolve_duration(
    config: TranscodeConfig, videos: Iterable[ScannedVideo], *, require_checked: bool = False,
) -> TranscodeConfig:
    """Resolve a batch-wide choice once, before any successful source is moved."""
    if config.target_mode == "fixed":
        return config
    choose = max if config.target_mode == "longest" else min
    candidate = choose(videos, key=lambda video: video.info.duration, default=None)
    if candidate is None or (require_checked and not candidate.checked_for(config.mute)):
        return config
    resolved = replace(config, target_mode="fixed", target_duration=candidate.info.duration)
    validate_config(resolved)
    return resolved


def timing_for(config: TranscodeConfig, source_duration: float) -> Timing:
    if config.target_mode != "fixed":
        raise ValueError("需要先扫描批次内的视频时长。")
    frames = config.target_frames
    if frames is not None:
        duration = frames / config.fps
        return Timing(source_duration / duration, frames, duration)
    if config.speed == 0:
        frames = max(1, round(config.freeze_duration * config.fps))
    else:
        frame_count = source_duration / config.speed * config.fps
        if not isfinite(frame_count) or frame_count > 2_147_483_647:
            raise ValueError("预计输出帧数过大，请提高倍速。")
        frames = max(1, round(frame_count))
    return Timing(config.speed, frames, frames / config.fps)


def processed_dir_for(input_dir: Path) -> Path:
    return input_dir.resolve().parent / "processed"


def validate_folders(config: TranscodeConfig) -> None:
    source = config.input_dir.resolve()
    output = config.output_dir.resolve()
    archive = processed_dir_for(source).resolve()
    if len({source, output, archive}) != 3:
        raise ValueError("输入、输出和归档文件夹必须是不同的目录。")
    for folder in (source, output, archive):
        if folder.exists() and not folder.is_dir():
            raise ValueError(f"需要文件夹路径，当前指向文件：{folder}")


def iter_video_files(
    input_dir: Path, recursive: bool, *, excluded_dirs: Iterable[Path] = (), should_cancel: CancelCheck = None
) -> list[Path]:
    if not input_dir.exists():
        return []
    excluded = {directory.resolve() for directory in excluded_dirs}
    files = []
    for directory, subdirs, names in input_dir.walk():
        check_cancel(should_cancel)
        # Prune output trees before walking them, including earlier batches.
        subdirs[:] = [
            name for name in subdirs
            if not (directory / name).is_junction() and (directory / name).resolve() not in excluded
        ]
        for name in names:
            file = directory / name
            if file.suffix.lower() in VIDEO_EXTENSIONS and file.is_file() and not file.is_symlink():
                files.append(file)
        if not recursive:
            break
    return sorted(files)


def output_path_for(src: Path, config: TranscodeConfig) -> Path:
    directory = config.output_dir
    if config.recursive:
        directory /= src.relative_to(config.input_dir).parent
    return directory / f"{datetime.now():%Y%m%d_%H%M%S}.mp4"


def _name_candidates(destination: Path) -> Iterator[Path]:
    yield destination
    for index in count(1):
        yield destination.with_name(f"{destination.stem}_{index:02d}{destination.suffix}")


def _signature(source: Path) -> tuple[int, int, int, int]:
    stat = source.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _check_source(source: Path, video: ScannedVideo) -> None:
    if _signature(source) != video.signature or source.is_symlink():
        raise OSError("源文件已被替换或仍在写入，请等待文件稳定后重试。")


def _scan_video(ffmpeg: str, source: Path, cached: ScannedVideo | None, should_cancel: CancelCheck) -> ScannedVideo:
    signature = _signature(source)
    if source.is_symlink():
        raise OSError("不处理指向其他文件的符号链接。")
    if cached and cached.signature == signature:
        return cached
    video = ScannedVideo(probe_video(ffmpeg, source, should_cancel), signature)
    _check_source(source, video)
    return video


def _verify_candidate(
    ffmpeg: str, src: Path, video: ScannedVideo, mute: bool,
    should_cancel: CancelCheck, on_progress: ProgressCallback | None,
) -> ScannedVideo:
    def progress(fraction: float) -> None:
        if on_progress:
            on_progress(JobUpdate(src, JobState.VALIDATING, fraction))

    check_cancel(should_cancel)
    _check_source(src, video)
    if not video.checked_for(mute):
        progress(0.0)
        verify_decoding(ffmpeg, src, mute=mute, duration=video.info.duration,
                        should_cancel=should_cancel, progress=progress)
        _check_source(src, video)
        video = replace(video, video_checked=True, audio_checked=not mute)
        if on_progress:
            on_progress(JobUpdate(src, JobState.VALIDATING, 1.0, video=video))
    return video


@contextmanager
def _claim_source(source: Path, video: ScannedVideo) -> Iterator[None]:
    # Windows can accept two overlapping renames of the same file handle.
    # Use an exclusive, delete-on-close marker so even a crash releases the claim.
    if os.name == "nt":
        device, inode, _, _ = video.signature
        marker = source.with_name(f".transcode-{device:x}-{inode:x}.lock")
        try:
            handle = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY)
        except FileExistsError as exc:
            raise OSError("另一个转码任务正在处理此文件。") from exc
        try:
            yield
        finally:
            os.close(handle)
    else:
        import fcntl

        with source.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise OSError("另一个转码任务正在处理此文件。") from exc
            yield


def _check_writable(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if not shutil.disk_usage(folder).free:
        raise OSError(ENOSPC, "磁盘空间不足", str(folder))
    check = folder / f".write-test-{uuid4().hex}"
    with check.open("xb"):
        pass
    check.unlink()


def _move_to_available_path(
    source: Path, destination: Path, *, original: ScannedVideo | None = None, exact: bool = False
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    for candidate in _name_candidates(destination):
        try:
            # Windows rename refuses to overwrite a file. A single same-volume
            # rename makes the finished MP4 visible without an empty placeholder.
            if os.name == "nt":
                if original:
                    _check_source(source, original)
                try:
                    return source.rename(candidate)
                except OSError as exc:
                    if exc.errno != EXDEV:
                        raise
            # POSIX rename can overwrite. Reserve the name first in this case
            # and for copies between volumes.
            with candidate.open("xb"):
                pass
        except (FileExistsError, PermissionError) as exc:
            if exact or (isinstance(exc, PermissionError) and not candidate.is_dir()):
                raise
            continue
        try:
            if original:
                _check_source(source, original)
            try:
                source.replace(candidate)
            except OSError as exc:
                if exc.errno != EXDEV:
                    raise
                shutil.copy2(source, candidate)
                if original:
                    _check_source(source, original)
                source.unlink()
        except OSError:
            candidate.unlink(missing_ok=True)
            raise
        return candidate


def build_atempo_chain(speed: float) -> str:
    """
    Build a conservative FFmpeg atempo filter chain.

    atempo is safest when split into factors between 0.5 and 2.0:
        4.0  -> atempo=2,atempo=2
        0.25 -> atempo=0.5,atempo=0.5
    """
    if not isfinite(speed) or speed <= 0:
        raise ValueError("音频倍速必须大于 0。")

    factors: list[float] = []
    remaining = float(speed)

    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0

    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5

    factors.append(remaining)
    return ",".join(f"atempo={factor:.8g}" for factor in factors)


def _video_command(
    ffmpeg: str, src: Path, config: TranscodeConfig, filters: list[str]
) -> list[str]:
    # 4:2:0 needs even dimensions. Pad a single edge pixel instead of cropping.
    filters.extend(["pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0", f"format={pixel_format(config.encoder)}"])
    return [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "level+error",
        "-xerror", "-abort_on", "empty_output_stream", "-nostats", "-progress", "pipe:1",
        "-y" if config.overwrite else "-n",
        "-i", str(src), "-map", "0:V:0", "-map_chapters", "-1",
        "-vf", ",".join(filters), *encoder_options(config.encoder, config.preset, config.crf),
    ]


def build_normal_speed_command(
    ffmpeg: str,
    src: Path,
    dst: Path,
    config: TranscodeConfig,
    *,
    video_start: float = 0.0,
) -> list[str]:
    target_frames = config.target_frames
    video_filters = [
        "settb=AVTB",
        f"setpts=(PTS-STARTPTS)/{config.speed:.12g}",
        f"fps={config.fps}:start_time=0:eof_action=pass",
    ]
    if target_frames is not None:
        video_filters.extend([
            f"tpad=stop={target_frames}:stop_mode=clone",
            f"trim=end_frame={target_frames}",
        ])
    cmd = _video_command(ffmpeg, src, config, video_filters)

    if config.mute:
        cmd.append("-an")
    else:
        audio_filters: list[str] = []
        # Use the first visible video frame as time zero for every audio track.
        # Resampling pads late starts and cuts off audio before the picture.
        if video_start:
            audio_filters.append(f"asetpts=PTS-({video_start:.12g})/TB")
        if video_start or target_frames is not None or config.speed != 1.0:
            audio_filters.append("aresample=48000:first_pts=0")
        if config.speed != 1.0:
            audio_filters.append(build_atempo_chain(config.speed))
        if config.volume != 1.0:
            audio_filters.append(f"volume={config.volume:.8g}")
        if target_frames is not None:
            samples = target_frames * 48000 // config.fps
            audio_filters.extend(["apad", f"atrim=end_sample={samples}", "asetpts=N/SR/TB"])

        cmd.extend(["-map", "0:a?"])
        if audio_filters:
            cmd.extend(["-af", ",".join(audio_filters)])
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])

    if target_frames is not None:
        cmd.extend(["-movie_timescale", str(config.fps)])
    cmd.extend(["-movflags", "+faststart", "-f", "mp4", str(dst)])
    return cmd


def build_zero_speed_command(
    ffmpeg: str,
    src: Path,
    dst: Path,
    config: TranscodeConfig,
) -> list[str]:
    frames = max(1, round(config.freeze_duration * config.fps))
    cmd = _video_command(ffmpeg, src, config, [
        "trim=end_frame=1",
        f"loop=loop={frames - 1}:size=1:start=0",
        f"settb=1/{config.fps}",
        "setpts=N",
    ])
    cmd.extend([
        "-r", str(config.fps), "-frames:v", str(frames), "-an",
        "-movie_timescale", str(config.fps), "-movflags", "+faststart", "-f", "mp4", str(dst),
    ])
    return cmd


def build_ffmpeg_command(
    ffmpeg: str,
    src: Path,
    dst: Path,
    config: TranscodeConfig,
    *,
    auto_speed: float | None = None,
    video_start: float = 0.0,
) -> list[str]:
    validate_config(config)
    if config.encoder == "auto":
        raise ValueError("生成 FFmpeg 命令前必须先选择实际编码器。")
    if config.target_mode != "fixed":
        raise ValueError("生成 FFmpeg 命令前必须先确定目标时长。")
    if config.target_duration is not None:
        if auto_speed is None or not isfinite(auto_speed) or auto_speed <= 0:
            raise ValueError("自动倍速需要有效的源视频时长。")
        config = replace(config, speed=auto_speed)
    if config.speed == 0:
        return build_zero_speed_command(ffmpeg, src, dst, config)
    return build_normal_speed_command(ffmpeg, src, dst, config, video_start=video_start)


def command_to_text(cmd: Iterable[str]) -> str:
    if os.name == "nt":
        return "& " + " ".join("'" + part.replace("'", "''") + "'" for part in cmd)
    return shlex.join(cmd)


def _verify_output(
    ffmpeg: str, path: Path, config: TranscodeConfig, timing: Timing, written: int, should_cancel: CancelCheck
) -> VideoInfo:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("未生成有效的成片。")
    info = probe_video(ffmpeg, path, should_cancel, require_frames=True)
    if not info.frames or info.frames < 1:
        raise ValueError("成片没有视频帧。")
    if written and info.frames != written:
        raise ValueError(f"编码器写入了 {written} 帧，但成片中只检测到 {info.frames} 帧。")
    if config.target_duration is not None or timing.speed == 0:
        if info.frames != timing.frames or abs(info.duration - timing.duration) > 0.001:
            raise ValueError(f"成片校验失败，预计 {timing.frames} 帧，实际 {info.frames} 帧、{info.duration:g} 秒。")
    return info


def _encode(
    command: list[str],
    timing: Timing,
    log: Callable[[str], None],
    should_cancel: CancelCheck,
    progress: Callable[[float], None],
) -> int:
    error = ""
    cause = FailureKind.UNKNOWN
    reported_error = False
    written = 0

    def receive(line: str) -> None:
        nonlocal error, cause, reported_error, written
        key, separator, value = line.partition("=")
        if key == "frame" and value.strip().isdigit():
            written = int(value)
            progress(min(0.99, written / timing.frames))
        elif not separator or " " in key or key.startswith("["):
            log(line)
            reported_error |= is_ffmpeg_error(line)
            kind = failure_kind(line)
            if not error or kind > cause:
                error, cause = line.strip(), kind

    code = run_subprocess_streaming(command, receive, should_cancel)
    check_cancel(should_cancel)
    if code == 130:
        raise CancelledError
    if code or reported_error:
        # Windows may report FFmpeg's negative AVERROR as an unsigned exit code.
        if cause == FailureKind.DISK_FULL or code in (-ENOSPC, 2**32 - ENOSPC):
            raise OSError(ENOSPC, "磁盘空间不足")
        raise ValueError(error or f"FFmpeg 转码失败，返回码 {code}。")
    return written


def _publish_batch_video(
    staged: Path, src: Path, config: TranscodeConfig, video: ScannedVideo, archive_path: Path
) -> tuple[Path, Path]:
    staged_signature = _signature(staged)
    destination = _move_to_available_path(staged, output_path_for(src, config))
    try:
        archived = _move_to_available_path(src, archive_path, original=video)
    except OSError as exc:
        try:
            if destination.exists() and _signature(destination) == staged_signature:
                destination.unlink()
        except OSError as cleanup_error:
            raise OSError(f"归档失败：{exc}。成片保留在 {destination}，清理失败：{cleanup_error}") from exc
        raise OSError(f"无法归档源视频：{exc}") from exc
    return destination, archived


def transcode_one(
    src: Path,
    dst: Path | None,
    config: TranscodeConfig,
    ffmpeg: str | None = None,
    log: Callable[[str], None] | None = None,
    should_cancel: CancelCheck = None,
    *,
    on_progress: ProgressCallback | None = None,
    scanned: ScannedVideo | None = None,
    preview_names: set[Path] | None = None,
    require_snapshot: bool = False,
) -> TranscodeResult:
    validate_config(config)
    ffmpeg = ffmpeg or imageio_ffmpeg.get_ffmpeg_exe()
    log = log or print
    auto_name = dst is None
    dst = dst or output_path_for(src, config)
    video = None
    timing = None
    used_encoder = ""

    def report(
        state: JobState, fraction: float = 0.0, detail: str = "", output_duration: float | None = None
    ) -> None:
        if on_progress:
            on_progress(JobUpdate(src, state, fraction, video, detail, output_duration,
                                  used_encoder, config.target_duration))

    def result(ok: bool, message: str, *, cancelled: bool = False, archived: Path | None = None,
               output_duration: float | None = None, disk_full: bool = False) -> TranscodeResult:
        return TranscodeResult(
            src, dst, ok, message=message, cancelled=cancelled, archived=archived,
            encoder=used_encoder, source_duration=video.info.duration if video else None,
            output_duration=output_duration, speed=timing.speed if timing else None, disk_full=disk_full,
        )

    log(f"[INPUT] {src}")
    if not auto_name and dst.exists() and not config.overwrite:
        message = f"[SKIP] 已存在：{dst}"
        log(message)
        report(JobState.SKIPPED, 1.0, dst.name)
        return TranscodeResult(src, dst, ok=True, skipped=True, message=message)

    try:
        check_cancel(should_cancel)
        if dst.resolve() == src.resolve() and not auto_name:
            raise ValueError("成片路径与源文件相同。")
        report(JobState.READING)
        if require_snapshot and scanned:
            _check_source(src, scanned)
            video = scanned
        else:
            video = _scan_video(ffmpeg, src, scanned, should_cancel)
        if config.target_mode != "fixed":
            video = _verify_candidate(ffmpeg, src, video, config.mute, should_cancel, on_progress)
            config = resolve_duration(config, [video])
        if config.encoder == "auto":
            config = replace(config, encoder=select_encoder(ffmpeg, "auto", log, should_cancel))
        timing = timing_for(config, video.info.duration)
        mode = "AUTO" if config.target_duration is not None else "SPEED"
        log(
            f"[{mode:<6}] {video.info.duration:.6g} 秒 → {timing.duration:.6g} 秒"
            f"（{timing.frames} 帧），{timing.speed:.6g}x"
        )

        if config.dry_run:
            used_encoder = config.encoder
            if auto_name:
                names = preview_names if preview_names is not None else set()
                dst = next(p for p in _name_candidates(dst) if p not in names and not p.exists())
                names.add(dst)
            cmd = build_ffmpeg_command(
                ffmpeg, src, dst, config, auto_speed=timing.speed, video_start=video.info.start
            )
            log("[DRY-RUN] " + command_to_text(cmd))
            report(JobState.PREVIEW, 1.0, dst.name)
            return result(True, "dry-run")

        with ExitStack() as work:
            archive_path = None
            if auto_name:
                work.enter_context(_claim_source(src, video))
                archive_path = processed_dir_for(config.input_dir) / src.relative_to(config.input_dir)
                _check_writable(archive_path.parent)
            _check_writable(dst.parent)
            check_cancel(should_cancel)
            _check_source(src, video)
            staged = dst.parent / f".transcode-{uuid4().hex}.part"
            work.callback(staged.unlink, missing_ok=True)
            attempts = (config.encoder, "cpu") if config.encoder != "cpu" else ("cpu",)
            for used_encoder in attempts:
                check_cancel(should_cancel)
                _check_source(src, video)
                attempt = replace(config, encoder=used_encoder)
                command = build_ffmpeg_command(
                    ffmpeg, src, staged, attempt, auto_speed=timing.speed, video_start=video.info.start
                )
                log(f"[ENCODER] {ENCODERS[used_encoder]}")
                report(JobState.ENCODING)
                try:
                    written = _encode(command, timing, log, should_cancel, lambda value: report(JobState.ENCODING, value))
                    break
                except ValueError as exc:
                    if used_encoder == "cpu" or failure_kind(str(exc)) != FailureKind.HARDWARE:
                        raise
                    check_cancel(should_cancel)
                    staged.unlink(missing_ok=True)
                    log(f"[GPU] {ENCODERS[used_encoder]} 失败，仅此文件改用 CPU 重试。原因：{exc}")
            check_cancel(should_cancel)
            report(JobState.CHECKING, 0.99)
            output_info = _verify_output(ffmpeg, staged, attempt, timing, written, should_cancel)
            check_cancel(should_cancel)
            _check_source(src, video)
            archived = None
            if archive_path is not None:
                dst, archived = _publish_batch_video(staged, src, config, video, archive_path)
                log(f"[ARCHIVED] {archived}")
            elif config.overwrite:
                staged.replace(dst)
            else:
                _move_to_available_path(staged, dst, exact=True)
        message = f"[OK] {dst}"
        log(message)
        report(JobState.COMPLETE, 1.0, dst.name, output_info.duration)
        return result(True, message, archived=archived, output_duration=output_info.duration)
    except CancelledError:
        message = f"[CANCELLED] {src}"
        log(message)
        report(JobState.CANCELLED)
        return result(False, message, cancelled=True)
    except (OSError, ValueError) as exc:
        disk_full = any(
            isinstance(error, OSError) and (error.errno == ENOSPC or getattr(error, "winerror", None) in (39, 112))
            for error in (exc, exc.__cause__)
        )
        detail = f"磁盘空间不足，{exc}" if disk_full and "磁盘空间不足" not in str(exc) else str(exc)
        message = f"[FAIL] {src}，{detail}"
        log(message)
        report(JobState.FAILED, detail=detail)
        return result(False, message, disk_full=disk_full)


def batch_summary(results: list[TranscodeResult], dry_run: bool, cancelled: bool = False) -> str:
    if not results and not cancelled:
        return "没有找到视频文件。"
    failed = sum(not result.ok and not result.cancelled for result in results)
    skipped = sum(result.skipped for result in results)
    completed = sum(result.ok and not result.skipped for result in results)
    action = "预览" if dry_run else "转码"
    if any(result.disk_full for result in results):
        status = "磁盘空间不足，批次已停止"
    elif cancelled or any(result.cancelled for result in results):
        status = "已取消"
    elif failed:
        status = "部分失败" if completed or skipped else "全部失败"
    else:
        status = f"{action}完成"
    summary = f"{status} · 已{action} {completed} 个，失败 {failed} 个"
    if skipped:
        summary += f"，跳过 {skipped} 个"
    return summary


def _retry_source(config: TranscodeConfig, source: Path, excluded: tuple[Path, ...]) -> Path:
    root = config.input_dir.resolve()
    resolved = source.resolve()
    if source.is_symlink() or resolved != source.absolute() or not resolved.is_relative_to(root):
        raise ValueError("重试文件必须位于原输入目录中，且不能是链接。")
    if resolved.suffix.lower() not in VIDEO_EXTENSIONS or (not config.recursive and resolved.parent != root):
        raise ValueError("重试文件不属于原批次的扫描范围。")
    if any(resolved.is_relative_to(directory.resolve()) and directory.resolve().is_relative_to(root)
           for directory in excluded):
        raise ValueError("不能重试输出目录或归档目录中的文件。")
    if not resolved.is_file():
        raise FileNotFoundError(f"原片已移走或不存在，请先将修复后的文件放回原位置：{source}")
    return config.input_dir / resolved.relative_to(root)


def _analyze_batch(
    ffmpeg: str, files: list[Path], config: TranscodeConfig, scanned: Mapping[Path, ScannedVideo] | None,
    should_cancel: CancelCheck, on_progress: ProgressCallback | None, log: Callable[[str], None],
    *, preview_both_targets: bool,
) -> tuple[dict[Path, ScannedVideo], dict[Path, str]]:
    videos: dict[Path, ScannedVideo] = {}
    errors: dict[Path, str] = {}
    for index, src in enumerate(files, 1):
        check_cancel(should_cancel)
        if on_progress:
            on_progress(JobUpdate(src, JobState.ANALYZING, (index - 1) / len(files)))
        try:
            videos[src] = _scan_video(ffmpeg, src, scanned.get(src) if scanned else None, should_cancel)
        except (ValueError, OSError) as exc:
            errors[src] = str(exc)
        if on_progress:
            on_progress(JobUpdate(src, JobState.ANALYZING, index / len(files),
                                  video=videos.get(src), detail=errors.get(src, "")))

    # Only the GUI preview needs both extremes for instant mode switching.
    modes = ("longest", "shortest") if config.dry_run and preview_both_targets else (config.target_mode,)
    for mode in modes:
        ordered = sorted(videos, key=lambda path: videos[path].info.duration, reverse=mode == "longest")
        for src in ordered:
            check_cancel(should_cancel)
            if not videos[src].checked_for(config.mute):
                log(f"[CHECK] {TARGET_MODES[mode]} · 校验候选原片 {src.name}")
            try:
                videos[src] = _verify_candidate(ffmpeg, src, videos[src], config.mute, should_cancel, on_progress)
                break
            except (ValueError, OSError) as exc:
                del videos[src]
                errors[src] = str(exc)
                if on_progress:
                    on_progress(JobUpdate(src, JobState.VALIDATING, 1.0, detail=errors[src]))
    check_cancel(should_cancel)
    return videos, errors


def transcode_batch(
    config: TranscodeConfig,
    log: Callable[[str], None] | None = None,
    should_cancel: CancelCheck = None,
    *,
    on_progress: ProgressCallback | None = None,
    scanned: Mapping[Path, ScannedVideo] | None = None,
    only_source: Path | None = None,
    on_plan: Callable[[TranscodeConfig, int], None] | None = None,
    on_result: Callable[[TranscodeResult], None] | None = None,
    preview_both_targets: bool = False,
) -> list[TranscodeResult]:
    validate_config(config)
    validate_folders(config)
    log = log or print
    processed_dir = processed_dir_for(config.input_dir)
    excluded = (config.output_dir, processed_dir, config.input_dir / "processed")
    if not config.input_dir.exists() and not config.dry_run and only_source is None:
        config.input_dir.mkdir(parents=True, exist_ok=True)
        log(f"输入文件夹不存在，已创建：{config.input_dir}")

    try:
        if only_source is not None:
            files = [_retry_source(config, only_source, excluded)]
        else:
            files = iter_video_files(
                config.input_dir, config.recursive, excluded_dirs=excluded, should_cancel=should_cancel,
            )
    except CancelledError:
        log("已取消扫描。")
        return []
    if not files:
        log(f"没有在 {config.input_dir} 中找到视频文件。")
        return []

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    log(f"发现 {len(files)} 个视频文件。")
    if on_progress:
        for src in files:
            on_progress(JobUpdate(src, JobState.WAITING, video=scanned.get(src) if scanned else None))

    adaptive = config.target_mode != "fixed"
    errors: dict[Path, str] = {}
    if adaptive:
        try:
            videos, errors = _analyze_batch(
                ffmpeg, files, config, scanned, should_cancel, on_progress, log,
                preview_both_targets=preview_both_targets,
            )
        except CancelledError:
            if on_plan:
                on_plan(config, len(files))
            log("已取消时长分析。")
            return []
        mode = TARGET_MODES[config.target_mode]
        config = resolve_duration(config, videos.values(), require_checked=True)
        if config.target_frames is not None:
            log(f"[TARGET] {mode} · {len(videos)} 个可读视频 · "
                f"{config.target_frames / config.fps:.6g} 秒，{config.target_frames} 帧")
        scanned = videos

    if on_plan:
        on_plan(config, len(files))
    if len(errors) < len(files):
        try:
            encoder = select_encoder(ffmpeg, config.encoder, log, should_cancel)
            config = replace(config, encoder=encoder)
        except CancelledError:
            log("已取消编码器检测。")
            return []

    results: list[TranscodeResult] = []
    preview_names: set[Path] = set()
    for index, src in enumerate(files, start=1):
        if should_cancel and should_cancel():
            break
        log(f"\n========== [{index}/{len(files)}] ==========")
        if src in errors:
            message = f"[FAIL] {src}，{errors[src]}"
            log(message)
            result = TranscodeResult(src, output_path_for(src, config), False, message=message)
            if on_progress:
                on_progress(JobUpdate(src, JobState.FAILED, detail=errors[src]))
        else:
            result = transcode_one(
                src, None, config, ffmpeg=ffmpeg, log=log, should_cancel=should_cancel,
                on_progress=on_progress, scanned=scanned.get(src) if scanned else None,
                preview_names=preview_names, require_snapshot=adaptive,
            )
        results.append(result)
        if on_result:
            on_result(result)
        if result.cancelled or result.disk_full:
            break

    log(batch_summary(results, config.dry_run, cancelled=len(results) < len(files)))
    log(f"输出目录：{config.output_dir}")
    log(f"归档目录：{processed_dir}")
    return results
