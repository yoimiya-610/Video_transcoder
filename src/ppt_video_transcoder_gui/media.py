from __future__ import annotations

import json
import shutil
import subprocess
import threading
from concurrent.futures import CancelledError
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path
from typing import Callable


CancelCheck = Callable[[], bool] | None


@dataclass(frozen=True)
class VideoInfo:
    duration: float
    start: float
    frames: int | None


def check_cancel(should_cancel: CancelCheck) -> None:
    if should_cancel is not None and should_cancel():
        raise CancelledError


def is_ffmpeg_error(line: str) -> bool:
    return any(tag in line for tag in ("[error]", "[fatal]", "[panic]"))


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_subprocess_streaming(
    cmd: list[str],
    log: Callable[[str], None] | None = None,
    should_cancel: CancelCheck = None,
) -> int:
    """Stream output and allow cancellation even while a subprocess is silent."""
    if should_cancel is not None and should_cancel():
        return 130
    write = log or print
    with subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        finished = threading.Event()
        cancelled = threading.Event()

        def watch_cancel() -> None:
            while not finished.wait(0.1):
                if should_cancel and should_cancel():
                    cancelled.set()
                    _stop(process)
                    return

        watcher = None
        if should_cancel is not None:
            watcher = threading.Thread(target=watch_cancel)
            watcher.start()
        try:
            assert process.stdout is not None
            for line in process.stdout:
                write(line.rstrip())
            code = process.wait()
        finally:
            finished.set()
            if watcher is not None:
                watcher.join()
            _stop(process)
        return 130 if cancelled.is_set() else code


def verify_decoding(
    ffmpeg: str, src: Path, *, mute: bool, duration: float,
    should_cancel: CancelCheck, progress: Callable[[float], None],
) -> None:
    """Decode the streams used by the job. Packet counts alone miss damaged frames."""
    command = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "level+error", "-xerror",
        "-abort_on", "empty_output_stream", "-nostats", "-progress", "pipe:1",
        "-i", str(src), "-map", "0:V:0",
    ]
    command.extend(["-an"] if mute else ["-map", "0:a?"])
    command.extend(["-fps_mode", "passthrough", "-f", "null", "-"])
    error = ""

    def receive(line: str) -> None:
        nonlocal error
        if line.startswith("out_time_us="):
            value = line.partition("=")[2].strip()
            if value.isdigit():
                progress(min(0.99, int(value) / 1_000_000 / duration))
        elif not error and is_ffmpeg_error(line):
            error = line.strip()

    code = run_subprocess_streaming(command, receive, should_cancel)
    check_cancel(should_cancel)
    if code == 130:
        raise CancelledError
    if code or error:
        reason = error or f"FFmpeg 返回码 {code}。"
        raise ValueError(f"原片解码失败，已排除该时长。{reason}")


def _read_metadata(probe: str, src: Path, should_cancel: CancelCheck) -> VideoInfo | None:
    lines: list[str] = []
    cmd = [
        probe, "-v", "error", "-select_streams", "V:0",
        "-show_entries", "stream=start_time,duration,nb_frames:format=start_time",
        "-of", "json", str(src),
    ]
    try:
        code = run_subprocess_streaming(cmd, lines.append, should_cancel)
    except OSError:
        return None
    check_cancel(should_cancel)
    if code:
        return None
    try:
        data = json.loads("\n".join(lines))
        stream = data["streams"][0]
        duration = float(stream["duration"])
        # FFmpeg subtracts the container origin before applying the filters.
        start = float(stream.get("start_time", 0)) - float(data["format"].get("start_time", 0))
        frames = int(stream["nb_frames"]) if "nb_frames" in stream else None
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    if not isfinite(duration) or duration <= 0 or not isfinite(start):
        return None
    return VideoInfo(duration, start, frames)


def _read_packets(ffmpeg: str, src: Path, should_cancel: CancelCheck) -> VideoInfo:
    """Fallback for installations without FFprobe and tracks without reliable metadata."""
    time_base = None
    first_pts = last_pts = previous_pts = end_pts = None
    frames = 0

    def read_packet(line: str) -> None:
        nonlocal time_base, first_pts, last_pts, previous_pts, end_pts, frames
        if line.startswith("#tb 0:"):
            time_base = Fraction(line.removeprefix("#tb 0:").strip())
        elif line.startswith("0,"):
            _, dts, pts, duration, _, _, *metadata = line.split(",")
            # Discard decoder pre-roll outside the playable clip.
            flags = next((field.strip()[2:] for field in metadata if field.strip().startswith("F=")), "0")
            if int(flags, 16) & 0x04:
                return
            timestamp = int(pts)
            if timestamp == -(1 << 63):
                timestamp = int(dts)
                if timestamp == -(1 << 63):
                    return
            frames += 1
            first_pts = timestamp if first_pts is None else min(first_pts, timestamp)
            if last_pts is None or timestamp > last_pts:
                previous_pts, last_pts = last_pts, timestamp
            elif timestamp < last_pts and (previous_pts is None or timestamp > previous_pts):
                previous_pts = timestamp
            packet_end = timestamp + max(0, int(duration))
            end_pts = packet_end if end_pts is None else max(end_pts, packet_end)

    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-xerror",
        "-fflags", "+genpts", "-i", str(src), "-map", "0:V:0",
        "-c:v", "copy", "-f", "framecrc", "pipe:1",
    ]
    code = run_subprocess_streaming(cmd, read_packet, should_cancel)
    check_cancel(should_cancel)
    if code or time_base is None or first_pts is None or end_pts is None:
        raise ValueError("无法读取有效的视频轨道，请检查文件是否完整。")
    if end_pts == last_pts and previous_pts is not None:
        end_pts += end_pts - previous_pts
    duration = float((end_pts - first_pts) * time_base)
    if duration <= 0:
        raise ValueError("无法确定视频时长。")
    return VideoInfo(duration, float(first_pts * time_base), frames)


def _check_container_size(src: Path, should_cancel: CancelCheck) -> None:
    # A fast-start MP4 can end exactly between packets. In that case even
    # -xerror sees a clean EOF and FFprobe still reports the original duration.
    with src.open("rb") as stream:
        total = stream.seek(0, 2)
        offset = 0
        while offset + 8 <= total:
            check_cancel(should_cancel)
            stream.seek(offset)
            header = stream.read(8)
            kind = header[4:8]
            if offset == 0 and kind not in (b"ftyp", b"moov", b"wide", b"mdat", b"free", b"styp"):
                return
            size = int.from_bytes(header[:4], "big")
            if size == 1:
                size = int.from_bytes(stream.read(8), "big")
            if size < 8:  # A zero-sized atom is allowed to run to EOF.
                return
            if offset + size > total and kind in (b"mdat", b"moov", b"moof"):
                raise ValueError("视频数据不完整，请等待复制结束或重新获取源文件。")
            offset += size


def probe_video(
    ffmpeg: str, src: Path, should_cancel: CancelCheck = None, *, require_frames: bool = False
) -> VideoInfo:
    check_cancel(should_cancel)
    _check_container_size(src, should_cancel)
    probe = shutil.which("ffprobe")
    if probe:
        info = _read_metadata(probe, src, should_cancel)
        if info and (not require_frames or info.frames):
            return info
    return _read_packets(ffmpeg, src, should_cancel)
