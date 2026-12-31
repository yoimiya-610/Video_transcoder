from __future__ import annotations

from enum import IntEnum
from time import monotonic
from typing import Callable

from .media import CancelCheck, check_cancel, run_subprocess_streaming


ENCODERS = {
    "auto": "自动优先 GPU",
    "nvenc": "NVIDIA NVENC",
    "qsv": "Intel QSV",
    "amf": "AMD AMF",
    "cpu": "CPU · x264",
}
CODECS = {"nvenc": "h264_nvenc", "qsv": "h264_qsv", "amf": "h264_amf", "cpu": "libx264"}
PRESETS = [
    "ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow",
]


class FailureKind(IntEnum):
    """Highest priority cause wins when FFmpeg emits several errors for one failure."""
    UNKNOWN = 0
    HARDWARE = 1
    INPUT_OR_OUTPUT = 2
    DISK_FULL = 3


def failure_kind(message: str) -> FailureKind:
    line = message.lower()
    if any(marker in line for marker in ("no space left on device", "disk full", "disk is full", "磁盘空间不足")):
        return FailureKind.DISK_FULL
    # A bad input can also make the downstream encoder fail to open before EOF.
    if any(marker in line for marker in (
        "[dec:", "[vist#", "[aist#", "[in#", "[aac @", "decoder", "decoding error",
        "invalid nal", "invalid data found", "corrupt", "error opening input", "error opening output",
        "no such file", "permission denied", "access is denied", "read-only file system", "input/output error",
        "error writing", "error muxing", "error reinitializing filters", "no such filter", "error applying option",
    )):
        return FailureKind.INPUT_OR_OUTPUT
    # Only a hardware codec's own error or a specific device/session error merits a retry.
    # Generic [vost#.../h264_nvenc] and [out#...] shutdown messages are inconclusive.
    if "error while opening encoder" in line and any(
        codec in line for name, codec in CODECS.items() if name != "cpu"
    ):
        return FailureKind.HARDWARE
    if any(marker in line for marker in (
        "[h264_nvenc @", "[h264_qsv @", "[h264_amf @",
        "initializeencoder failed", "openencodesessionex failed", "no nvenc capable devices",
        "cannot load nvcuda", "cannot load nvencodeapi", "required nvenc api version",
        "error creating a mfx session", "error initializing an mfx session", "amf failed to initialise",
        "gpu session failed",
    )):
        return FailureKind.HARDWARE
    return FailureKind.UNKNOWN


def pixel_format(encoder: str) -> str:
    return "nv12" if encoder == "qsv" else "yuv420p"


def encoder_options(encoder: str, preset: str, quality: int) -> list[str]:
    """Translate the UI's quality and speed controls into each codec's own options."""
    rank = PRESETS.index(preset)
    value = str(quality)
    options = ["-c:v", CODECS[encoder], "-profile:v", "high"]
    if encoder == "nvenc":
        level = (1, 1, 2, 3, 4, 4, 5, 6, 7)[rank]
        options += ["-preset", f"p{level}", "-rc", "vbr", "-cq", value, "-b:v", "0"]
    elif encoder == "qsv":
        options += ["-preset", PRESETS[max(2, rank)], "-global_quality", value]
    elif encoder == "amf":
        level = "speed" if rank < 4 else ("balanced" if rank < 6 else "quality")
        options += ["-quality", level, "-rc", "cqp", "-qp_i", value, "-qp_p", value, "-qp_b", value]
    else:
        options += ["-preset", preset, "-crf", value]
    return options


def _probe(ffmpeg: str, encoder: str, should_cancel: CancelCheck) -> str:
    # A compiled-in encoder can still lack a working device, driver or free session.
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "color=size=320x240:rate=30:duration=0.1", "-vf", f"format={pixel_format(encoder)}",
        *encoder_options(encoder, "medium", 20), "-frames:v", "2", "-an", "-f", "null", "-",
    ]
    errors: list[str] = []
    deadline = monotonic() + 12

    def stop() -> bool:
        return bool(should_cancel and should_cancel()) or monotonic() >= deadline

    code = run_subprocess_streaming(cmd, errors.append, stop)
    check_cancel(should_cancel)
    if code == 130:
        return "硬件检测超时"
    if code:
        return next((line for line in errors if line), f"检测失败，返回码 {code}")
    return ""


def select_encoder(
    ffmpeg: str, preference: str, log: Callable[[str], None], should_cancel: CancelCheck = None
) -> str:
    if preference == "cpu":
        return "cpu"
    candidates = ("nvenc", "qsv", "amf") if preference == "auto" else (preference,)
    for encoder in candidates:
        check_cancel(should_cancel)
        reason = _probe(ffmpeg, encoder, should_cancel)
        if not reason:
            return encoder
        log(f"[GPU] {ENCODERS[encoder]} 不可用，{reason}")
    log("[GPU] 已切换到 CPU 软件编码。")
    return "cpu"
