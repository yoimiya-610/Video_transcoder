from __future__ import annotations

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
