from __future__ import annotations

import argparse
from dataclasses import replace

from .core import PRESETS, TranscodeConfig, parse_folder
from .encoders import ENCODERS
from .history import STORAGE_ERRORS, History


def target_value(value: str) -> float | str:
    if value.lower() in ("longest", "shortest"):
        return value.lower()
    try:
        return float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("请填写目标秒数、longest 或 shortest。") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Transcode videos to timestamped, PowerPoint-friendly MP4 files. "
            "After success, move each source to the processed folder beside the input folder."
        )
    )
    parser.add_argument("--input-dir", default="input", help="Input folder. Default: input")
    parser.add_argument("--output-dir", default="output", help="Output folder. Default: output")
    parser.add_argument("--fps", type=int, default=30, help="Output frame rate from 1 to 240. Default: 30")
    parser.add_argument(
        "--crf",
        type=int,
        default=20,
        help="Quality from 1 to 51. Lower is better/larger. CPU uses CRF, GPUs use codec-specific controls.",
    )
    parser.add_argument(
        "--preset",
        default="medium",
        choices=PRESETS,
        help="Encoding speed/compression preset. Default: medium",
    )
    parser.add_argument(
        "--encoder", choices=ENCODERS,
        help="Prefer NVENC, QSV or AMF with CPU fallback. Default: auto. Use cpu for software only.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Compatibility option. Timestamped outputs always get unique filenames.",
    )
    parser.add_argument("--recursive", action="store_true", help="Search videos recursively under input folder.")
    parser.add_argument("--dry-run", action="store_true", help="Print encoding commands without creating outputs.")
    speed_options = parser.add_mutually_exclusive_group()
    speed_options.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help=(
            "Playback speed multiplier from 0 to 20. "
            "2.0 means 2x faster; 0.5 means half speed; "
            "0 exports a silent still-frame video from the first frame."
        ),
    )
    speed_options.add_argument(
        "--target-duration",
        type=target_value,
        metavar="SECONDS|longest|shortest",
        help="Match a number of seconds, the longest video, or the shortest video in this batch.",
    )
    speed_options.add_argument(
        "--history", type=int, nargs="?", const=0, metavar="BATCH_ID",
        help="List recorded batches or show all task IDs in one batch.",
    )
    speed_options.add_argument(
        "--retry", type=int, metavar="TASK_ID",
        help="Retry one failed task with its original settings and duration. Allows --encoder and --dry-run.",
    )
    parser.add_argument("--mute", action="store_true", help="Remove audio stream from output video.")
    parser.add_argument(
        "--volume",
        type=float,
        default=1.0,
        help="Audio volume multiplier. 1.0 keeps original volume; 0.5 halves it; 0 mutes but keeps audio stream.",
    )
    parser.add_argument(
        "--freeze-duration",
        type=float,
        default=5.0,
        help="When --speed 0, export a first-frame still video of this duration in seconds. Default: 5",
    )
    return parser


def show_history(history: History, batch_id: int) -> int:
    batches = history.batches(batch_id or None)
    if not batches:
        if batch_id:
            raise ValueError(f"没有找到批次 #{batch_id}。")
        print("暂无转码历史。")
        return 0
    for batch in batches:
        print(batch.label)
        if batch_id:
            print(f"输入 {batch.config.input_dir}  ·  输出 {batch.config.output_dir}  ·  {batch.config.fps} FPS")
            for task in history.tasks(batch.id):
                state = "失败（后来已成功）" if task.resolved else task.state.value
                print(f"  #{task.id}  {state}  {ENCODERS.get(task.encoder, '—')}  {task.source}")
                print(f"    {task.message}")
                if task.archived:
                    print(f"    归档 {task.archived}")
                if task.retryable:
                    print(f"    ppt-transcode --retry {task.id}")
    if not batch_id:
        print("用 ppt-transcode --history 批次编号 查看任务详情。")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    history = History()

    try:
        if args.history is not None:
            return show_history(history, args.history)
        if args.retry is not None:
            defaults = vars(parser.parse_args([]))
            if any(value != defaults[name] for name, value in vars(args).items()
                   if name not in ("retry", "encoder", "dry_run")):
                raise ValueError("重试使用原批次设置，仅可额外指定 --encoder 或 --dry-run。")
            retry = history.retry(args.retry)
            config = replace(retry.config, encoder=args.encoder or retry.config.encoder, dry_run=args.dry_run)
            print(f"重试任务 #{args.retry} · {retry.source}")
            run = history.run(replace(retry, config=config))
            return 0 if run.results and all(r.ok for r in run.results) else 1
        adaptive = isinstance(args.target_duration, str)
        config = TranscodeConfig(
            input_dir=parse_folder(args.input_dir),
            output_dir=parse_folder(args.output_dir),
            fps=args.fps,
            crf=args.crf,
            preset=args.preset,
            recursive=args.recursive,
            dry_run=args.dry_run,
            speed=args.speed,
            mute=args.mute,
            volume=args.volume,
            freeze_duration=args.freeze_duration,
            target_duration=None if adaptive else args.target_duration,
            target_mode=args.target_duration if adaptive else "fixed",
            encoder=args.encoder or "auto",
        )
        results = history.run(config).results
    except ValueError as exc:
        print(f"参数错误：{exc}")
        return 2
    except (RuntimeError, *STORAGE_ERRORS) as exc:
        print(f"无法完成任务：{exc}")
        return 1
    except KeyboardInterrupt:
        print("已取消转码。")
        return 130

    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
