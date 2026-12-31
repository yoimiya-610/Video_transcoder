from __future__ import annotations

import re
import shutil
import subprocess
import sys
import threading
import time
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import imageio_ffmpeg

from ppt_video_transcoder_gui import core, media


FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
PROJECT = Path(__file__).resolve().parents[1]


def ffmpeg(*args: object) -> str:
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostdin", *map(str, args)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stderr


def make_clip(dst: Path, seconds: float = 1) -> None:
    ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=size=96x64:rate=30:duration={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-movflags", "+faststart", dst,
    )


def damage_middle_frame(path: Path) -> None:
    """Corrupt a non-keyframe in make_clip's single-track MP4, keeping its sample table intact."""
    data = bytearray(path.read_bytes())
    pos = data.index(b"mdat") + 4
    slices = []
    while pos + 4 < len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        if data[pos + 4] & 31 == 1:
            slices.append(pos)
        pos += 4 + size
    pos = slices[len(slices) // 2]
    data[pos:pos + 4] = bytes(4)
    path.write_bytes(data)


class IsolatedBatch(unittest.TestCase):
    def setUp(self) -> None:
        self.root = PROJECT / f".transcode-test-{uuid4().hex}"
        self.input = self.root / "input"
        self.input.mkdir(parents=True)
        self.addCleanup(self.remove_fixtures)
        self.output = self.root / "output"
        self.processed = self.root / "processed"
        self.config = core.TranscodeConfig(self.input, self.output, preset="ultrafast")
        self.clip = self.input / "样片 01.mp4"
        make_clip(self.clip)

    def remove_fixtures(self) -> None:
        if self.root.resolve().parent != PROJECT or not self.root.name.startswith(".transcode-test-"):
            raise RuntimeError("Unexpected test directory")
        shutil.rmtree(self.root)

    def batch(self, **changes) -> list[core.TranscodeResult]:
        return core.transcode_batch(replace(self.config, **changes), log=lambda _: None)


class TranscodeTests(IsolatedBatch):
    def test_another_batch_cannot_claim_the_same_original(self) -> None:
        snapshot = core.ScannedVideo(media.probe_video(FFMPEG, self.clip), core._signature(self.clip))
        with core._claim_source(self.clip, snapshot):
            result, = self.batch()
            self.assertFalse(result.ok)
            self.assertTrue(self.clip.exists())
            self.assertFalse(any(self.output.glob("*")))
        retry, = self.batch()
        self.assertTrue(retry.ok, retry.message)
        self.assertFalse(any(self.input.iterdir()))
        self.assertEqual(len(list(self.output.iterdir())), 1)
        self.assertEqual(len(list(self.processed.iterdir())), 1)

    def test_archive_failure_rolls_back_only_the_new_output(self) -> None:
        self.output.mkdir()
        previous = self.output / "previous.mp4"
        previous.write_bytes(b"keep")
        move = core._move_to_available_path

        def fail_archive(source, destination, **kwargs):
            if source == self.clip:
                raise PermissionError("locked")
            return move(source, destination, **kwargs)

        with patch.object(core, "_move_to_available_path", side_effect=fail_archive):
            result, = self.batch()
        self.assertFalse(result.ok)
        self.assertTrue(self.clip.exists())
        self.assertEqual(list(self.output.iterdir()), [previous])
        self.assertEqual(previous.read_bytes(), b"keep")
        retry, = self.batch()
        self.assertTrue(retry.ok)

    def test_invalid_archive_stops_before_encoding(self) -> None:
        self.processed.write_text("not a directory", encoding="utf-8")
        with patch.object(core, "_encode") as encode, self.assertRaises(ValueError):
            self.batch()
        encode.assert_not_called()
        self.assertTrue(self.clip.exists())
        self.assertFalse(self.output.exists())

    def test_rollback_preserves_a_replaced_output(self) -> None:
        move = core._move_to_available_path

        def replace_then_fail(source, destination, **kwargs):
            if source == self.clip:
                published, = self.output.glob("*.mp4")
                replacement = self.root / "other.mp4"
                replacement.write_bytes(b"another application")
                replacement.replace(published)
                raise PermissionError("locked")
            return move(source, destination, **kwargs)

        with patch.object(core, "_move_to_available_path", side_effect=replace_then_fail):
            result, = self.batch()
        self.assertFalse(result.ok)
        self.assertTrue(self.clip.exists())
        remaining, = self.output.iterdir()
        self.assertEqual(remaining.read_bytes(), b"another application")

    def test_timestamp_collisions_recursion_and_preview(self) -> None:
        nested = self.input / "分组"
        nested.mkdir()
        second = nested / "另一个.mp4"
        self.clip = self.clip.rename(nested / self.clip.name)
        shutil.copyfile(self.clip, second)
        original = self.clip.read_bytes()
        with patch.object(core, "datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 26, 10, 20, 30)
            preview = self.batch(recursive=True, dry_run=True)
            self.assertEqual(len({r.destination for r in preview}), 2)
            self.assertFalse(self.output.exists())
            self.assertFalse(self.processed.exists())
            self.assertTrue(self.clip.exists())
            (self.output / nested.name).mkdir(parents=True)
            (self.processed / nested.name).mkdir(parents=True)
            old_output = self.output / nested.name / "20261226_102030.mp4"
            old_source = self.processed / nested.name / self.clip.name
            old_output.write_bytes(b"old output")
            old_source.write_bytes(b"old original")
            results = self.batch(recursive=True)
        self.assertTrue(all(r.ok for r in results), results)
        self.assertEqual([r.destination.stem for r in results], ["20261226_102030_01", "20261226_102030_02"])
        self.assertEqual(old_output.read_bytes(), b"old output")
        self.assertEqual(old_source.read_bytes(), b"old original")
        for result in results:
            self.assertFalse(result.source.exists())
            self.assertEqual(result.archived.read_bytes(), original)

    def test_truncated_mp4_never_archived(self) -> None:
        content = self.clip.read_bytes()
        self.clip.write_bytes(content[:len(content) // 2])
        for settings in ({}, {"speed": 0}, {"target_duration": 0.75}):
            with self.subTest(settings=settings):
                result, = self.batch(**settings)
                self.assertFalse(result.ok)
                self.assertTrue(self.clip.exists())
                self.assertFalse(any(self.output.glob("*")))
                self.assertFalse(any(self.processed.glob("*")))

    def test_replacement_during_conversion_is_preserved(self) -> None:
        def swap(update: core.JobUpdate) -> None:
            if update.state == core.JobState.CHECKING:
                replacement = self.root / "new.mp4"
                replacement.write_bytes(b"new file")
                replacement.replace(self.clip)

        result, = core.transcode_batch(self.config, log=lambda _: None, on_progress=swap)
        self.assertFalse(result.ok)
        self.assertEqual(self.clip.read_bytes(), b"new file")
        self.assertFalse(any(self.output.iterdir()))
        self.assertFalse(any(self.processed.iterdir()))

    def test_wrong_length_output_fails_before_publish(self) -> None:
        def wrong_output(command, *_args):
            shutil.copyfile(self.clip, command[-1])

        with patch.object(core, "_encode", side_effect=wrong_output):
            result, = self.batch(target_duration=2)
        self.assertFalse(result.ok)
        self.assertTrue(self.clip.exists())
        self.assertFalse(any(self.output.iterdir()))

    def test_freeze_without_ffprobe(self) -> None:
        with patch.object(media.shutil, "which", return_value=None):
            result, = self.batch(speed=0, freeze_duration=5)
            self.assertTrue(result.ok, result.message)
            info = media.probe_video(FFMPEG, result.destination)
        self.assertEqual(info.frames, 150)
        self.assertEqual(info.duration, 5)
        self.assertNotIn("Audio:", ffmpeg("-i", result.destination, "-f", "null", "-"))

    def test_uniform_duration_without_ffprobe_with_mismatched_audio(self) -> None:
        other = self.input / "different.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=96x64:rate=25:duration=3",
               "-f", "lavfi", "-i", "sine=sample_rate=44100:duration=4.5",
               "-c:v", "libx264", "-c:a", "aac", other)
        with patch.object(media.shutil, "which", return_value=None):
            results = self.batch(target_duration=2)
            self.assertEqual(len(results), 2)
            for result in results:
                self.assertTrue(result.ok, result.message)
                info = media.probe_video(FFMPEG, result.destination)
                self.assertEqual((info.duration, info.frames), (2, 60))
                self.assertTrue(result.archived.is_file())
                self.assertFalse(result.source.exists())
                self.assertIn("Duration: 00:00:02.00", ffmpeg("-i", result.destination, "-f", "null", "-"))

    def test_short_fast_clip_still_contains_video(self) -> None:
        self.clip.unlink()
        make_clip(self.clip, seconds=0.2)
        result, = self.batch(speed=20)
        self.assertTrue(result.ok, result.message)
        self.assertEqual(media.probe_video(FFMPEG, result.destination).frames, 1)

    def test_target_duration_and_audio_follow_first_visible_frame(self) -> None:
        # A one-second lead-in of silence precedes both the first picture and the signal.
        offset = self.input / "offset.mp4"
        ffmpeg(
            "-itsoffset", 1, "-i", self.clip, "-f", "lavfi", "-i",
            "sine=frequency=800:duration=0.5,adelay=1000:all=1,apad=whole_dur=2",
            "-map", "0:V:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", offset,
        )
        make_clip(self.input / "long.mp4", seconds=3)
        results = self.batch(target_duration=1.27, fps=29)
        self.assertEqual(len(results), 3)
        for result in results:
            self.assertTrue(result.ok, result.message)
            info = media.probe_video(FFMPEG, result.destination)
            self.assertEqual(info.frames, 37)
            self.assertAlmostEqual(info.duration, 37 / 29, places=5)
            if result.source == offset:
                audio = ffmpeg("-i", result.destination, "-vn", "-af", "silencedetect=n=-40dB:d=0.1",
                               "-f", "null", "-")
                self.assertIn("Audio: aac", audio)
                silence = re.search(r"silence_start: ([0-9.]+)", audio)
                self.assertIsNotNone(silence, audio)
                self.assertAlmostEqual(float(silence.group(1)), (37 / 29) / 2, delta=0.05)

    def test_mixed_batch_rejects_invalid_files_and_pads_odd_dimensions(self) -> None:
        self.clip.write_bytes(b"broken")
        valid = self.input / "odd.mkv"
        ffmpeg("-f", "lavfi", "-i", "testsrc=size=97x65:rate=25:duration=0.4",
               "-c:v", "ffv1", "-pix_fmt", "bgr0", valid)
        results = self.batch()
        self.assertEqual(len(results), 2)
        good, = [r for r in results if r.ok]
        self.assertEqual(good.source, valid)
        self.assertIn("98x66", ffmpeg("-i", good.destination, "-f", "null", "-"))
        self.assertTrue(self.clip.exists())
        self.assertIn("部分失败", core.batch_summary(results, dry_run=False))

    def test_cancel_before_publication(self) -> None:
        cancelled = threading.Event()

        def stop_at_check(update: core.JobUpdate) -> None:
            if update.state == core.JobState.CHECKING:
                cancelled.set()

        result, = core.transcode_batch(self.config, log=lambda _: None, should_cancel=cancelled.is_set,
                                       on_progress=stop_at_check)
        self.assertTrue(result.cancelled)
        self.assertTrue(self.clip.exists())
        self.assertFalse(any(self.output.iterdir()))
        self.assertFalse(any(self.processed.iterdir()))


class ValidationTests(unittest.TestCase):
    def test_invalid_values(self) -> None:
        config = core.TranscodeConfig(Path("input"), Path("output"))
        for values in ({"crf": 0}, {"fps": 0}, {"volume": float("nan")}, {"speed": float("inf")},
                       {"target_duration": -2}, {"freeze_duration": float("inf")}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                core.validate_config(replace(config, **values))
        with self.assertRaises(ValueError):
            core.parse_folder("    ")

    def test_silent_subprocess_can_be_cancelled(self) -> None:
        cancel = threading.Event()
        timer = threading.Timer(0.2, cancel.set)
        timer.start()
        self.addCleanup(timer.cancel)
        start = time.monotonic()
        status = media.run_subprocess_streaming(
            [sys.executable, "-c", "import time; time.sleep(10)"], should_cancel=cancel.is_set
        )
        self.assertEqual(status, 130)
        self.assertLess(time.monotonic() - start, 5)
