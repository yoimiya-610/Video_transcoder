from __future__ import annotations

import threading
import unittest
from concurrent.futures import CancelledError
from dataclasses import replace
from errno import ENOSPC
from unittest.mock import patch

from ppt_video_transcoder_gui import core, encoders, media
from ppt_video_transcoder_gui.history import HISTORY_NAME, History
from tests.test_transcoder import FFMPEG, IsolatedBatch, damage_middle_frame, make_clip


class EncoderTests(unittest.TestCase):
    def test_hardware_failure_signals(self) -> None:
        for message in (
            "[h264_nvenc @ 0] [error] OpenEncodeSessionEx failed: out of memory",
            "[h264_qsv @ 0] [error] Error initializing the encoder: device failed",
            "[h264_amf @ 0] [error] CreateComponent(AMFVideoEncoderVCE_AVC) failed",
            "[vost#0:0/h264_nvenc @ 0] [error] Error while opening encoder - maybe incorrect parameters",
            "Cannot load nvcuda.dll",
        ):
            with self.subTest(message=message):
                self.assertEqual(encoders.failure_kind(message), encoders.FailureKind.HARDWARE)

    def test_probe_order_and_cpu_fallback(self) -> None:
        log = []
        with patch.object(encoders, "_probe", side_effect=["driver absent", ""]) as probe:
            self.assertEqual(encoders.select_encoder(FFMPEG, "auto", log.append), "qsv")
            self.assertEqual([call.args[1] for call in probe.call_args_list], ["nvenc", "qsv"])
        with patch.object(encoders, "_probe", return_value="not available") as probe:
            self.assertEqual(encoders.select_encoder(FFMPEG, "auto", log.append), "cpu")
            self.assertEqual(probe.call_count, 3)
            self.assertEqual(encoders.select_encoder(FFMPEG, "cpu", log.append), "cpu")
            self.assertEqual(probe.call_count, 3)
            self.assertEqual(encoders.select_encoder(FFMPEG, "amf", log.append), "cpu")
            self.assertEqual(probe.call_count, 4)
        self.assertIn("CPU", log[-1])

    def test_non_cpu_arguments_support_every_quality_preset(self) -> None:
        for encoder, quality_flag in (("nvenc", "-cq"), ("qsv", "-global_quality"), ("amf", "-qp_i")):
            for preset in core.PRESETS:
                with self.subTest(encoder=encoder, preset=preset):
                    options = encoders.encoder_options(encoder, preset, 21)
                    self.assertIn(f"h264_{encoder}", options)
                    self.assertNotIn("-crf", options)
                    self.assertEqual(options[options.index(quality_flag) + 1], "21")


class BatchFeatureTests(IsolatedBatch):
    def setUp(self) -> None:
        super().setUp()
        self.history = History(self.root / HISTORY_NAME)
        self.messages = []

    def test_fallback_removes_partial_hardware_output_before_cpu_attempt(self) -> None:
        real = core.run_subprocess_streaming
        attempts = []

        def encode(command, receive, cancel):
            encoder = command[command.index("-c:v") + 1]
            attempts.append(encoder)
            path = self.output / command[-1]
            self.assertFalse(path.exists())
            if encoder == "h264_nvenc":
                path.write_bytes(b"partial data")
                receive("[h264_nvenc @ 0] [error] InitializeEncoder failed: invalid param")
                receive("[vf#0:0 @ 0] [error] Error sending frames to consumers: Invalid argument")
                receive("[out#0/mp4 @ 0] [error] Nothing was written into output file")
                return 1
            return real(command, receive, cancel)

        config = replace(self.config, encoder="auto", target_duration=2)
        with patch.object(core, "select_encoder", return_value="nvenc"), patch.object(
            core, "run_subprocess_streaming", side_effect=encode
        ):
            run = self.history.run(config, log=self.messages.append)
        self.assertEqual(attempts, ["h264_nvenc", "libx264"])
        self.assertEqual(run.results[0].encoder, "cpu")
        task, = self.history.tasks(run.batch_id)
        self.assertEqual(task.state, core.JobState.COMPLETE)
        self.assertEqual(task.encoder, "cpu")
        self.assertEqual(task.output_duration, 2)
        self.assertEqual(self.history.batches()[0].config.encoder, "auto")
        self.assertFalse(list(self.output.glob("*.part")))
        self.assertTrue(task.archived.exists())
        self.assertTrue(task.destination.exists())

    def test_cancel_during_gpu_encode_never_retries_or_archives(self) -> None:
        config = replace(self.config, encoder="auto")
        with patch.object(core, "select_encoder", return_value="nvenc"), patch.object(
            core, "_encode", side_effect=CancelledError
        ) as encode:
            run = self.history.run(config, log=self.messages.append)
        encode.assert_called_once()
        self.assertTrue(run.results[0].cancelled)
        self.assertFalse(run.retries)
        self.assertTrue(self.clip.exists())
        self.assertFalse(list(self.output.iterdir()))
        self.assertIn("已取消", self.history.batches()[0].summary)
        task, = self.history.tasks(run.batch_id)
        self.assertFalse(task.retryable)
        self.assertIsNone(task.destination)

    def test_non_gpu_errors_are_not_retried(self) -> None:
        config = replace(self.config, encoder="nvenc")
        session = "[h264_nvenc @ 0] [error] InitializeEncoder failed: invalid param"
        for lines in (
            ["[h264 @ 0] [error] Invalid NAL unit size", session],
            [session, "[aac @ 0] [error] Error submitting packet to decoder"],
            ["[out#0/mp4 @ 0] [error] Permission denied", session],
            ["[vf#0:0 @ 0] [error] Error reinitializing filters!"],
            ["[vost#0:0/h264_nvenc @ 0] [error] Could not open encoder before EOF"],
            ["[error] Unspecified failure"],
            [],
        ):
            with self.subTest(lines=lines):
                def fail(_cmd, receive, _cancel):
                    for line in lines:
                        receive(line)
                    return 1

                with patch.object(core, "select_encoder", return_value="nvenc"), patch.object(
                    core, "run_subprocess_streaming", side_effect=fail
                ) as attempt:
                    result, = core.transcode_batch(config, log=self.messages.append)
                self.assertEqual(attempt.call_count, 1)
                self.assertFalse(result.ok)
                self.assertEqual(result.encoder, "nvenc")
                self.assertTrue(self.clip.exists())
                self.assertFalse(any(self.output.iterdir()))

    def test_output_check_failure_does_not_trigger_cpu(self) -> None:
        with patch.object(core, "select_encoder", return_value="nvenc"), patch.object(
            core, "_encode", return_value=30
        ) as encode, patch.object(core, "_verify_output", side_effect=ValueError("invalid output")):
            result, = self.batch(encoder="nvenc")
        encode.assert_called_once()
        self.assertFalse(result.ok)
        self.assertTrue(self.clip.exists())

    def test_disk_full_stops_batch_without_cpu_retry(self) -> None:
        other = self.input / "second.mp4"
        make_clip(other)
        config = replace(self.config, encoder="nvenc")

        def full(_cmd, receive, _cancel):
            receive("[h264_nvenc @ 0] [error] InitializeEncoder failed")
            receive("[out#0/mp4 @ 0] [error] No space left on device")
            return 1

        with patch.object(core, "select_encoder", return_value="nvenc"), patch.object(
            core, "run_subprocess_streaming", side_effect=full
        ) as encode:
            run = self.history.run(config, log=self.messages.append)
        encode.assert_called_once()
        result, = run.results
        self.assertFalse(result.ok)
        self.assertIn("磁盘空间不足", result.message)
        self.assertEqual(set(self.input.iterdir()), {self.clip, other})
        self.assertFalse(any(self.output.iterdir()))
        batch, = self.history.batches()
        self.assertEqual(batch.total, 2)
        self.assertIn("磁盘空间不足", batch.summary)
        self.assertNotIn("取消", batch.summary)
        self.assertEqual(len(self.history.tasks(batch.id)), 1)

    def test_disk_full_return_codes_without_diagnostics(self) -> None:
        for code in (-ENOSPC, 2**32 - ENOSPC):
            with self.subTest(code=code), patch.object(core, "run_subprocess_streaming", return_value=code):
                result, = self.batch()
                self.assertTrue(result.disk_full)
                self.assertTrue(self.clip.exists())

    def test_os_disk_full_before_encoding_keeps_pending_files(self) -> None:
        make_clip(self.input / "another.mp4")
        with patch.object(core, "_check_writable", side_effect=OSError(ENOSPC, "full")), patch.object(
            core, "_encode"
        ) as encode:
            result, = self.batch()
        encode.assert_not_called()
        self.assertTrue(result.disk_full)
        self.assertEqual(len(list(self.input.iterdir())), 2)

    def check_damaged_extreme(self, mode: str, seconds: float, target: float) -> None:
        make_clip(self.input / "other.mp4", 2)
        bad = self.input / "damaged.mp4"
        make_clip(bad, seconds)
        damage_middle_frame(bad)
        original = bad.read_bytes()
        self.assertEqual(media.probe_video(FFMPEG, bad).duration, seconds)
        run = self.history.run(replace(self.config, target_mode=mode), log=self.messages.append)
        self.assertEqual(self.history.batches(run.batch_id)[0].target, target)
        self.assertEqual([r.output_duration for r in run.results if r.ok], [target, target])
        self.assertEqual(list(run.retries), [bad])
        self.assertEqual(list(self.input.iterdir()), [bad])
        self.assertEqual(bad.read_bytes(), original)
        retry = self.history.retry(run.retries[bad].task_id)
        self.assertEqual(retry.config.target_duration, target)

    def test_damaged_longest_cannot_set_duration(self) -> None:
        self.check_damaged_extreme("longest", 4, 2)

    def test_damaged_shortest_cannot_set_duration(self) -> None:
        with patch.object(media.shutil, "which", return_value=None):
            self.check_damaged_extreme("shortest", 0.5, 1)

    def test_only_extreme_candidates_require_full_decoding(self) -> None:
        middle = self.input / "middle.mp4"
        longest = self.input / "longest.mp4"
        make_clip(middle, 1.5)
        make_clip(longest, 2)
        with patch.object(core, "verify_decoding", wraps=core.verify_decoding) as verify:
            self.batch(dry_run=True)
            self.batch(dry_run=True, target_duration=2)
            verify.assert_not_called()
            self.batch(dry_run=True, target_mode="shortest")
            self.assertEqual([call.args[1] for call in verify.call_args_list], [self.clip])
            verify.reset_mock()
            results = self.batch(target_mode="longest")
            self.assertTrue(all(result.ok for result in results))
            self.assertEqual([call.args[1] for call in verify.call_args_list], [longest])

    def test_all_damaged_frames_skip_encoder_detection(self) -> None:
        damage_middle_frame(self.clip)
        config = replace(self.config, target_mode="longest", encoder="auto")
        with patch.object(core, "select_encoder") as select:
            run = self.history.run(config, log=self.messages.append)
        select.assert_not_called()
        self.assertFalse(run.results[0].ok)
        self.assertIsNone(self.history.batches()[0].target)
        self.assertTrue(self.clip.exists())
        self.assertFalse(self.output.exists())

    def test_cancel_candidate_check_before_selecting_encoder(self) -> None:
        event = threading.Event()

        def interrupt(update):
            if update.state == core.JobState.VALIDATING:
                event.set()

        config = replace(self.config, target_mode="shortest", encoder="auto")
        with patch.object(core, "select_encoder") as select:
            run = self.history.run(config, log=self.messages.append, should_cancel=event.is_set, on_progress=interrupt)
        select.assert_not_called()
        self.assertFalse(run.results)
        self.assertFalse(run.retries)
        self.assertIn("已取消", self.history.batches()[0].summary)
        self.assertTrue(self.clip.exists())
        self.assertFalse(self.output.exists())

    def test_same_path_success_only_resolves_its_retry_chain(self) -> None:
        original = self.clip.read_bytes()
        self.clip.write_bytes(b"broken")
        first = self.history.run(self.config, log=self.messages.append).retries[self.clip]
        second = self.history.run(self.config, log=self.messages.append).retries[self.clip]
        nested = self.history.run(first, log=self.messages.append).retries[self.clip]
        sibling = self.history.run(first, log=self.messages.append).retries[self.clip]
        self.clip.write_bytes(original)
        ordinary = self.history.run(self.config, log=self.messages.append)
        self.assertTrue(ordinary.results[0].ok)
        saved = History(self.history.path)
        for retry in (first, second, nested, sibling):
            self.assertTrue(saved.tasks(task_id=retry.task_id)[0].retryable)
        self.clip.write_bytes(original)
        fixed = saved.run(saved.retry(nested.task_id), log=self.messages.append)
        self.assertTrue(fixed.results[0].ok)
        for retry in (first, nested, sibling):
            self.assertTrue(saved.tasks(task_id=retry.task_id)[0].resolved)
            with self.assertRaises(ValueError):
                saved.retry(retry.task_id)
        self.assertTrue(saved.tasks(task_id=second.task_id)[0].retryable)
        self.assertEqual(saved.retry(second.task_id).source, self.clip)

    def test_longest_shortest_use_readable_sources_and_same_frame_count(self) -> None:
        other = self.input / "long.mp4"
        make_clip(other, 2.1)
        bad = self.input / "unreadable.mp4"
        bad.write_bytes(b"not a video")
        for mode, frames in (("shortest", 29), ("longest", 61)):
            with self.subTest(mode=mode):
                preview = self.batch(target_mode=mode, fps=29, dry_run=True)
                self.assertEqual(len(preview), 3)
                for result in preview:
                    if result.source != bad:
                        self.assertAlmostEqual(result.source_duration / result.speed, frames / 29)
                    else:
                        self.assertFalse(result.ok)
        self.assertFalse(self.output.exists())
        run = self.history.run(replace(self.config, fps=29, target_mode="longest"), log=self.messages.append)
        batch, = self.history.batches()
        self.assertEqual(batch.target, 61 / 29)
        self.assertEqual(batch.config.target_mode, "longest")
        self.assertEqual(batch.total, 3)
        self.assertIn("部分失败", batch.summary)
        self.assertEqual(list(self.input.iterdir()), [bad])
        for result in run.results:
            if result.ok:
                self.assertEqual(media.probe_video(FFMPEG, result.destination).frames, 61)

        # Fix one file and add a longer, unrelated one after the rest have been archived.
        bad.unlink()
        make_clip(bad, 0.5)
        unrelated = self.input / "new.mp4"
        make_clip(unrelated, 4)
        saved = History(self.history.path)
        task, = [task for task in saved.tasks(batch.id) if task.retryable]
        retry = saved.retry(task.id)
        with patch.object(core, "iter_video_files", side_effect=AssertionError("rescan during retry")):
            rerun = saved.run(retry, log=self.messages.append)
        only, = rerun.results
        self.assertEqual(only.source, bad)
        self.assertEqual(media.probe_video(FFMPEG, only.destination).frames, 61)
        self.assertEqual(list(self.input.iterdir()), [unrelated])
        self.assertEqual(saved.batches()[0].retry_of, task.id)
        self.assertTrue(saved.tasks(task_id=task.id)[0].resolved)
        with self.assertRaises(ValueError):
            saved.retry(task.id)

    def test_unreadable_batch_does_not_choose_a_fake_duration(self) -> None:
        self.clip.write_bytes(b"broken")
        config = replace(self.config, encoder="auto", target_mode="shortest")
        with patch.object(core, "select_encoder") as encoder:
            run = self.history.run(config, log=self.messages.append)
        encoder.assert_not_called()
        self.assertFalse(run.results[0].ok)
        self.assertIsNone(self.history.batches()[0].target)
        self.assertTrue(self.clip.exists())
        self.assertFalse(self.output.exists())
        self.assertFalse(self.processed.exists())

    def test_changed_input_after_analysis_never_replaces_the_plan(self) -> None:
        config = replace(self.config, target_mode="shortest")

        def swap(_config, _count):
            self.clip.write_bytes(b"replacement")

        result, = core.transcode_batch(config, log=self.messages.append, on_plan=swap)
        self.assertFalse(result.ok)
        self.assertEqual(self.clip.read_bytes(), b"replacement")
        self.assertFalse(self.output.exists())

    def test_interrupted_analysis_cannot_start_encoding(self) -> None:
        event = threading.Event()

        def interrupt(update):
            if update.state == core.JobState.ANALYZING:
                event.set()

        config = replace(self.config, target_mode="longest", encoder="auto")
        run = self.history.run(config, log=self.messages.append, should_cancel=event.is_set, on_progress=interrupt)
        self.assertFalse(run.results)
        self.assertIn("已取消", self.history.batches()[0].summary)
        self.assertTrue(self.clip.exists())
        self.assertFalse(self.output.exists())

    def test_storage_failure_does_not_lose_files_or_live_retry(self) -> None:
        self.history.path.write_bytes(b"not an SQLite file")
        bad = self.input / "broken.mp4"
        bad.write_bytes(b"unreadable")
        run = self.history.run(self.config, log=self.messages.append)
        self.assertTrue(run.warning)
        self.assertFalse(run.batch_id)
        self.assertEqual(self.history.path.read_bytes(), b"not an SQLite file")
        self.assertTrue(self.processed.joinpath(self.clip.name).is_file())
        self.assertEqual(list(self.input.iterdir()), [bad])
        self.assertIsNone(run.retries[bad].task_id)
        bad.unlink()
        make_clip(bad)
        retry = self.history.run(run.retries[bad], log=self.messages.append)
        self.assertTrue(retry.results[0].ok)

    def test_retry_rejects_missing_and_out_of_scope_files(self) -> None:
        other = self.root / "not-in-input.mp4"
        other.write_bytes(b"kept")
        with self.assertRaises(ValueError):
            core.transcode_batch(self.config, only_source=other)
        with self.assertRaises(FileNotFoundError):
            core.transcode_batch(self.config, only_source=self.input / "missing.mp4")
        self.assertEqual(other.read_bytes(), b"kept")
        self.assertTrue(self.clip.exists())
        self.assertFalse(self.output.exists())
