from __future__ import annotations

import subprocess
import sys

from ppt_video_transcoder_gui.history import HISTORY_NAME, History
from tests.test_transcoder import IsolatedBatch, make_clip


class CliTests(IsolatedBatch):
    def invoke(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "ppt_video_transcoder_gui.cli", *args],
            cwd=self.root, capture_output=True, text=True, encoding="utf-8", timeout=60,
        )

    def test_preview_and_invalid_parameters_do_not_change_files(self) -> None:
        before = self.clip.read_bytes()
        preview = self.invoke("--target-duration", "2", "--dry-run")
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("[DRY-RUN]", preview.stdout)
        for args in (("--input-dir", "  "), ("--speed", "2", "--target-duration", "1"),
                     ("--target-duration", "nan"), ("--crf", "0")):
            with self.subTest(args=args):
                self.assertEqual(self.invoke(*args).returncode, 2)
        self.assertEqual(self.clip.read_bytes(), before)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.processed.exists())
        self.assertFalse((self.root / HISTORY_NAME).exists())

    def test_partial_failure_reports_nonzero_and_keeps_bad_input(self) -> None:
        bad = self.input / "damaged.mp4"
        bad.write_bytes(b"broken")
        original = self.clip.read_bytes()
        result = self.invoke("--target-duration", "2")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("部分失败", result.stdout)
        self.assertEqual(list(self.input.iterdir()), [bad])
        self.assertEqual((self.processed / self.clip.name).read_bytes(), original)
        output, = self.output.iterdir()
        self.assertRegex(output.name, r"^\d{8}_\d{6}\.mp4$")

    def test_recorded_retry_keeps_the_original_shortest_duration(self) -> None:
        history = History(self.root / HISTORY_NAME)
        self.assertIn("暂无转码历史", self.invoke("--history").stdout)
        self.assertFalse(history.path.exists())
        bad = self.input / "problem.mp4"
        bad.write_bytes(b"bad")
        result = self.invoke("--target-duration", "shortest", "--encoder", "cpu")
        self.assertEqual(result.returncode, 1)
        batch, = history.batches()
        failed, = [task for task in history.tasks(batch.id) if task.retryable]
        self.assertIn("按最短视频", self.invoke("--history").stdout)
        self.assertIn(f"--retry {failed.id}", self.invoke("--history", str(batch.id)).stdout)
        bad.unlink()
        make_clip(bad, 2)
        preview = self.invoke("--retry", str(failed.id), "--dry-run")
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertTrue(bad.exists())
        self.assertEqual(len(history.batches()), 1)
        again = self.invoke("--retry", str(failed.id))
        self.assertEqual(again.returncode, 0, again.stderr)
        fixed, = history.tasks(history.batches()[0].id)
        self.assertEqual(fixed.output_duration, 1)
        self.assertFalse(bad.exists())
        self.assertEqual(self.invoke("--retry", str(failed.id)).returncode, 2)
