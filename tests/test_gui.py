from __future__ import annotations

import os
import sys
import time
import unittest
from errno import ENOSPC
from unittest.mock import patch

from ppt_video_transcoder_gui import core, gui
from tests.test_transcoder import IsolatedBatch, damage_middle_frame, make_clip


@unittest.skipIf(sys.platform.startswith("linux") and not os.environ.get("DISPLAY"), "Tk needs a display")
class GuiTests(IsolatedBatch):
    def create_app(self) -> gui.VideoTranscoderGUI:
        app = gui.VideoTranscoderGUI(self.root / "settings.json")
        app.withdraw()
        app.update()
        return app

    def wait_until_idle(self, app: gui.VideoTranscoderGUI) -> None:
        deadline = time.monotonic() + 60
        while app.worker_thread is not None and time.monotonic() < deadline:
            app.update()
            time.sleep(0.02)
        if app.worker_thread is not None:
            self.fail(app.log_text.get("1.0", "end"))

    def test_scan_recalculates_then_converts_and_remembers_settings(self) -> None:
        make_clip(self.input / "long.mp4", 4)
        app = self.create_app()
        try:
            app.input_dir_var.set(str(self.input))
            app.output_dir_var.set(str(self.output))
            app.auto_speed_var.set(True)
            app.target_duration_var.set(3.0)
            self.assertTrue(app.speed_spin.instate(["disabled"]))
            self.assertTrue(app.target_duration_entry.instate(["!disabled"]))
            app.scan_files()
            self.wait_until_idle(app)
            self.assertEqual(len(app.rows), 2)
            self.assertFalse(self.processed.exists())
            self.assertFalse(self.output.exists())
            app.target_duration_var.set(2.0)
            speeds = {app.table.set(row, "speed") for row in app.rows.values()}
            self.assertEqual(speeds, {"0.5×", "2×"})
            with patch.object(core, "probe_video", wraps=core.probe_video) as probe:
                app.start_transcode()
                self.wait_until_idle(app)
                self.assertEqual(probe.call_count, 2)  # Verify outputs, reuse unchanged source scans.
            self.assertEqual(len(list(self.output.glob("*.mp4"))), 2)
            self.assertEqual(len(list(self.processed.glob("*.mp4"))), 2)
            self.assertEqual(app.overall_progress["value"], 100)
            self.assertEqual(app.current_progress["value"], 100)
            for row in app.rows.values():
                self.assertEqual(app.table.set(row, "state"), "已完成")
        finally:
            app.close()
        app = self.create_app()
        try:
            config = app.make_config()
            self.assertEqual(config.input_dir, self.input)
            self.assertEqual(config.output_dir, self.output)
            self.assertEqual(config.target_duration, 2.0)
            app.input_dir_var.set("   ")
            with self.assertRaises(ValueError):
                app.make_config()
        finally:
            app.close()

    def test_close_while_encoding_cancels_and_cleans_up(self) -> None:
        app = self.create_app()
        app.input_dir_var.set(str(self.input))
        app.output_dir_var.set(str(self.output))
        app.auto_speed_var.set(True)
        app.target_duration_var.set(300)
        app.preset_var.set("veryslow")
        app.start_transcode()
        deadline = time.monotonic() + 15
        while not list(self.output.glob("*.part")) and time.monotonic() < deadline:
            app.update()
            time.sleep(0.02)
        running = bool(list(self.output.glob("*.part")))
        app.close()
        self.wait_until_idle(app)
        self.assertTrue(running)
        self.assertTrue(self.clip.is_file())
        self.assertFalse(any(self.output.iterdir()))
        self.assertFalse(any(self.processed.iterdir()))

    def test_preview_discards_broken_duration_and_reuses_valid_checks(self) -> None:
        good = self.input / "long.mp4"
        bad = self.input / "damaged.mp4"
        make_clip(good, 2)
        make_clip(bad, 4)
        damage_middle_frame(bad)
        app = self.create_app()
        try:
            app.input_dir_var.set(str(self.input))
            app.output_dir_var.set(str(self.output))
            app.encoder_var.set("cpu")
            app.auto_speed_var.set(True)
            app.target_mode_var.set("longest")
            app.scan_files()
            self.wait_until_idle(app)
            self.assertNotIn(bad, app.scanned)
            self.assertEqual(app.table.set(app.rows[bad], "state"), "失败")
            self.assertEqual(app.computed_duration_var.get(), "2")
            app.target_mode_var.set("shortest")
            self.assertEqual(app.computed_duration_var.get(), "1")
            app.target_mode_var.set("longest")
            self.assertEqual(app.computed_duration_var.get(), "2")
            self.assertEqual(app.table.set(app.rows[bad], "target"), "—")
            app.mute_var.set(True)
            self.assertEqual(app.computed_duration_var.get(), "待扫描")
            app.mute_var.set(False)
            self.assertEqual(app.computed_duration_var.get(), "2")
            self.assertFalse(app.history.path.exists())
            bad.unlink()
            with patch.object(core, "verify_decoding", wraps=core.verify_decoding) as verify:
                app.start_transcode()
                self.wait_until_idle(app)
                verify.assert_not_called()
            self.assertEqual(len(list(self.output.glob("*.mp4"))), 2)
        finally:
            app.close()

    def test_disk_full_leaves_remaining_rows_unprocessed(self) -> None:
        make_clip(self.input / "another.mp4")
        app = self.create_app()
        try:
            app.input_dir_var.set(str(self.input))
            app.output_dir_var.set(str(self.output))
            app.encoder_var.set("cpu")
            with patch.object(core, "_encode", side_effect=OSError(ENOSPC, "full")) as encode:
                app.start_transcode()
                self.wait_until_idle(app)
            encode.assert_called_once()
            self.assertIn("磁盘空间不足", app.status_var.get())
            self.assertEqual([app.table.set(row, "state") for row in app.rows.values()], ["失败", "未处理"])
            self.assertEqual(len(list(self.input.iterdir())), 2)
            self.assertFalse(any(self.output.iterdir()))
        finally:
            app.close()

    def test_dynamic_modes_and_history_retry_after_restart(self) -> None:
        make_clip(self.input / "long.mp4", 3)
        broken = self.input / "broken.mp4"
        broken.write_bytes(b"bad original")
        app = self.create_app()
        try:
            app.input_dir_var.set(str(self.input))
            app.output_dir_var.set(str(self.output))
            app.encoder_var.set("cpu")
            app.auto_speed_var.set(True)
            app.target_mode_var.set("longest")
            self.assertEqual(app.target_mode_box.get(), "按最长视频")
            self.assertTrue(app.target_duration_entry.instate(["disabled"]))
            app.scan_files()
            self.wait_until_idle(app)
            self.assertEqual(len(app.rows), 3)
            self.assertEqual(app.computed_duration_var.get(), "3")
            self.assertFalse(app.history.path.exists())
            self.assertEqual(app.table.set(app.rows[self.clip], "target"), "00:03")
            with patch.object(core, "probe_video") as probe:
                app.target_mode_var.set("shortest")
                self.assertEqual(app.computed_duration_var.get(), "1")
                self.assertEqual(app.table.set(app.rows[self.input / "long.mp4"], "speed"), "3×")
                probe.assert_not_called()
            app.start_transcode()
            self.wait_until_idle(app)
            self.assertEqual(len(app.rows), 3)
            app.table.selection_set(app.rows[self.clip])
            app.update()
            self.assertTrue(app.retry_button.instate(["disabled"]))
            app.table.selection_set(app.rows[broken])
            app.update()
            self.assertTrue(app.retry_button.instate(["!disabled"]))
            self.assertEqual(app.table.set(app.rows[self.clip], "encoder"), "CPU")
        finally:
            app.close()

        app = self.create_app()
        try:
            self.assertEqual(app.encoder_var.get(), "cpu")
            self.assertEqual(app.target_mode_var.get(), "shortest")
            app.input_dir_var.set(str(self.root / "another-input"))
            app.output_dir_var.set(str(self.root / "another-output"))
            app.tabs.select(app.history_panel)
            app.update()
            panel = app.history_panel
            self.assertEqual(len(panel.items), 3)
            self.assertIn("按最短视频", panel.batch_label.get())
            self.assertEqual(panel.current_batch.total, 3)
            self.assertFalse(app.progress_frame.winfo_manager())
            with patch.object(app, "_open_folder") as opened:
                app.open_output_dir()
                opened.assert_called_once_with(str(self.output), existing_only=True)
            failed, = [row for row, task in panel.items.items() if task.retryable]
            panel.table.selection_set(failed)
            app.update()
            self.assertTrue(app.retry_button.instate(["!disabled"]))
            broken.unlink()
            make_clip(broken, 2)
            other = self.input / "unrelated.mp4"
            make_clip(other, 5)
            app.target_mode_var.set("longest")
            app.retry_button.invoke()
            self.wait_until_idle(app)
            self.assertEqual(list(app.rows), [broken])
            self.assertEqual(app.table.set(app.rows[broken], "target"), "00:01")
            self.assertEqual(app.computed_duration_var.get(), "1")
            with patch.object(app, "_open_folder") as opened:
                app.open_processed_dir()
                opened.assert_called_once_with(str(self.input), archive=True, existing_only=True)
            self.assertEqual(list(self.input.iterdir()), [other])
            retry, original = app.history.batches()
            self.assertEqual(retry.target, original.target)
            self.assertTrue(any(task.resolved for task in app.history.tasks(original.id)))
            self.assertFalse(any(task.retryable for task in app.history.tasks(original.id)))
        finally:
            app.close()
