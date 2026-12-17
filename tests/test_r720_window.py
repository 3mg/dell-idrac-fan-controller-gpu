"""Cross the actual guest file and QGA text boundary without a GPU or a fan."""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import r720_host as host
import r720_window as window
from test_r720_host import BOOT, NEW_BOOT, FANS, TEMPS, GPU, Bench, guest
from r720_curve import Channels, Reference, StockCurve


def packet(seq, row, boot=BOOT, live=False, uptime=None, alarm=0, hot=0, wide=0):
    xml = GPU.replace("<gpu>", "<gpu><uuid>GPU-1</uuid>")
    if live:
        xml = xml.replace("Not Active", "Active", 1)
    reply = json.loads(guest(xml, boot=boot, seq=seq, uptime=uptime))
    reason = "memory" if alarm else "none"
    reply["out-data"] = f"{row} {hot} {wide} {alarm} {reason}" + "\n" + reply["out-data"]
    return json.dumps(reply)


class WindowTests(unittest.TestCase):
    def test_sampling_windows_and_critical_causes(self):
        h = window.HeatHistory()
        for i, t in enumerate([85, 84, 85, 84, 85], 1):
            h.record(i, 82, t)
            self.assertEqual(h.wide, 0 if i < 5 else 5)
        self.assertEqual((h.alarm, h.reason), (0, "none"))
        for i in range(6, 12):
            h.record(i, 82, 85)
        self.assertEqual(h.alarm, 0)
        h.record(12, 82, 85)
        self.assertEqual((h.alarm, h.reason), (12, "persistent"))
        h.record(13, 82, 86)
        self.assertEqual((h.alarm, h.reason), (13, "memory"))
        h.record(14, 84, 83)
        self.assertEqual((h.alarm, h.reason), (14, "core"))
        for i in range(15, 30):
            h.record(i, 82, 83)
        h.record(30, 82, 85)
        self.assertEqual((h.hot, h.wide, h.alarm), (30, 13, 14))

    def test_between_poll_severity_and_deduplication(self):
        gate = host.GuestSequence(True)
        for i, hot, wide, expected in [(0, 0, 0, "clear"), (1, 100.5, 0, "peak"),
                                       (2, 102, 102, "sustained"), (3, 102, 102, "clear")]:
            reply = packet(i, f"{BOOT} GPU-1 {100+i} 0", hot=hot, wide=wide)
            with patch("r720_host.read", side_effect=[FANS, TEMPS, reply]):
                _, sample = host.sample(789, gate)
            self.assertEqual(sample.memory_event, expected)
            self.assertFalse(sample.peak_alarm)
        for line in ("100 0 0", "100 0 100 101 0 none", "100 0 0 0 99 none", "100 0 0 0 0 core"):
            with self.assertRaises((ValueError, host.GuestUnavailable)):
                gate.observe_window(f"{BOOT} GPU-1 {line}", BOOT, "GPU-1", 100)

    def test_flag_between_scans_counted_once_and_live_alarm_still_works(self):
        sequence = host.GuestSequence(window=True)
        for t, last, expected in [(100, 0, False), (107, 103, True), (114, 103, False), (121, 103, True)]:
            with patch("time.time", return_value=1750000000 + t):
                data = packet(0, f"{BOOT} GPU-1 {t} {last}", live=t == 121, uptime=t)
                with patch("r720_host.read", side_effect=[FANS, TEMPS, data]) as read:
                    _, sample = host.sample(789, sequence)
                self.assertEqual(sample.thermal, expected)
                self.assertIn("/run/r720-thermal/latest", read.call_args.args[-1])

    def test_bad_history_cannot_authorize_manual_cooling(self):
        bad = ["", "stale", f"{NEW_BOOT} GPU-1 99 0", f"{BOOT} GPU-2 99 0",
               *(f"{BOOT} GPU-1 {pair}" for pair in ("nan 0", "99 nan", "96 0", "101 0", "99 100", "99 -1"))]
        for line in bad:
            with self.subTest(line=line), patch("r720_host.read", return_value=packet(0, line)):
                with self.assertRaises(host.GuestUnavailable):
                    host.guest_gpu(789, host.GuestSequence(window=True))

    def test_stalled_frame_and_new_boot(self):
        gate = host.GuestSequence(window=True)
        line = f"{BOOT} GPU-1 100 0"
        with patch("r720_host.read", side_effect=[packet(0, line), packet(1, line),
                                                  packet(2, f"{NEW_BOOT} GPU-1 101 99", NEW_BOOT)]):
            host.guest_gpu(789, gate)
            with self.assertRaises(host.GuestUnavailable):
                host.guest_gpu(789, gate)
            self.assertFalse(host.guest_gpu(789, gate)[1])
            self.assertFalse(gate.between_polls)

    def test_missing_window_releases_all_channels_before_retry(self):
        stock = StockCurve([Reference(22, 31, (40, 42), (4440, 4440, 4320, 5280, 6120, 6120))])
        frames = [packet(i, f"{BOOT} GPU-1 {100+i} 0") for i in range(7)]
        frames[3] = guest(seq=3)  # Fresh XML, but the history file disappeared.
        bench = Bench(frames)
        env = {"WATCHDOG_PID": str(os.getpid()), "WATCHDOG_USEC": "20000000"}
        with patch.dict(os.environ, env), patch.object(Path, "read_text", return_value="PowerEdge R720"), \
             patch("r720_host.read", side_effect=bench.read), patch("r720_host.notify"), \
             patch("r720_host.request_local_auto", side_effect=bench.auto), patch("time.sleep"), \
             patch("builtins.print"), self.assertRaises(StopIteration):
            host.run(789, True, lambda: Channels(stock, True), window=True)
        self.assertEqual([(t, mode) for t, mode in bench.actions if isinstance(mode, str)],
                         [(0, "auto"), (3, "manual"), (4, "auto"), (7, "manual"), (8, "auto")])

    def test_guest_publishes_last_hit_and_stops_on_sampling_gap(self):
        readings = ["GPU-1, Not Active, 82, 85", "GPU-1, Active, 82, 84",
                    "GPU-1, Not Active, 82, 83", "GPU-1, Not Active, 82, 83"]
        with tempfile.TemporaryDirectory() as td:
            directory = Path(td)
            with patch.object(Path, "read_text", side_effect=[BOOT, "100", "101", "102", "108"]), \
                 patch("subprocess.check_output", side_effect=readings), patch("time.sleep"), \
                 self.assertRaisesRegex(RuntimeError, "interrupted"):
                window.capture(directory)
            self.assertEqual((directory / "latest").read_text(), f"{BOOT} GPU-1 102.0 101.0 100.0 0.0 0.0 none\n")
            self.assertFalse((directory / "next").exists())

    def test_critical_memory_alarm_forces_full_cooling_then_ends_session(self):
        stock = StockCurve([Reference(22, 31, (40, 42), (4440, 4440, 4320, 5280, 6120, 6120))])
        frames = [packet(i, f"{BOOT} GPU-1 {100+i} 0", alarm=102.5 if i >= 3 else 0)
                  for i in range(5)]
        bench = Bench(frames)
        env = {"WATCHDOG_PID": str(os.getpid()), "WATCHDOG_USEC": "20000000"}
        with patch.dict(os.environ, env), patch.object(Path, "read_text", return_value="PowerEdge R720"), \
             patch("r720_host.read", side_effect=bench.read), patch("r720_host.notify"), \
             patch("r720_host.request_local_auto", side_effect=bench.auto), patch("time.sleep"), \
             patch("builtins.print"):
            host.run(789, True, lambda: Channels(stock, True, [4, 5, 6]), window=True)
        self.assertIn((4, 100), bench.actions)
        self.assertEqual(bench.actions[-1], (5, "auto"))

    def test_invalid_temperature_rejected_by_collector(self):
        with patch("subprocess.check_output", return_value="GPU-1, Active, 82, 0"), \
             patch.object(Path, "read_text", side_effect=[BOOT, "100"]), self.assertRaises(ValueError):
            runpy.run_path(window.__file__, run_name="__main__")

    def test_guest_entry_stops_before_writing_an_unknown_flag(self):
        with patch("subprocess.check_output", return_value="GPU-1, N/A, 82, 84"), \
             patch.object(Path, "read_text", side_effect=[BOOT, "100"]), self.assertRaises(KeyError):
            runpy.run_path(window.__file__, run_name="__main__")

    def test_option_requires_trim(self):
        with patch.object(sys, "argv", ["host", "--vm", "789", "--thermal-window"]), \
             patch("sys.stderr"), self.assertRaises(SystemExit):
            host.main()
