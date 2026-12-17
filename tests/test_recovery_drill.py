import os
import socket
import subprocess
import unittest
from unittest.mock import patch

from recovery_drill import exercise, request_local_auto
from safety_guard import watch_heartbeats


class RecoveryTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "fork"), "requires POSIX")
    def test_dead_and_frozen_workers(self):
        for fault in ("death", "freeze"):
            calls = []
            elapsed = exercise(fault, 0.35, lambda: calls.append("AUTO"))
            self.assertEqual(calls, ["AUTO"])
            self.assertGreaterEqual(elapsed, 0.35)

    def test_bad_sender(self):
        for value in (b"nan", b"0", b"not a timestamp", b"1" * 70):
            a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            calls = []
            with a, b, self.assertRaises(ValueError):
                b.send(value)
                watch_heartbeats(a, 1, lambda: calls.append("AUTO"))
            self.assertEqual(calls, ["AUTO"])

    @patch("recovery_drill.time.sleep")
    @patch("recovery_drill.os.geteuid", return_value=1000)
    @patch("recovery_drill.subprocess.run")
    def test_auto_only_retry(self, run, euid, sleep):
        run.side_effect = [subprocess.TimeoutExpired("ipmitool", 6),
                           subprocess.CalledProcessError(1, "ipmitool"), None]
        request_local_auto()
        self.assertEqual(run.call_count, 3)
        for call in run.call_args_list:
            self.assertEqual(call.args[0], ["/usr/bin/sudo", "-n", "/usr/bin/ipmitool",
                             "-I", "open", "raw", "0x30", "0x30", "0x01", "0x01"])
            self.assertTrue(call.kwargs["check"])
            self.assertEqual(call.kwargs["timeout"], 6)

    @patch("recovery_drill.time.sleep")
    @patch("recovery_drill.subprocess.run", side_effect=OSError)
    def test_persistent_failure(self, run, sleep):
        with self.assertRaises(OSError):
            request_local_auto()
        self.assertEqual(run.call_count, 3)

    @patch("recovery_drill.subprocess.run")
    @patch("recovery_drill.build_ipmi_control_command")
    def test_rejects_non_auto(self, builder, run):
        builder.return_value.argv = ["ipmitool", "raw", "0x30", "0x30", "0x01", "0x00"]
        with self.assertRaises(RuntimeError):
            request_local_auto()
        run.assert_not_called()
