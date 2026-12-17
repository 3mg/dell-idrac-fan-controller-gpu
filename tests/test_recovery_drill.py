import os
import runpy
import signal
import recovery_drill
import socket
import subprocess
import unittest
from unittest.mock import Mock, patch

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

    def test_local_driver_as_root_does_not_invoke_sudo(self):
        with patch("recovery_drill.os.geteuid", return_value=0), patch("subprocess.run") as run:
            request_local_auto()
            self.assertEqual(run.call_args.args[0][:3], ["/usr/bin/ipmitool", "-I", "open"])

    def test_sender_waits_for_supervisor_and_targets_only_itself(self):
        # Use a fake process for the unsafe handshake paths. The healthy
        # handshake and real signals also run against disposable children.
        for ready in (b"?", b"+"):
            with patch("recovery_drill.os") as child, patch("socket.socketpair") as pair:
                child.fork.return_value = 0
                child._exit.side_effect = SystemExit
                pair.return_value = Mock(), Mock()
                sender = pair.return_value[1]
                sender.recv.return_value = ready
                with self.assertRaises(SystemExit):
                    exercise("freeze", 1, Mock())
                if ready == b"+":
                    child.kill.assert_called_once_with(child.getpid(), signal.SIGSTOP)
                    sender.send.assert_called_once()
                else:
                    child.kill.assert_not_called()
                    sender.send.assert_not_called()

    @unittest.skipUnless(hasattr(os, "fork"), "requires POSIX")
    def test_a_missing_heartbeat_is_not_a_successful_drill(self):
        with patch("recovery_drill.watch_heartbeats", return_value=("timeout", 0, 1)):
            with self.assertRaisesRegex(RuntimeError, "did not reproduce"):
                exercise("freeze", 1, Mock())

    def test_cli_defaults_to_simulation(self):
        with patch("sys.argv", ["drill", "freeze"]), patch("subprocess.run") as run, \
                patch("builtins.print") as output:
            runpy.run_path(recovery_drill.__file__, run_name="__main__")
            run.assert_not_called()
            self.assertIn("simulated", output.call_args.args[0])
