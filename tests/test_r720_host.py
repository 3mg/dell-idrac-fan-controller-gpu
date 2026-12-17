import json
import os
import runpy
import subprocess
import time
import unittest
from unittest.mock import patch

import r720_host as host
from r720_curve import Channels, Reference, StockCurve


def rows(names, readings):
    return "\n".join(f"{n} | 00h | ok | 0 | {r}" for n, r in zip(names, readings, strict=True))


FANS = rows([f"Fan{i}" for i in range(1, 7)] + ["Fan Redundancy"],
            ["4440 RPM"] * 4 + ["6120 RPM"] * 2 + ["Fully Redundant"])
TEMPS = rows(["Inlet Temp", "Exhaust Temp", "Temp", "Temp"], [f"{n} degrees C" for n in (22, 31, 40, 42)])
FLAGS = "".join(f"<clocks_event_reason_{n}>Not Active</clocks_event_reason_{n}>" for n in
                ("sw_thermal_slowdown", "hw_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown"))
GPU = f"""<gpu><product_name>Tesla V100-PCIE-32GB</product_name>
<temperature><gpu_temp>82 C</gpu_temp><memory_temp>83 C</memory_temp></temperature>
<utilization><gpu_util>97 %</gpu_util></utilization><clocks><sm_clock>967 MHz</sm_clock></clocks>
<clocks_event_reasons>{FLAGS}</clocks_event_reasons></gpu>"""


BOOT = "e9c2a503-fb6d-44fa-9d40-13b06c836fca"
NEW_BOOT = "30cd2d06-2018-4a56-847a-c045651684ea"


def guest(xml=GPU, *, boot=BOOT, seq=0, uptime=None, **kwargs):
    stamp = time.strftime("%a %b %d %H:%M:%S %Y", time.gmtime(time.time() + seq))
    uptime = 100 + seq if uptime is None else uptime
    data = f"{boot}\n{uptime} 150\n<root><timestamp>{stamp}</timestamp>{xml}</root>"
    return json.dumps({"exited": 1, "exitcode": 0, "out-data": data, **kwargs})


class Bench:
    """Only model device inputs and externally observable cooling commands."""

    def __init__(self, packets, fail=None):
        self.packets = iter(packets)
        self.fail = fail
        self.actions = []
        self.round = 0

    def read(self, *cmd):
        if cmd[0] == "/usr/sbin/qm":
            self.round += 1
            reply = next(self.packets)
            if isinstance(reply, Exception):
                raise reply
            return reply
        if "sdr" in cmd:
            return {"Fan": FANS, "Temperature": TEMPS}[cmd[-1]]
        action = "manual" if cmd[-2:] == ("0x01", "0x00") else int(cmd[-1], 16)
        self.actions.append((self.round, action))
        if action == self.fail:
            raise TimeoutError

    def auto(self):
        self.actions.append((self.round, "auto"))


class HostTests(unittest.TestCase):
    def setUp(self):
        def replace(name, **options):
            mock = patch(name, **options)
            self.addCleanup(mock.stop)
            return mock.start()

        replace("time.time", return_value=1750000000)
        self.read = replace("r720_host.read")
        self.auto = replace("r720_host.request_local_auto")
        self.notify = replace("r720_host.notify")
        replace("r720_host.Path.read_text", return_value="PowerEdge R720")
        replace("builtins.print")
        self.start = patch.dict(os.environ, WATCHDOG_PID=str(os.getpid()), WATCHDOG_USEC="20000000")
        self.start.start()
        self.addCleanup(self.start.stop)

    def test_no_default_vm(self):
        with patch("sys.argv", ["boost"]), patch("sys.stderr"), self.assertRaises(SystemExit) as exc:
            runpy.run_path(host.__file__, run_name="__main__")
        self.assertEqual(exc.exception.code, 2)
        self.read.assert_not_called()

    def test_preview_reads_only(self):
        self.read.side_effect = [FANS, TEMPS, guest()]
        with patch("sys.argv", ["boost", "--vm", "789"]):
            host.main()
        self.assertEqual(self.read.call_count, 3)
        self.assertIn("789", self.read.call_args.args)
        self.auto.assert_not_called()
        self.notify.assert_not_called()

    def test_incomplete_or_ambiguous_source(self):
        for fans, gpu in [(FANS.replace("ok", "ns"), guest()), (FANS.replace("Fan1", "Fan2"), guest()),
                          (FANS.replace("Fully Redundant", "Lost"), guest()),
                          (FANS, guest(exitcode=1)), (FANS, guest(GPU * 2)),
                          (FANS, guest(GPU.replace("V100", "A100"))),
                          (FANS, guest(GPU.replace("82 C", "N/A")))]:
            with self.subTest(data=(fans, gpu)), self.assertRaises((ValueError, host.GuestUnavailable)):
                self.read.side_effect = [fans, TEMPS, gpu]
                host.sample(789, host.GuestSequence())

    def test_live_requires_valid_host_and_watchdog(self):
        with self.assertRaises(ValueError):
            host.run(0, True)
        os.environ["WATCHDOG_PID"] = "0"
        with self.assertRaises(RuntimeError):
            host.run(789, True)
        self.read.assert_not_called()

    def play(self, packets, fail=None):
        rig = Bench(packets, fail)
        self.read.side_effect = rig.read
        self.auto.side_effect = rig.auto
        with patch("time.sleep"), self.assertRaises(TimeoutError if fail else StopIteration):
            host.run(789, True)
        return rig.actions

    def test_guest_disappears_or_reboots_while_boosted(self):
        warmup = [guest(seq=i) for i in range(3)]
        failures = [subprocess.TimeoutExpired("qm", 6), guest(exitcode=1), guest(seq=2), guest(seq=-20)]
        for fault, resumed in [*((x, 7) for x in failures), (guest(boot=NEW_BOOT, seq=3), 6)]:
            with self.subTest(fault=str(fault)[:45]):
                reboot = [guest(boot=NEW_BOOT, seq=i) for i in (4, 5, 6)]
                self.assertEqual(self.play([*warmup, fault, *reboot]),
                                 [(0, "auto"), (3, "manual"), (3, 44), (4, "auto"),
                                  (resumed, "manual"), (resumed, 44), (8, "auto")])

    def test_partial_channel_write_returns_to_auto_without_writing_the_rest(self):
        stock = StockCurve([Reference(22, 31, (40, 42), (4440, 4440, 4320, 5280, 6120, 6120))])
        rig = Bench([guest(seq=i) for i in range(3)], fail=35)
        self.read.side_effect = rig.read
        self.auto.side_effect = rig.auto
        with patch("time.sleep"), self.assertRaises(TimeoutError):
            host.run(789, True, lambda: Channels(stock))
        self.assertEqual([action for _, action in rig.actions],
                         ["auto", "manual", 26, 26, 26, 35, "auto"])

    def test_failed_ipmi_releases_without_retrying_manual(self):
        for action in ("manual", 44):
            with self.subTest(action=action):
                actions = self.play([guest(seq=i) for i in range(3)], fail=action)
                self.assertEqual(actions[-2:], [(3, action), (3, "auto")])
                self.assertEqual(actions.count((3, "manual")), 1)

    def test_unavailable_preview_propagates_error(self):
        self.read.side_effect = [FANS, TEMPS, TimeoutError()]
        with self.assertRaises(host.GuestUnavailable):
            host.run(789, False)
        self.auto.assert_not_called()

    def test_advancing_uptime_cannot_disguise_a_frozen_sensor(self):
        gate = host.GuestSequence()
        stamp = time.time()
        gate.observe(BOOT, 1, stamp)
        for uptime, reading in [(2, stamp), (1, stamp+1), (float("nan"), stamp+1)]:
            with self.assertRaises(host.GuestUnavailable):
                gate.observe(BOOT, uptime, reading)

    def test_slow_scan_releases_and_requires_three_new_samples(self):
        def packets():
            for i in range(7):
                clock.return_value += 11 if i == 3 else 1
                yield guest(seq=i)

        with patch("time.monotonic", return_value=0) as clock:
            self.assertEqual(self.play(packets()),
                             [(0, "auto"), (3, "manual"), (3, 44), (4, "auto"),
                              (7, "manual"), (7, 44), (8, "auto")])

    def test_only_approved_steps_are_written(self):
        host.transition(44, 44)
        with self.assertRaises(ValueError):
            host.transition(None, 1)
        self.read.assert_not_called()
        host.transition(44, 50)
        self.assertEqual(self.read.call_args.args[-1], "0x32")
        host.transition(50, None)
        self.auto.assert_called_once_with()
        self.assertEqual(self.read.call_count, 1)


class HostIOTests(unittest.TestCase):
    def test_bounded_command(self):
        with patch("subprocess.check_output") as call:
            host.read("ipmitool", "sdr")
            self.assertLessEqual(call.call_args.kwargs["timeout"], 6)

    def test_notify_addresses(self):
        for address, target in [("@manager", "\0manager"), ("/run/manager", "/run/manager")]:
            with patch.dict(os.environ, NOTIFY_SOCKET=address), patch("socket.socket") as sock:
                host.notify(b"READY=1")
                sock.return_value.__enter__.return_value.sendto.assert_called_once_with(b"READY=1", target)
