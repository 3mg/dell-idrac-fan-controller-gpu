from dataclasses import replace
from io import StringIO
import unittest
from unittest.mock import patch

import r720_host as host

from r720_curve import Channels, Replica, Reference, StockCurve, Target, ThermalTrim
from test_r720_boost import BOOSTED, COLD, HOT, STOCK


class ReplicaTests(unittest.TestCase):
    def setUp(self):
        self.cool = Reference(22, 31, (44, 42), STOCK)
        self.warm = Reference(23, 33, (49, 48), (4680, 4680, 4560, 5400, 6240, 6240))
        self.curve = StockCurve([self.cool, self.warm])

    def test_stock_table_uses_named_channels_and_ignores_extra_columns(self):
        csv = StringIO("inlet,exhaust,cpu1,cpu2,fan1,fan2,fan3,fan4,fan5,fan6,other\n"
                       "22,31,44,42,4440,4440,4320,5280,6120,6120,25\n")
        self.assertEqual(StockCurve.from_csv(csv).estimate(COLD), (STOCK, STOCK))

    def test_baseline_changes_with_host_not_gpu_or_manual_rpm(self):
        base = Replica(self.curve)
        for t, packet in enumerate([COLD, replace(HOT, thermal=True, rpm=BOOSTED)]):
            self.assertEqual(base.next(packet, t), Target(STOCK, STOCK, 0))
        self.assertEqual(base.next(replace(COLD, inlet=23), 2),
                         Target(self.warm.rpm, self.warm.rpm, 0))

    def test_typical_rpm_and_safety_margin_are_independent_of_capture_order(self):
        high = replace(self.cool, rpm=self.warm.rpm)
        distant = replace(self.cool, cpu=(59, 59), rpm=BOOSTED)
        rows = [self.cool] * 6 + [high] * 2 + [distant]
        for items in (rows, reversed(rows)):
            self.assertEqual(StockCurve(items).estimate(COLD), (STOCK, BOOSTED))

    def test_no_extrapolation_or_reuse_of_an_old_boost(self):
        for key, value in (("cpu", (45, 40)), ("cpu", (40, 43)), ("inlet", 24), ("exhaust", 32)):
            with self.subTest(key=key):
                ctl = Replica(self.curve, 4)
                self.assertEqual(ctl.next(replace(HOT, thermal=True, rpm=BOOSTED), 0).extra, 1)
                self.assertIsNone(ctl.next(replace(HOT, **{key: value}), 7))
                self.assertEqual(ctl.next(HOT, 14), Target(STOCK, STOCK, 0))

    def test_only_thermal_limiting_increases_trim(self):
        ctl = Replica(self.curve, 2)
        for sec, thermal, expected in [(0, False, 0), (7, True, 1), (20, True, 1),
                                       (26, False, 1), (27, True, 2), (38, True, 2), (50, True, 2)]:
            plan = ctl.next(replace(HOT, thermal=thermal), sec)
            self.assertEqual(plan.extra, expected)
        for sec in range(60, 241, 10):
            self.assertEqual(ctl.next(HOT, sec).extra, 2 if sec < 140 else int(sec < 230))

    def test_invalid_source_stops_the_plan(self):
        for bad in (dict(rpm=STOCK[:5]), dict(cpu=()), dict(inlet=True), dict(rpm=(3999,) * 6)):
            with self.assertRaises(ValueError):
                replace(self.cool, **bad)
        with self.assertRaises(ValueError):
            StockCurve([])
        for limit in (-1, 101, False):
            with self.assertRaises(ValueError):
                ThermalTrim(limit)
        for flag, t in [(None, 1), (True, float("nan")), (True, 20), (True, 0)]:
            tr = ThermalTrim(2)
            tr.next(False, 0)
            with self.assertRaises(ValueError):
                tr.next(flag, t)

    def test_baseline_and_optional_trim_on_all_six_channels(self):
        cold = Channels(self.curve)
        limited = replace(HOT, thermal=True)
        self.assertEqual(cold.next(limited, 0), (26, 26, 26, 35, 39, 38))
        corrected = Channels(self.curve, thermal_trim=True)
        for i in range(20):
            step = min(10, i // 2 + 1)
            packet = replace(limited, rpm=BOOSTED) if i else limited
            self.assertEqual(corrected.next(packet, i * 10),
                             tuple(d + step for d in cold.duty))
        self.assertIsNone(corrected.next(replace(HOT, inlet=25), 200))
        self.assertIsNone(corrected.next(replace(HOT, rpm=BOOSTED), 210))
        self.assertEqual(corrected.next(COLD, 220), cold.duty)

    def test_only_selected_fans_receive_the_delta_others_follow_the_host(self):
        # Raise fan 3 by a tachometer tick to cross its next calibrated step.
        warm = replace(self.warm, rpm=(4680, 4680, 4680, 5400, 6240, 6240))
        ctrl = Channels(StockCurve([self.cool, warm]), True, [4, 5, 6])
        self.assertEqual(ctrl.next(replace(HOT, thermal=True), 0), (26, 26, 26, 36, 40, 39))
        up = replace(HOT, inlet=23, rpm=BOOSTED, thermal=True)
        self.assertEqual(ctrl.next(up, 10), (26, 26, 27, 36, 40, 40))
        before = ctrl.duty
        self.assertEqual(ctrl.next(up, 20), (26, 26, 27, 37, 41, 41))
        with patch.object(host, "read") as read:
            host.transition(before, ctrl.duty)
        self.assertEqual([int(x.args[-2], 16) for x in read.call_args_list], [3, 4, 5])
        self.assertIsNone(ctrl.next(replace(up, inlet=24), 30))
        self.assertEqual(ctrl.next(replace(HOT, thermal=True), 40), (26, 26, 26, 36, 40, 39))
        with self.assertRaises(ValueError):
            ctrl.next(replace(HOT, rpm=(4000, *STOCK[1:])), 50)

    def test_selector_bounds_and_cli(self):
        for ids in ([], [0], [1, 1], [True], [7]):
            with self.assertRaises(ValueError):
                Channels(self.curve, True, ids)
        args = ["app", "--vm", "789", "--stock-table", "sample.csv", "--trim-fans", "4", "5", "6"]
        with patch("sys.argv", args), patch("sys.stderr"), self.assertRaises(SystemExit):
            host.main()
        with patch("sys.argv", [*args, "--thermal-trim"]), \
                patch.object(host.Path, "open", return_value=StringIO()), \
                patch.object(StockCurve, "from_csv", return_value=self.curve), patch.object(host, "run") as call:
            host.main()
            self.assertEqual(call.call_args.args[2]().trim_fans, {4, 5, 6})

    def test_adjust_independently_for_a_higher_entry_speed(self):
        packet = replace(COLD, rpm=(4920, *STOCK[1:]))
        self.assertEqual(Channels(self.curve).next(packet, 0), (28, 26, 26, 35, 39, 38))

    def test_emergency_and_low_airflow(self):
        ctrl = Channels(self.curve)
        self.assertEqual(ctrl.next(replace(HOT, memory=85), 0), 100)
        self.assertIsNone(ctrl.next(HOT, 7))
        ctrl.next(HOT, 14)
        with self.assertRaises(ValueError):
            ctrl.next(replace(HOT, rpm=(4200, *STOCK[1:])), 15)
        with self.assertRaises(ValueError):
            ctrl.next(HOT, 30)

    def test_validate_entire_batch_before_writing_and_send_only_changes(self):
        base = Channels(self.curve).next(COLD, 0)
        with patch.object(host, "read") as read:
            for invalid in [base[:5], (*base[:5], 50), (*base[:5], True)]:
                with self.assertRaises(ValueError):
                    host.transition(None, invalid)
            read.assert_not_called()
            host.transition(None, base)
            self.assertEqual(len(read.call_args_list), 7)
            commands = read.call_args_list[1:]
            self.assertEqual([(int(c.args[-2], 16), int(c.args[-1], 16)) for c in commands],
                             list(enumerate(base)))
            read.reset_mock()
            host.transition(base, (*base[:5], 40))
            self.assertEqual(read.call_count, 1)
            self.assertEqual(read.call_args.args[-2:], ("0x5", "0x28"))

    def test_only_stock_profile_accepts_thermal_trim_option(self):
        with patch("sys.argv", ["app", "--vm", "789", "--thermal-trim"]), \
                patch("sys.stderr"), self.assertRaises(SystemExit):
            host.main()
        with patch("sys.argv", ["app", "--vm", "789", "--stock-table", "sample.csv"]), \
                patch.object(host.Path, "open", return_value=StringIO()), \
                patch.object(StockCurve, "from_csv", return_value=self.curve), patch.object(host, "run") as call:
            host.main()
            vm, live, factory = call.call_args.args
            self.assertEqual((vm, live), (789, False))
            self.assertIsInstance(factory(), Channels)
