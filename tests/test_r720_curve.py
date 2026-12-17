from dataclasses import replace
from io import StringIO
import unittest
from unittest.mock import patch

import r720_host as host

from r720_curve import Channels, QuietChannels, Replica, Reference, StockCurve, Target, ThermalTrim
from test_r720_boost import BOOSTED, COLD, HOT, STOCK


class ReplicaTests(unittest.TestCase):
    def setUp(self):
        self.cool = Reference(22, 31, (44, 42), STOCK)
        self.warm = Reference(23, 33, (49, 48), (4680, 4680, 4560, 5400, 6240, 6240))
        self.curve = StockCurve([self.cool, self.warm])

    def test_quiet_mode_tracks_temperature_and_returns_to_real_auto(self):
        ctrl = QuietChannels(self.curve)
        cold = replace(COLD, memory_event="clear")
        self.assertIsNone(ctrl.next(cold, 0))
        hot = replace(HOT, memory_event="clear", rpm=(7680,) * 6)
        for t in range(10, 111, 10):
            target = ctrl.next(hot if t > 10 else replace(hot, rpm=STOCK), t)
        self.assertEqual(target, (41, 41, 41, 43, 43, 43))
        self.assertEqual(ctrl.next(replace(hot, core=83), 120), (44,) * 6)
        cool = replace(cold, rpm=hot.rpm)
        for t in (130, 140, 150, 160, 170):
            self.assertIsNotNone(ctrl.next(cool, t))
        self.assertEqual(ctrl.next(replace(cool, memory_event="peak"), 180), (44,) * 6)
        for t in range(190, 250, 10):
            self.assertIsNotNone(ctrl.next(cool, t))
        self.assertIsNone(ctrl.next(cool, 250))
        self.assertIsNone(ctrl.planner.entry)
        self.assertIsNotNone(ctrl.next(replace(cold, memory=80), 260))

    def test_hot_start_skips_low_steps_but_an_ordinary_start_is_gradual(self):
        for core, memory in ((81, 80), (78, 83)):
            ctrl = QuietChannels(self.curve)
            packet = replace(COLD, core=core, memory=memory, memory_event="clear")
            self.assertEqual(ctrl.next(packet, 0), (41, 41, 41, 43, 43, 43))
            cooler = replace(packet, core=79, memory=80, rpm=BOOSTED)
            self.assertEqual(ctrl.next(cooler, 10), (40, 40, 40, 42, 42, 42))
        ordinary = replace(COLD, core=78, memory_event="clear")
        self.assertEqual(QuietChannels(self.curve).next(ordinary, 0), (28, 28, 28, 36, 40, 39))

    def test_idle_controller_still_honors_critical_events_and_fails_closed(self):
        ctrl = QuietChannels(self.curve)
        with self.assertRaisesRegex(ValueError, "history"):
            ctrl.next(COLD, 0)
        cold = replace(COLD, memory_event="clear")
        self.assertEqual(ctrl.next(replace(cold, peak_alarm=True), 1), 100)
        self.assertIsNone(ctrl.next(cold, 10))
        self.assertEqual(ctrl.next(replace(cold, memory=84), 20), (44,) * 6)
        self.assertEqual(ctrl.next(replace(cold, core=84), 30), 100)

    def test_quiet_cli_only_accepts_supervised_six_channel_settings(self):
        args = ["app", "--vm", "789", "--stock-table", "a", "--thermal-trim", "--quiet-on-demand"]
        for flags in ([], ["--thermal-window", "--hot-pwm", "55"], ["--thermal-window", "--trim-fans", "1"]):
            with patch("sys.argv", args + flags), patch("sys.stderr"), self.assertRaises(SystemExit):
                host.main()
        with patch("sys.argv", args + ["--thermal-window"]), patch.object(host.Path, "open", return_value=StringIO()), \
                patch.object(StockCurve, "from_csv", return_value=self.curve), patch.object(host, "run") as call:
            host.main()
        self.assertIsInstance(call.call_args.args[2](), QuietChannels)
        self.assertEqual(call.call_args.kwargs, {"window": True, "extended": False})

    def test_short_memory_peaks_accelerate_only_selected_channels(self):
        ctrl = Channels(self.curve, True, [4, 5, 6])
        first = replace(COLD, core=78, memory_event="clear")
        self.assertEqual(ctrl.next(first, 0), (26, 26, 26, 36, 40, 39))
        live = replace(first, rpm=BOOSTED, memory=85)
        self.assertEqual(ctrl.next(live, 7), (26, 26, 26, 37, 41, 40))
        history = replace(first, rpm=BOOSTED, memory_event="peak", thermal=False)
        self.assertEqual(ctrl.next(history, 14), (26, 26, 26, 38, 42, 41))
        self.assertEqual(ctrl.next(replace(first, rpm=BOOSTED), 21), (26, 26, 26, 38, 42, 41))

    def test_sustained_event_holds_all_channels_then_returns_to_selection(self):
        ctrl = Channels(self.curve, True, [4, 5, 6])
        group = (40, 40, 40, 45, 49, 48)
        self.assertEqual(ctrl.next(replace(HOT, memory_event="sustained"), 0), group)
        recovered = replace(COLD, memory_event="clear", rpm=(7440,)*6)
        for t in (10, 20, 29):
            self.assertEqual(ctrl.next(recovered, t), group)
        self.assertEqual(ctrl.next(replace(recovered, memory=85), 36), group)
        previous = group
        for t in range(43, 275, 7):
            now = ctrl.next(recovered, t)
            self.assertTrue(all(0 <= old - new <= 1 for old, new in zip(previous, now)))
            previous = now
        self.assertIsNone(ctrl.wide_until)
        self.assertEqual(previous, (26, 26, 26, 35, 39, 38))

    def test_frequent_increases_do_not_hide_a_stuck_fan(self):
        ctrl = Channels(self.curve, True, [4, 5, 6])
        hot = replace(HOT, memory_event="peak")
        ctrl.next(hot, 0)
        stuck = replace(hot, rpm=(4800, 4800, 4680, 6000, 6600, 6480))
        for t in (7, 14, 21, 28):
            ctrl.next(stuck, t)
        with self.assertRaisesRegex(ValueError, "below stock"):
            ctrl.next(stuck, 35)

    def test_escalation_has_priority_and_monitoring_is_required(self):
        for packet in (replace(HOT, core=84), replace(HOT, memory=86),
                       replace(HOT, peak_alarm=True, memory_event="sustained")):
            ctrl = Channels(self.curve, True, [4, 5, 6])
            self.assertEqual(ctrl.next(packet, 0), 100)
            self.assertEqual(ctrl.next(replace(HOT, memory=85, memory_event="clear"), 7), 100)
            self.assertIsNone(ctrl.next(HOT, 14))
        with self.assertRaises(ValueError):
            ctrl.next(replace(HOT, memory_event="unknown"), 21)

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
                self.assertEqual(ctl.next(COLD, 14), Target(STOCK, STOCK, 0))

    def test_temperature_sets_target_even_if_slowdown_flag_disagrees(self):
        for delta, points in enumerate((0, 1, 3, 5, 7, 10), start=-1):
            for field, start in (("core", 78), ("memory", 80)):
                with self.subTest(field=field, delta=delta):
                    packet = replace(COLD, **{field: start + delta})
                    normal, flagged = ThermalTrim(10), ThermalTrim(10)
                    for t in range(0, 221, 10):
                        actual = normal.next(packet, t)
                        self.assertEqual(actual, flagged.next(replace(packet, thermal=True), t))
                    self.assertEqual(actual, points)

    def test_pacing_deadband_and_uninterrupted_cooling(self):
        trim = ThermalTrim(3)
        mild = replace(COLD, core=79)
        for t, sample, step in [(0, mild, 1), (10, mild, 1), (20, mild, 2),
                                (29, HOT, 2), (30, HOT, 3), (40, COLD, 3)]:
            self.assertEqual(trim.next(sample, t), step)
        # 78 C is only one degree below the three-point band. Start over.
        self.assertEqual(trim.next(replace(mild, core=78), 50), 3)
        for t in range(60, 331, 10):
            self.assertEqual(trim.next(COLD, t), 3 - (t - 60) // 90)

    def test_hold_one_point_until_both_sensors_are_cool(self):
        trim = ThermalTrim(10)
        self.assertEqual(trim.next(replace(COLD, memory=80), 0), 1)
        for t in range(10, 111, 10):
            self.assertEqual(trim.next(replace(COLD, core=77, memory=79), t), 1)
        for t in range(120, 211, 10):
            self.assertEqual(trim.next(replace(COLD, core=76, memory=78), t), int(t < 210))

    def test_invalid_source_stops_the_plan(self):
        for bad in (dict(rpm=STOCK[:5]), dict(cpu=()), dict(inlet=True), dict(rpm=(3999,) * 6)):
            with self.assertRaises(ValueError):
                replace(self.cool, **bad)
        with self.assertRaises(ValueError):
            StockCurve([])
        for limit in (-1, 101, False):
            with self.assertRaises(ValueError):
                ThermalTrim(limit)
        for t in (float("nan"), 20, 0):
            tr = ThermalTrim(2)
            tr.next(COLD, 0)
            with self.assertRaises(ValueError):
                tr.next(COLD, t)

    def test_baseline_and_optional_trim_on_all_six_channels(self):
        cold = Channels(self.curve)
        limited = replace(HOT, thermal=True)
        self.assertEqual(cold.next(limited, 0), (26, 26, 26, 35, 39, 38))
        corrected = Channels(self.curve, thermal_trim=True)
        for i in range(20):
            step = min(10, i + 1)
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
        up = replace(COLD, core=79, inlet=23, rpm=BOOSTED)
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

    def test_hot_cap_maps_temperature_to_selected_fans_and_releases_gradually(self):
        ctrl = Channels(self.curve, True, [4, 5, 6], hot_pwm=65)
        for t in range(0, 100, 10):
            packet = replace(HOT, rpm=(10080,) * 6 if t else STOCK, memory_event="clear")
            target = ctrl.next(packet, t)
            self.assertEqual(target[:3], (26, 26, 26))
            self.assertEqual(target[3], 35 + (t // 10 + 1) * 3)
        self.assertEqual(target[3:], (65,) * 3)
        wide = replace(packet, memory_event="sustained")
        self.assertEqual(ctrl.next(wide, 100), (65,) * 6)
        for t in range(110, 231, 10):
            req = ctrl.next(replace(packet, core=75, memory=78), t)
            self.assertEqual(req[3], 65 if t < 200 else {200: 64, 210: 63, 220: 62, 230: 62}[t])
        self.assertEqual(ctrl.next(replace(packet, core=84), 240), 100)

    def test_hot_cap_checks_high_tachometer_band(self):
        ctrl = Channels(self.curve, True, [4, 5, 6], hot_pwm=66)
        for t in range(0, 111, 10):
            ctrl.next(replace(HOT, rpm=(10080,) * 6 if t else STOCK, memory_event="clear"), t)
        with self.assertRaisesRegex(ValueError, "below stock"):
            ctrl.next(replace(HOT, rpm=(10080,) * 5 + (9000,), memory_event="clear"), 120)

    def test_quiet_ceiling_never_weakens_memory_or_emergency_cooling(self):
        for limit in (44, 47, 49):
            with self.subTest(limit=limit):
                ctrl = Channels(self.curve, True, hot_pwm=limit)
                cold = replace(COLD, memory_event="clear")
                self.assertEqual(ctrl.next(cold, 0), (26, 26, 26, 35, 39, 38))
                hot = replace(HOT, rpm=(7920,) * 6, memory_event="clear")
                for t in range(10, 101, 10):
                    target = ctrl.next(hot, t)
                self.assertEqual(target, (limit,) * 6)
                wide = ctrl.next(replace(hot, memory_event="sustained"), 110)
                self.assertEqual(wide, (limit, limit, limit, max(limit, 45), 49, max(limit, 48)))
                self.assertEqual(ctrl.next(replace(hot, core=84), 120), 100)

    def test_high_flow_requires_temperature_history_and_explicit_limit(self):
        for limit in (43, 67, 55.0, False):
            with self.assertRaises(ValueError):
                Channels(self.curve, True, hot_pwm=limit)
        with self.assertRaises(ValueError):
            Channels(self.curve, hot_pwm=66)
        args = ["app", "--vm", "789", "--stock-table", "a", "--thermal-trim", "--hot-pwm", "65"]
        with patch("sys.argv", args), patch("sys.stderr"), self.assertRaises(SystemExit):
            host.main()
        with patch("sys.argv", [*args, "--thermal-window"]), patch.object(host.Path, "open", return_value=StringIO()), \
                patch.object(StockCurve, "from_csv", return_value=self.curve), patch.object(host, "run") as call:
            host.main()
        self.assertEqual(call.call_args.kwargs, {"window": True, "extended": True})
        self.assertEqual(call.call_args.args[2]().hot_pwm, 65)

    def test_higher_calibration_band_requires_explicit_opt_in(self):
        target = (26, 26, 26, 66, 66, 66)
        with patch.object(host, "read") as read:
            with self.assertRaises(ValueError):
                host.transition(None, target)
            with self.assertRaises(ValueError):
                host.transition(None, (*target[:-1], 67), extended=True)
            read.assert_not_called()
            host.transition(None, target, extended=True)
            self.assertEqual(read.call_count, 7)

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
