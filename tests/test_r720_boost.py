import math
import unittest
from dataclasses import replace

from r720_boost import Boost, Sample


STOCK = (4440, 4440, 4320, 5280, 6120, 6120)
BOOSTED = (7200, 7320, 7200, 7200, 7320, 7320)
COLD = Sample(STOCK, 22, 31, (44, 42), 55, 58, 0, 1230, False, False)
HOT = replace(COLD, core=82, memory=82, busy=98, mhz=967)


class BoostTests(unittest.TestCase):
    def setUp(self):
        self.control = Boost()

    def test_idle_hot_brief_dip_hot_then_cool(self):
        # The first tachometer sample after a write can still show AUTO.
        sequence = [(0, COLD, None), (7, HOT, 44), (14, HOT, 44),
                    (21, replace(HOT, busy=0), 44), (28, COLD, 44),
                    (42, HOT, 44), (55, replace(COLD, memory=68), 44),
                    (60, COLD, 44), (78, COLD, 44), (89, COLD, 44), (90, COLD, None)]
        for t, sample, expected in sequence:
            if t >= 21:
                sample = replace(sample, rpm=BOOSTED)
            self.assertEqual(self.control.next(sample, t), expected, t)
        self.assertEqual(self.control.next(HOT, 100), 44)

    def test_temperature_and_factory_limits(self):
        for core, mem, expected in [(71, 71, None), (72, 71, 44), (55, 72, 44),
                                    (83, 82, 55), (82, 84, 55), (84, 82, 100), (75, 85, 100)]:
            with self.subTest(core=core, memory=mem):
                self.assertEqual(Boost().next(replace(COLD, core=core, memory=mem), 0), expected)
        for rpm, duty in [(6240, 50), (6360, None), (9000, None)]:
            self.assertEqual(Boost().next(replace(HOT, rpm=(rpm,) * 6), 0), duty)

    def test_persistent_limiting_and_recovery(self):
        for sec, expected in [(0, 44), (10, 44), (20, 50), (30, 50), (40, 55),
                              (50, 55), (60, 65), (70, 65), (80, 65), (90, 65),
                              (105, 65), (120, 55)]:
            duty = self.control.duty
            rpm = STOCK if duty is None else (Boost.minimum[duty] + 360,) * 6
            s = replace(HOT, thermal=sec < 90, rpm=rpm)
            self.assertEqual(self.control.next(s, sec), expected, sec)

    def test_single_hot_flag_cannot_accumulate_across_clear_scans(self):
        for sec in range(0, 100, 7):
            s = replace(HOT, thermal=sec % 2 == 0, rpm=BOOSTED if sec else STOCK)
            self.assertEqual(self.control.next(s, sec), 44)

    def test_lost_flow_on_any_channel_or_failed_speed_change(self):
        self.control.next(HOT, 0)
        for i in range(6):
            with self.subTest(channel=i), self.assertRaises(ValueError):
                rpm = list(BOOSTED)
                rpm[i] = STOCK[i] - 120
                self.control.next(replace(HOT, rpm=tuple(rpm)), i + 1)
        with self.assertRaisesRegex(ValueError, "band"):
            self.control.next(HOT, 15)
        guard = Boost()
        guard.next(HOT, 0)
        self.assertEqual(guard.next(replace(HOT, rpm=(6960,) * 6), 15), 50)

    def test_unsafe_input(self):
        for key, bad in dict(rpm=STOCK[:-1], inlet=27, exhaust=39, cpu=(62, 42),
                             core=math.nan, memory=-1, busy=101, mhz=0,
                             thermal=1, hardware_alarm=True).items():
            with self.subTest(field=key), self.assertRaises(ValueError):
                Boost().next(replace(HOT, **{key: bad}), 0)
        self.control.next(HOT, 10)
        for stamp in (math.inf, 9, 10, 30):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                self.control.next(HOT, stamp)
