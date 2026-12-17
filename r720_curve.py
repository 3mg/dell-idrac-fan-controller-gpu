"""Estimate six AUTO fan targets from known stock observations. No hardware I/O."""

import csv
from dataclasses import dataclass
import math
from statistics import median_low

from r720_boost import Sample


@dataclass(frozen=True)
class Reference:
    inlet: int
    exhaust: int
    cpu: tuple[int, int]
    rpm: tuple[int, ...]

    def __post_init__(self):
        if len(self.cpu) != 2 or len(self.rpm) != 6:
            raise ValueError("incomplete stock reference")
        fields = (self.inlet, self.exhaust, *self.cpu, *self.rpm)
        if any(type(x) is not int or x <= 0 for x in fields) or min(self.rpm) < 4000 or max(self.rpm) > 18000:
            raise ValueError("invalid stock reference")


@dataclass(frozen=True)
class Target:
    expected: tuple[int, ...]
    floor: tuple[int, ...]
    extra: int


class StockCurve:
    """Separate the typical curve from its conservative upper envelope.

    Train only from known AUTO captures, never feed back manual tachometer data.
    Use the inlet band only where a stock capture covers the host heat load.
    """

    def __init__(self, references):
        self.points = tuple(references)
        if not self.points:
            raise ValueError("no AUTO observations")

    @classmethod
    def from_csv(cls, stream):
        def read(row):
            return Reference(int(row["inlet"]), int(row["exhaust"]),
                             (int(row["cpu1"]), int(row["cpu2"])),
                             tuple(int(row[f"fan{i}"]) for i in range(1, 7)))
        return cls(read(r) for r in csv.DictReader(stream))

    def estimate(self, s):
        same_air = [p for p in self.points if p.inlet == s.inlet]
        higher = [p for p in same_air if p.exhaust >= s.exhaust
                  and p.cpu[0] >= s.cpu[0] and p.cpu[1] >= s.cpu[1]]
        if not higher:
            return None

        # A few CPU-matched observations overfit single tachometer ticks.
        expected = tuple(map(median_low, zip(*(p.rpm for p in same_air))))
        floor = tuple(map(max, zip(*(p.rpm for p in self.points if p.inlet <= s.inlet))))
        return expected, floor


class ThermalTrim:
    """Add one PWM point on thermal limiting. Keep the gain across brief pauses."""

    def __init__(self, max_extra: int):
        if type(max_extra) is not int or not 0 <= max_extra <= 100:
            raise ValueError("invalid thermal trim limit")
        self.limit = max_extra
        self.extra = 0
        self.last = self.changed = self.limited = None

    def next(self, thermal, now):
        if type(thermal) is not bool or not math.isfinite(now) or (
                self.last is not None and not 0 < now - self.last < 20):
            raise ValueError("invalid thermal observation")
        self.last = now
        if thermal:
            self.limited = now
            if self.changed is None or now - self.changed >= 20:
                self.extra = min(self.limit, self.extra + 1)
                self.changed = now
        elif self.extra and now - max(self.changed, self.limited) >= 90:
            self.extra -= 1
            self.changed = now
        return self.extra


class Replica:
    """Return a per-channel plan or None to hand back to the BMC."""

    def __init__(self, curve, max_extra=0):
        self.curve = curve
        self.trim = ThermalTrim(max_extra)
        self.entry = None

    def next(self, s: Sample, now):
        s.validate()
        baseline = self.curve.estimate(s)
        if baseline is None:
            self.entry = None
            self.trim = ThermalTrim(self.trim.limit)
            return None
        if self.entry is None:
            self.entry = s.rpm
        expected, upper = baseline
        floor = tuple(max(a, b) for a, b in zip(self.entry, upper, strict=True))
        return Target(expected, floor, self.trim.next(s.thermal, now))

# Lowest measured RPM at each PWM setting. Use the same physical layout only.
BANDS = (
    ((26, 4800), (27, 4920), (28, 5040), (30, 5280), (34, 5880), (38, 6360), (42, 6840), (45, 7320)),
    ((26, 4800), (27, 4800), (28, 5040), (30, 5280), (34, 5760), (38, 6360), (42, 6840), (45, 7440)),
    ((26, 4680), (27, 4800), (28, 4920), (30, 5160), (34, 5760), (38, 6240), (42, 6720), (45, 7320)),
    ((35, 5880), (36, 6000), (37, 6240), (38, 6240), (42, 6840), (45, 7320)),
    ((39, 6480), (40, 6600), (42, 6960), (45, 7440)),
    ((38, 6240), (39, 6480), (40, 6600), (42, 6960), (45, 7440)),
)

def validate_channels(duties):
    if len(duties) != 6 or any(type(d) is not int or not bands[0][0] <= d <= 49
                                for bands, d in zip(BANDS, duties, strict=True)):
        raise ValueError("outside permitted channel range")


class Channels:
    """Track a stock reference at calibrated PWM points with a one-tick reserve."""

    def __init__(self, curve, thermal_trim=False, trim_fans=None):
        if trim_fans is not None and (not thermal_trim or not trim_fans
                or any(type(i) is not int or not 1 <= i <= 6 for i in trim_fans)
                or len(set(trim_fans)) != len(trim_fans)):
            raise ValueError("trim requires unique fan numbers from 1 to 6")
        self.trim_fans = frozenset(range(1, 7) if trim_fans is None else trim_fans)
        self.planner = Replica(curve, 10 if thermal_trim else 0)
        self.duty = None
        self.changed = 0

    def release(self):
        self.duty = None
        self.planner = Replica(self.planner.curve, self.planner.trim.limit)

    def next(self, s, now):
        s.validate()
        if s.core >= 84 or s.memory >= 85 or s.peak_alarm:
            self.duty = 100
            return 100
        if self.duty == 100:
            # Release on recovery and measure a fresh AUTO baseline.
            return self.release()
        plan = self.planner.next(s, now)
        if plan is None or max(plan.floor) > 6240:
            return self.release()
        if self.duty is not None:
            for rpm, start, required, bands, pwm in zip(
                    s.rpm, self.planner.entry, plan.floor, BANDS, self.duty, strict=True):
                expected = max(speed for setting, speed in bands if setting <= pwm)
                if rpm < start or (now - self.changed >= 15 and rpm < max(required, expected - 240)):
                    raise ValueError("fan below stock floor")
        base = tuple(next(pwm for pwm, rpm in bands if rpm >= required + 120)
                     for bands, required in zip(BANDS, plan.floor, strict=True))
        target = tuple(min(49, b + plan.extra) if i in self.trim_fans else b
                       for i, b in enumerate(base, 1))
        if target != self.duty:
            self.changed = now
            self.duty = target
        return target
