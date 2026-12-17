"""Estimate six AUTO fan targets from known stock observations. No hardware I/O."""

from collections import deque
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
    """Track core and HBM temperatures. Slowdown flags are diagnostic only."""

    # Each point corresponds to one additional degree above either start.
    steps = (1, 3, 5, 7, 10)

    def __init__(self, max_extra: int):
        if type(max_extra) is not int or not 0 <= max_extra <= self.steps[-1]:
            raise ValueError("invalid thermal trim limit")
        self.limit = max_extra
        self.extra = 0
        self.last = self.changed = self.cool_since = None

    def target(self, level):
        return 0 if level < 0 else min(self.limit, self.steps[min(level, len(self.steps) - 1)])

    def next(self, s: Sample, now):
        if not math.isfinite(now) or (self.last is not None and not 0 < now - self.last < 20):
            raise ValueError("invalid thermal observation")
        self.last = now
        level = max(s.core - 78, s.memory - 80)
        if s.memory_hot:
            level = max(level, 5)
        if self.extra > self.target(level + 1):
            # One degree of hysteresis, then 90 continuous seconds per point.
            if self.cool_since is None:
                self.cool_since = now
            elif now - self.cool_since >= 90:
                self.extra -= 1
                self.cool_since = self.changed = now
        else:
            self.cool_since = None
            interval = 10 if level >= 3 else 20
            if self.extra < self.target(level) and (
                    s.memory_hot or self.changed is None or now - self.changed >= interval):
                self.extra += 1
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
        return Target(expected, floor, self.trim.next(s, now))

# Lowest measured RPM at each PWM setting. Use the same physical layout only.
BANDS = (
    ((26, 4800), (27, 4920), (28, 5040), (30, 5280), (34, 5880), (38, 6360), (42, 6840), (45, 7320)),
    ((26, 4800), (27, 4800), (28, 5040), (30, 5280), (34, 5760), (38, 6360), (42, 6840), (45, 7440)),
    ((26, 4680), (27, 4800), (28, 4920), (30, 5160), (34, 5760), (38, 6240), (42, 6720), (45, 7320)),
    ((35, 5880), (36, 6000), (37, 6240), (38, 6240), (42, 6840), (45, 7320)),
    ((39, 6480), (40, 6600), (42, 6960), (45, 7440)),
    ((38, 6240), (39, 6480), (40, 6600), (42, 6960), (45, 7440)),
)

# Conservative lower bounds observed on this chassis for high-airflow trials.
HIGH_BANDS = ((50, 8040), (55, 8520), (60, 9000), (65, 9720), (66, 9840))


# The lowest all-fan trial still exceeds every permitted stock base.
HOT_PWM = range(44, 67)


def validate_channels(duties, *, extended=False):
    # The standard profile retains its original acoustic ceiling.
    maximum = 66 if extended else 49
    if len(duties) != 6 or any(type(d) is not int or not bands[0][0] <= d <= maximum
                                for bands, d in zip(BANDS, duties, strict=True)):
        raise ValueError("outside permitted channel range")


class Channels:
    """Track a stock reference at calibrated PWM points with a one-tick reserve."""

    def __init__(self, curve, thermal_trim=False, trim_fans=None, hot_pwm=None):
        if hot_pwm is not None and (not thermal_trim or type(hot_pwm) is not int or hot_pwm not in HOT_PWM):
            raise ValueError("invalid maximum for supervised calibration")
        self.hot_pwm = hot_pwm
        if trim_fans is not None and (not thermal_trim or not trim_fans
                or any(type(i) is not int or not 1 <= i <= 6 for i in trim_fans)
                or len(set(trim_fans)) != len(trim_fans)):
            raise ValueError("trim requires unique fan numbers from 1 to 6")
        self.trim_fans = frozenset(range(1, 7) if trim_fans is None else trim_fans)
        self.planner = Replica(curve, 10 if thermal_trim else 0)
        self.duty = None
        self.history = deque()
        self.wide_until = None

    def demand(self, sample, extra):
        return extra

    def release(self):
        self.duty = None
        self.history.clear()
        self.wide_until = None
        self.planner = Replica(self.planner.curve, self.planner.trim.limit)

    def next(self, s, now):
        s.validate()
        adaptive = self.planner.trim.limit and s.memory_event != "unmonitored"
        if (s.core >= 84 or s.memory >= 86 or s.peak_alarm
                or (s.memory_hot and (not adaptive or self.duty == 100))):
            self.duty = 100
            return 100
        if self.duty == 100:
            # Release on recovery and measure a fresh AUTO baseline.
            return self.release()
        plan = self.planner.next(s, now)
        if plan is None or max(plan.floor) > 6240:
            return self.release()
        if self.duty is not None:
            # A rapid correction must not restart the tachometer grace period.
            while len(self.history) > 1 and self.history[1][0] <= now - 15:
                self.history.popleft()
            settled = self.history[0][0] <= now - 15
            minimum = map(min, zip(*(duties for _, duties in self.history)))
            for rpm, start, required, bands, pwm in zip(
                    s.rpm, self.planner.entry, plan.floor, BANDS, minimum, strict=True):
                expected = max(speed for setting, speed in bands + HIGH_BANDS if setting <= pwm)
                if rpm < start or (settled and rpm < max(required, expected - 240)):
                    raise ValueError("fan below stock floor")
        base = tuple(next(pwm for pwm, rpm in bands if rpm >= required + 120)
                     for bands, required in zip(BANDS, plan.floor, strict=True))

        extra = self.demand(s, plan.extra)

        def corrected(i, b):
            if i not in self.trim_fans:
                return b
            if self.hot_pwm is None:
                return min(49, b + extra)
            # Map the ten temperature steps to the measured per-fan span.
            want = b + ((self.hot_pwm - b) * extra + 9) // 10
            return max(want, self.duty[i - 1] - 1) if self.duty else want

        target = tuple(corrected(i, b) for i, b in enumerate(base, 1))
        if s.memory_event == "sustained":
            self.wide_until = now + 30
        if self.wide_until is not None:
            if now < self.wide_until or s.memory_hot:
                # A quiet calibration must never reduce the standard HBM response.
                target = tuple(max(self.hot_pwm or 0, min(49, max(40, b + 10))) for b in base)
            else:
                eased = tuple(max(want, current - 1) for want, current in zip(target, self.duty, strict=True))
                if eased == target:
                    self.wide_until = None
                target = eased
        if target != self.duty:
            self.history.append((now, target))
            self.duty = target
        return target


class QuietChannels(Channels):
    """Leave a cool chassis in AUTO and use the measured eight-step band under load."""

    def __init__(self, curve):
        super().__init__(curve, thermal_trim=True, hot_pwm=44)
        self.cool_since = None

    def demand(self, sample, extra):
        # Keep the two reserve steps for heating near the protection thresholds.
        if sample.core >= 83 or sample.memory >= 84 or sample.memory_hot:
            return 10
        # On a hot start a slow ramp from AUTO can cost two minutes.
        if sample.core >= 81 or sample.memory >= 83:
            return 8
        return min(extra, 8)

    def next(self, s, now):
        s.validate()
        if s.memory_event == "unmonitored":
            raise ValueError("quiet mode requires fresh temperature history")
        if self.duty != 100 and not (s.peak_alarm or s.memory_hot):
            if self.duty is None and s.core < 78 and s.memory < 80:
                return None
            if s.core <= 74 and s.memory <= 76:
                if self.cool_since is None:
                    self.cool_since = now
                if now - self.cool_since >= 60:
                    return self.release()
            else:
                self.cool_since = None
        else:
            self.cool_since = None
        return super().next(s, now)
