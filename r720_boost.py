"""A conservative boost overlay for a calibrated six-fan R720 with one V100.

None means hand back to the BMC. Manual requests use one common duty, never
the current manual RPM as a new baseline. A failed sample ends the session.
"""
import math
from dataclasses import dataclass

from control_policy import SensorSnapshot, determine_control_temperature


@dataclass(frozen=True)
class Sample:
    rpm: tuple[int, ...]
    inlet: int
    exhaust: int
    cpu: tuple[int, int]
    core: int
    memory: int
    busy: int
    mhz: int
    thermal: bool
    hardware_alarm: bool
    peak_alarm: bool = False
    memory_event: str = "unmonitored"
    peak_reason: str = "none"

    @property
    def memory_hot(self):
        return self.memory >= 85 or self.memory_event in ("peak", "sustained")

    def validate(self):
        if len(self.rpm) != 6 or len(self.cpu) != 2:
            raise ValueError("incomplete platform readings")
        for value, lower, upper in [
                (self.inlet, 1, 26), (self.exhaust, 1, 38),
                (self.core, 1, 100), (self.memory, 1, 100),
                (self.busy, 0, 100), (self.mhz, 1, 1800),
                *((x, 1, 61) for x in self.cpu),
                *((x, 4000, 18000) for x in self.rpm)]:
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError("outside calibrated envelope")
        if self.memory_event not in ("unmonitored", "clear", "peak", "sustained"):
            raise ValueError("unknown memory event")
        if self.hardware_alarm is not False or type(self.thermal) is not bool or type(self.peak_alarm) is not bool:
            raise ValueError("GPU hardware alarm or unknown status")


class Boost:
    """Hysteresis in both temperature and time. Call once per fresh scan."""

    # Minimum individual tachometer readings after settling, including tolerance.
    minimum = {44: 6960, 50: 7680, 55: 8160, 65: 9120, 100: 12840}

    def __init__(self):
        self.duty = None
        self.floor = None
        self.changed = 0
        self.last = None
        self.cool_since = None
        self.hot_since = None

    def next(self, s: Sample, now: float):
        s.validate()
        if not math.isfinite(now) or (self.last is not None and not 0 < now - self.last < 20):
            raise ValueError("stale or reordered samples")
        self.last = now
        shortfall = False
        if self.duty is None:
            # +1000 must fit even on the fastest channel. Do not mask a BMC ramp.
            if max(s.rpm) > 6240:
                self.hot_since = None
                self.floor = None
                return None
            self.floor = s.rpm
        else:
            if any(r < f for r, f in zip(s.rpm, self.floor, strict=True)):
                raise ValueError(f"fan below its automatic baseline: {s.rpm}, baseline {self.floor}")
            if now - self.changed >= 15 and min(s.rpm) < self.minimum[self.duty]:
                raise ValueError("fan did not reach requested band")
            shortfall = now - self.changed >= 15 and any(
                r < f + 1000 for r, f in zip(s.rpm, self.floor, strict=True))

        peak = determine_control_temperature(SensorSnapshot(s.cpu, [s.core, s.memory]), "max").control_temperature
        if s.core >= 84 or s.memory >= 85:
            target = 100
        elif s.core >= 83 or s.memory >= 84:
            target = max(55, min(self.duty or 0, 65))
        elif peak >= 72 or s.thermal or (self.duty and peak > 67):
            target = 44 if max(self.floor) <= 6120 else 50
            # Consecutive thermal limiting raises airflow without reacting to a
            # single throttle bit. Hold an effective band for the active workload.
            if s.thermal:
                if self.hot_since is None:
                    self.hot_since = now
                if now - self.hot_since >= 20:
                    target = max(target, {None: 44, 44: 50, 50: 55, 55: 65, 65: 65, 100: 65}[self.duty])
                    self.hot_since = now
            if shortfall:
                target = max(target, 50)
            if self.duty and peak >= 78:
                target = max(target, min(self.duty, 55))
        else:
            target = None
        if not s.thermal:
            self.hot_since = None
        if self.duty and (target or 0) < self.duty:
            # An idle GPU can still have hot HBM. Never give up cooling on a
            # single utilisation dip between generations.
            if self.cool_since is None:
                self.cool_since = now
            if now - self.cool_since < 30:
                return self.duty
        self.cool_since = None
        if target != self.duty:
            self.changed = now
            self.duty = target
        return target
