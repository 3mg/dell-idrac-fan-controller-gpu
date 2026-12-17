"""State for an independent supervisor. No I/O or actuator is enabled on import."""

import math
import time
from enum import Enum, auto


class Action(Enum):
    IDLE = auto()
    FAULT = auto()


class Deadline:
    """Only fresh, strictly ordered samples from the same clock renew a lease."""

    def __init__(self, ttl):
        if type(ttl) not in (int, float) or not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("invalid heartbeat timeout")
        self.ttl = ttl
        self.last = time.monotonic()

    def expired(self):
        return time.monotonic() - self.last >= self.ttl

    def renew(self, sampled):
        now = time.monotonic()
        if (type(sampled) not in (int, float) or not math.isfinite(sampled)
                or not self.last < sampled <= now or now - self.last >= self.ttl):
            raise ValueError("late, invalid or replayed heartbeat")
        self.last = sampled


class FanGuard:
    """The supervisor owns the actuator. Its callbacks must have bounded timeouts.

    request_auto issues the command. Only an independent read_auto may confirm it.
    apply receives a validated, positive offset request. All exceptions latch AUTO.
    A healthy idle transition may resume only after automatic mode was confirmed.
    """

    def __init__(self, request_auto, read_auto, apply, ttl=20):
        self.deadline = Deadline(ttl)
        self.request_auto = request_auto
        self.read_auto = read_auto
        self.apply = apply
        self.manual = self.confirmed = self.tripped = False
        self.restore()

    def restore(self):
        self.manual = self.confirmed = False
        try:
            if self.request_auto() is not False:
                self.confirmed = self.read_auto() is True
        except Exception:
            self.confirmed = False
        if not self.confirmed:
            self.tripped = True

    def trip(self):
        self.tripped = True
        self.restore()

    def poll(self):
        if self.tripped:
            if not self.confirmed:
                self.restore()
        elif self.deadline.expired():
            self.trip()

    def sample(self, sampled, request):
        self.poll()
        if self.tripped:
            return
        try:
            self.deadline.renew(sampled)
            if request is Action.IDLE:
                if self.manual:
                    self.restore()
                return
            if type(request) is not int or request <= 0:
                self.trip()
                return
            self.confirmed = False
            if self.apply(request) is not True or self.deadline.expired():
                self.trip()
                return
            self.manual = True
        except Exception:
            self.trip()


def watch_heartbeats(channel, ttl, recover, ready=None):
    """One-shot local supervisor. The sender must timestamp each fresh sample.

    On silence, malformed input or exit, request automatic mode and terminate.
    A late message cannot revive the controller. An acknowledgment is not readback.
    """
    import select

    deadline = Deadline(ttl)
    count = 0
    try:
        if ready is not None:
            ready()
        while True:
            remaining = deadline.ttl - (time.monotonic() - deadline.last)
            if remaining <= 0:
                return "timeout", count, time.monotonic() - deadline.last
            if not select.select([channel], [], [], remaining)[0]:
                continue
            stamp = channel.recv(65)
            if not stamp or len(stamp) > 64:
                raise ValueError("invalid heartbeat size")
            deadline.renew(float(stamp))
            count += 1
    finally:
        recover()
