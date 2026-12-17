"""Sample one GPU in the guest. Publish the last throttle and alarm times in tmpfs."""
from collections import deque
from pathlib import Path
import subprocess
import time


class HeatHistory:
    """Track events on the 1 Hz clock, independently of slow host scans."""

    def __init__(self):
        self.recent = deque(maxlen=12)
        self.hot = self.wide = self.alarm = 0.0
        self.reason = "none"

    def record(self, observed, core, memory):
        if not (0 < core <= 100 and 0 < memory <= 100):
            raise ValueError("invalid guest thermal reading")
        self.recent.append(memory >= 85)
        if memory >= 85:
            self.hot = observed
            if sum(list(self.recent)[-5:]) >= 3:
                self.wide = observed
        if core >= 84:
            self.alarm, self.reason = observed, "core"
        elif memory >= 86:
            self.alarm, self.reason = observed, "memory"
        elif memory >= 85 and sum(self.recent) >= 10:
            self.alarm, self.reason = observed, "persistent"


def capture(directory):
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    temporary = directory / "next"
    previous = limited = 0.0
    heat = HeatHistory()
    device = None
    while True:
        start = time.monotonic()
        observed = float(Path("/proc/uptime").read_text().split()[0])
        uuid, flag, core, memory = subprocess.check_output(
            ["/usr/bin/nvidia-smi", "--query-gpu=uuid,clocks_event_reasons.sw_thermal_slowdown,temperature.gpu,temperature.memory",
             "--format=csv,noheader,nounits"], text=True, timeout=2
        ).strip().split(", ")
        if device is not None and (device != uuid or not 0 < observed - previous <= 2.5):
            raise RuntimeError("interrupted sample sequence")
        if {"Active": True, "Not Active": False}[flag]:
            limited = observed
        heat.record(observed, int(core), int(memory))
        device, previous = uuid, observed
        temporary.write_text(f"{boot} {device} {observed} {limited} "
                             f"{heat.hot} {heat.wide} {heat.alarm} {heat.reason}\n")
        temporary.replace(directory / "latest")
        time.sleep(max(0, 1 - (time.monotonic() - start)))


if __name__ == "__main__":
    capture(Path("/run/r720-thermal"))
