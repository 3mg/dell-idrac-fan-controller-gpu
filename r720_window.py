"""Sample one GPU in the guest. Publish the last throttle and alarm times in tmpfs."""
from pathlib import Path
import subprocess
import time


def capture(directory):
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    temporary = directory / "next"
    previous = limited = alarm = 0.0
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
        core, memory = int(core), int(memory)
        if not (0 < core <= 100 and 0 < memory <= 100):
            raise ValueError("invalid guest thermal reading")
        if core >= 84 or memory >= 85:
            alarm = observed
        device, previous = uuid, observed
        temporary.write_text(f"{boot} {device} {observed} {limited} {alarm}\n")
        temporary.replace(directory / "latest")
        time.sleep(max(0, 1 - (time.monotonic() - start)))


if __name__ == "__main__":
    capture(Path("/run/r720-thermal"))
