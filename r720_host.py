"""Run a calibrated R720 overlay locally, supervised by systemd. No daemon by default."""
import argparse
import calendar
import math
from uuid import UUID
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import xml.etree.ElementTree as ET

from fan_controller import build_ipmi_control_command, build_ipmi_speed_command
from r720_boost import Boost, Sample
from r720_curve import HOT_PWM, Channels, QuietChannels, StockCurve, validate_channels
from recovery_drill import request_local_auto
from safety_guard import Deadline


IPMI = ("/usr/bin/ipmitool", "-I", "open")


def read(*cmd):
    return subprocess.check_output(cmd, stdin=subprocess.DEVNULL, text=True, timeout=6)


def sensors(kind, expected):
    lines = read(*IPMI, "sdr", "type", kind).splitlines()
    rows = [[field.strip() for field in line.split("|")] for line in lines]
    if any(len(r) != 5 or r[2] != "ok" for r in rows) or [r[0] for r in rows] != expected:
        raise ValueError(f"unhealthy or unexpected {kind} inventory")
    return [r[4] for r in rows]


def number(value, suffix):
    if not value.endswith(suffix) or not value.removesuffix(suffix).isdigit():
        raise ValueError("invalid sensor value or unit")
    return int(value.removesuffix(suffix))


class GuestUnavailable(Exception):
    """No trustworthy fresh guest sample. Return control before retrying."""


class GuestSequence:
    """Reject replay, VM resets and stalled sensors even if QGA returns success."""

    def __init__(self, window=False):
        self.window = window
        self.window_time = 0
        self.between_polls = False
        self.peak_alarm = False
        self.memory_event = "unmonitored"
        self.peak_reason = "none"
        self.boot = None
        self.last = (0, 0)
        self.good = 0

    def observe_window(self, line, boot, gpu, uptime):
        source, device, measured, limited, hot, wide, alarm, reason = line.split()
        measured, limited, hot, wide, alarm = map(float, (measured, limited, hot, wide, alarm))
        if (source != boot or device != gpu or not 0 <= uptime - measured <= 3
                or not 0 <= limited <= measured or not 0 <= wide <= hot <= measured
                or not 0 <= alarm <= measured or reason not in ("none", "core", "memory", "persistent")
                or (alarm == 0) != (reason == "none")):
            raise GuestUnavailable("untrusted thermal history")
        previous = self.window_time if self.boot == UUID(boot) else 0
        if measured <= previous:
            raise GuestUnavailable("stalled thermal history")
        self.between_polls = previous < limited and previous > 0
        self.peak_alarm = 0 < previous < alarm
        self.memory_event = "clear"
        if 0 < previous < hot:
            self.memory_event = "sustained" if wide > previous else "peak"
        self.peak_reason = reason if self.peak_alarm else "none"
        self.window_time = measured

    def observe(self, boot, uptime, stamp):
        if not math.isfinite(uptime) or uptime <= 0 or abs(stamp - time.time()) > 10:
            raise GuestUnavailable("guest timestamp outside the live window")
        if self.boot != boot:
            self.boot = boot
            self.good = 0
        elif uptime <= self.last[0] or stamp <= self.last[1]:
            raise GuestUnavailable("stale guest or GPU sample")
        self.last = uptime, stamp
        self.good += 1
        return self.good >= 3


# Constant guest command. No user-supplied values pass through the shell.
PROBE = ("cat /proc/sys/kernel/random/boot_id /proc/uptime; "
         "LC_ALL=C TZ=UTC exec /usr/bin/nvidia-smi -q -x")


WINDOW_PROBE = "/usr/bin/head -c 256 /run/r720-thermal/latest; " + PROBE


def guest_gpu(vm, sequence):
    try:
        result = json.loads(read("/usr/sbin/qm", "guest", "exec", str(vm), "--timeout", "4", "--",
                                 "/bin/sh", "-ec", WINDOW_PROBE if sequence.window else PROBE))
        if result["exited"] != 1 or result["exitcode"] != 0 or result.get("out-truncated"):
            raise GuestUnavailable("guest execution incomplete")
        data = result["out-data"]
        if sequence.window:
            history, data = data.split("\n", 1)
        boot, uptime, xml = data.split("\n", 2)
        uptime = float(uptime.split()[0])
        root = ET.fromstring(xml)
        gpu, = root.findall("gpu")
        stamp = calendar.timegm(time.strptime(root.findtext("timestamp"), "%a %b %d %H:%M:%S %Y"))
        if sequence.window:
            sequence.observe_window(history, boot, gpu.findtext("uuid"), uptime)
        ready = sequence.observe(UUID(boot), uptime, stamp)
    except (OSError, subprocess.SubprocessError, ET.ParseError, KeyError, TypeError,
            ValueError, IndexError, AttributeError) as error:
        raise GuestUnavailable("guest probe failed") from error
    if gpu.findtext("product_name") != "Tesla V100-PCIE-32GB":
        raise ValueError("unexpected GPU")
    return gpu, ready


def sample(vm, sequence):
    fan = sensors("Fan", [f"Fan{i}" for i in range(1, 7)] + ["Fan Redundancy"])
    if fan.pop() != "Fully Redundant":
        raise ValueError("fan redundancy lost")
    temps = sensors("Temperature", ["Inlet Temp", "Exhaust Temp", "Temp", "Temp"])
    inlet, exhaust, cpu1, cpu2 = (number(v, " degrees C") for v in temps)
    gpu, ready = guest_gpu(vm, sequence)

    def alarm(name):
        flag = gpu.findtext("clocks_event_reasons/clocks_event_reason_" + name)
        return {"Active": True, "Not Active": False}[flag]

    return ready, Sample(tuple(number(v, " RPM") for v in fan), inlet, exhaust, (cpu1, cpu2),
                  number(gpu.findtext("temperature/gpu_temp"), " C"),
                  number(gpu.findtext("temperature/memory_temp"), " C"),
                  number(gpu.findtext("utilization/gpu_util"), " %"),
                  number(gpu.findtext("clocks/sm_clock"), " MHz"),
                  alarm("sw_thermal_slowdown") or sequence.between_polls,
                  any(alarm(k) for k in ("hw_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")),
                  sequence.peak_alarm, sequence.memory_event, sequence.peak_reason)


def notify(payload):
    address = os.environ["NOTIFY_SOCKET"]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
        channel.sendto(payload, "\0" + address[1:] if address.startswith("@") else address)


def transition(old, new, *, extended=False):
    if old == new:
        return
    if new is None:
        request_local_auto()
        return
    if isinstance(new, tuple):
        validate_channels(new, extended=extended)
    elif type(new) is not int or new not in Boost.minimum:
        raise ValueError("unapproved duty")
    if old is None:
        read(*IPMI, *build_ipmi_control_command({}, "manual").argv[1:])
    if isinstance(new, tuple):
        for index, duty in enumerate(new):
            if isinstance(old, tuple) and duty == old[index]:
                continue
            command = build_ipmi_speed_command({}, duty).argv
            read(*IPMI, *command[1:-2], hex(index), command[-1])
    else:
        read(*IPMI, *build_ipmi_speed_command({}, new).argv[1:])


def run(vm, live, policy_factory=Boost, window=False, *, extended=False):
    if not 100 <= vm <= 999999999 or Path("/sys/class/dmi/id/product_name").read_text().strip() != "PowerEdge R720":
        raise ValueError("invalid VM or chassis")
    if live:
        if os.getenv("WATCHDOG_USEC") != "20000000" or int(os.getenv("WATCHDOG_PID", "0")) != os.getpid():
            raise RuntimeError("live operation requires the systemd watchdog")
        request_local_auto()
        notify(b"READY=1")
    policy = policy_factory()
    sequence = GuestSequence(window)
    deadline = Deadline(20)
    try:
        while True:
            start = time.monotonic()
            try:
                ready, s = sample(vm, sequence)
                if time.monotonic() - start > 10:
                    raise GuestUnavailable("sensor sweep too slow")
            except GuestUnavailable as error:
                if not live:
                    raise
                ready, s = False, None
                sequence.good = 0
                print("AUTO:", error, flush=True)
            finished = time.monotonic()
            deadline.renew(finished)
            old = policy.duty
            if ready or not live:
                target = policy.next(s, finished)
            else:
                policy = policy_factory()
                target = None
            if live:
                transition(old, target, extended=extended)
            if s is not None:
                print(json.dumps(dict(**asdict(s), previous=old, requested=target, live=live,
                                      guest_ready=ready)), flush=True)
            if not live or (old == 100 and target is None and isinstance(policy, Channels)):
                return
            notify(b"WATCHDOG=1")
            # The first tachometer read used to start only 1 s after a write.
            # Wait out the BMC refresh before enforcing the same strict floor.
            time.sleep(6 if old != target else max(0, 7 - (time.monotonic() - start)))
    finally:
        if live:
            request_local_auto()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vm", type=int, required=True)
    parser.add_argument("--live", action="store_true", help="enable real local IPMI under systemd")
    parser.add_argument("--stock-table", type=Path, help="known AUTO observations for independent fans")
    parser.add_argument("--thermal-trim", action="store_true", help="enable temperature-based V100 corrections")
    parser.add_argument("--thermal-window", action="store_true", help="require fresh 1 Hz guest thermal history")
    parser.add_argument("--trim-fans", nargs="+", type=int, choices=range(1, 7), metavar="N",
                        help="one-based numbers that receive GPU corrections (default: all)")
    parser.add_argument("--hot-pwm", type=int, choices=HOT_PWM, metavar="N",
                        help="normal PWM ceiling for supervised trials (44-66)")
    parser.add_argument("--quiet-on-demand", action="store_true",
                        help="leave a cool chassis in AUTO and boost all fans on demand")
    args = parser.parse_args()
    if args.quiet_on_demand and (not args.thermal_window or args.trim_fans or args.hot_pwm is not None):
        parser.error("--quiet-on-demand requires --thermal-window and controls all six fans itself")
    if args.hot_pwm is not None and not args.thermal_window:
        parser.error("--hot-pwm requires --thermal-window")
    if args.trim_fans and (not args.thermal_trim or len(set(args.trim_fans)) != len(args.trim_fans)):
        parser.error("--trim-fans requires --thermal-trim and distinct fan numbers")
    if args.thermal_window and not args.thermal_trim:
        parser.error("--thermal-window requires --thermal-trim")
    if args.stock_table:
        with args.stock_table.open(encoding="utf-8") as table:
            curve = StockCurve.from_csv(table)

        def policy():
            if args.quiet_on_demand:
                return QuietChannels(curve)
            return Channels(curve, args.thermal_trim, args.trim_fans, args.hot_pwm)

        run(args.vm, args.live, policy,
            window=args.thermal_window, extended=args.hot_pwm is not None)
    elif args.thermal_trim:
        parser.error("--thermal-trim requires --stock-table")
    else:
        run(args.vm, args.live)


if __name__ == "__main__":
    main()
