"""An isolated process under the host service manager. No access to real actuators."""
import sys
import threading
from unittest.mock import patch

import r720_host as host
from r720_curve import Channels, Reference, StockCurve
from test_r720_host import BOOT, NEW_BOOT, FANS, TEMPS, guest, GPU


if __name__ != "__main__" or len(sys.argv) != 3 or sys.argv[1] not in (
        "deadlock", "spin", "guest-hang", "guest-down", "reboot", "stale"):
    raise SystemExit("use the isolated systemd test runner")

case, mode = sys.argv[1:]
stock = StockCurve([Reference(22, 31, (40, 42), (4440, 4440, 4320, 5280, 6120, 6120))])
controller = Channels if mode == "channels" else host.Boost
active = False
frame = 0
fixed = guest()


def auto():
    global active
    print("AUTOMATIC", frame, flush=True)
    active = False


def read(*cmd):
    global frame, active
    if cmd[0] == "/usr/sbin/qm":
        frame += 1
        print("sample", frame, flush=True)
        if frame == 4:
            print("fault", case, flush=True)
            if case == "guest-hang":
                return real_read("/bin/sleep", "13")
            if case == "guest-down":
                return guest(exitcode=1)
            if case == "stale":
                return fixed
        if frame == 7:
            assert not active if case != "reboot" else active
            if case == "reboot":
                print("success", flush=True)
                raise SystemExit
        if frame == 8:
            assert active
            print("success", flush=True)
            raise SystemExit
        data = GPU.replace("82 C", "84 C") if frame == 4 and case in ("deadlock", "spin") else GPU
        boot = NEW_BOOT if case == "reboot" and frame >= 4 else BOOT
        return guest(data, boot=boot, uptime=100 + frame)
    if cmd[0] != "/usr/bin/ipmitool":
        raise RuntimeError("unexpected command")
    if "sdr" in cmd:
        return TEMPS if cmd[-1] == "Temperature" else (
            FANS.replace("4440", "7200").replace("6120", "7320") if active else FANS)
    if cmd[-2:] == ("0x01", "0x00"):
        assert frame == 3 or frame == (6 if case == "reboot" else 7)
        active = True
        print("BOOST", frame, flush=True)
    else:
        assert active
        if mode == "channels":
            assert 0 <= int(cmd[-2], 16) < 6
        else:
            assert cmd[-1] == "0x2c"
    return ""


real_read, decide = host.read, controller.next


def decision(self, sample, now):
    if frame == 4 and case in ("deadlock", "spin"):
        assert sample.core == 84 and active
        print("blocked inside decision", case, flush=True)
        if case == "deadlock":
            lock = threading.Lock()
            with lock:
                lock.acquire()
        else:
            while True:
                pass
    return decide(self, sample, now)


with patch.object(host, "read", read), patch.object(host, "request_local_auto", auto), \
        patch.object(controller, "next", decision), patch.object(host.Path, "read_text", return_value="PowerEdge R720"):
    host.run(789, True, lambda: Channels(stock, True) if mode == "channels" else host.Boost())
