"""Linux-only recovery drill. Never requests manual mode or a fan speed."""

import argparse
import os
import signal
import socket
import subprocess
import time

from fan_controller import build_ipmi_control_command
from safety_guard import watch_heartbeats


def request_local_auto():
    """Limit the operation to the local driver and a literal AUTO payload."""
    spec = build_ipmi_control_command({}, "automatic")
    if list(spec.argv) != ["ipmitool", "raw", "0x30", "0x30", "0x01", "0x01"]:
        raise RuntimeError("unexpected IPMI command")
    command = ["/usr/bin/ipmitool", "-I", "open", *spec.argv[1:]]
    if os.geteuid() != 0:
        command = ["/usr/bin/sudo", "-n", *command]
    remaining = 3
    while True:
        try:
            subprocess.run(command, stdin=subprocess.DEVNULL, check=True, timeout=6)
            return
        except (OSError, subprocess.SubprocessError):
            remaining -= 1
            if not remaining:
                raise
            time.sleep(1)


def exercise(fault, ttl, recover):
    """Stop only a disposable heartbeat sender. Never target a running service."""
    reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    child = os.fork()
    if child == 0:
        try:
            reader.close()
            writer.settimeout(ttl)
            if writer.recv(1) != b"+":
                os._exit(2)
            writer.send(str(time.monotonic()).encode("ascii"))
            os.kill(os.getpid(), {"freeze": signal.SIGSTOP, "death": signal.SIGKILL}[fault])
        finally:
            os._exit(3)
    try:
        writer.close()
        reason, count, elapsed = watch_heartbeats(reader, ttl, recover, ready=lambda: reader.send(b"+"))
        _, status = os.waitpid(child, os.WUNTRACED | os.WNOHANG)
        correct_fault = ((fault == "freeze" and os.WIFSTOPPED(status)
                          and os.WSTOPSIG(status) == signal.SIGSTOP)
                         or (fault == "death" and os.WIFSIGNALED(status)
                             and os.WTERMSIG(status) == signal.SIGKILL))
        if not (correct_fault and count == 1 and reason == "timeout" and elapsed >= ttl):
            raise RuntimeError("did not reproduce the requested heartbeat timeout")
        return elapsed
    finally:
        reader.close()
        try:
            # A stopped child is still ours. Never signal a reaped PID.
            pid, _ = os.waitpid(child, os.WNOHANG)
            if not pid:
                os.kill(child, signal.SIGKILL)
                os.waitpid(child, 0)
        except ChildProcessError:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fault", choices=("freeze", "death"))
    parser.add_argument("--request-local-auto", action="store_true",
                        help="send an actual automatic-mode request to the local BMC")
    args = parser.parse_args()
    action = request_local_auto if args.request_local_auto else lambda: None
    delay = exercise(args.fault, 5, action)
    result = "AUTO acknowledged, mode unverified" if args.request_local_auto else "simulated"
    print(f"{args.fault} heartbeat timeout after {delay:.3f}s: {result}")
