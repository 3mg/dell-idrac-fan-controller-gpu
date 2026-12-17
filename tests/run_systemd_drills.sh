#!/usr/bin/env bash
# Integration checks on an isolated Linux systemd host. No BMC or guest access.
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(systemctl show -p ServiceWatchdogs --value)" = yes
dir=$(mktemp -d /run/fan-lab.XXXXXXXX)
trap 'rm -f -- "$dir"/*.py && rmdir "$dir"' EXIT
install -m 0644 control_policy.py fan_controller.py state.py utils.py recovery_drill.py \
    safety_guard.py r720_curve.py r720_boost.py r720_host.py tests/{systemd_drill,test_r720_host}.py "$dir/"
chmod 0755 "$dir"
check() {
    local case=$1 mode=$2 log status=0
    log=$(systemd-run --wait --pipe --collect --quiet \
        -p User=nobody -p NoNewPrivileges=yes -p PrivateDevices=yes -p PrivateNetwork=yes \
        -p PrivateTmp=yes -p ProtectSystem=strict -p ProtectHome=yes -p Type=notify \
        -p NotifyAccess=main -p RuntimeMaxSec=88s -p MemoryMax=128M -p CPUQuota=12% \
        -p TimeoutStartSec=14s -p WatchdogSec=20s -p WatchdogSignal=SIGKILL -p Restart=no \
        -p 'ExecStopPost=/usr/bin/echo BACKUP_AUTO ${SERVICE_RESULT}' \
        /usr/bin/python3 -EsBu "$dir/systemd_drill.py" "$case" "$mode" 2>&1) || status=$?
    case "$case" in
        deadlock|spin)
            if ((status != 0)) && [[ "$log" == *"blocked inside decision $case"*"BACKUP_AUTO watchdog"* ]]; then
                return 0
            fi ;;
        *)
            if ((status == 0)) && [[ "$log" == *"AUTOMATIC 4"*"success"*"BACKUP_AUTO success"* ]]; then
                return 0
            fi ;;
    esac
    printf '%s failed\n%s\n' "$mode $case" "$log" >&2
    return 1
}
pids=()
for case in deadlock spin guest-hang guest-down reboot stale; do
    for mode in boost channels; do
        (check "$case" "$mode" && echo "$mode $case passed") &
        pids+=("$!")
    done
done
result=0
for pid in "${pids[@]}"; do wait "$pid" || result=1; done
exit "$result"
