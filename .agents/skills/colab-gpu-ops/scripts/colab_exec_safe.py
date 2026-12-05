#!/usr/bin/env python3
"""Fail-fast watchdog wrapper for `colab exec` (eliminates Connection-was-lost hangs).

Usage:
    python3 .agents/skills/colab-gpu-ops/scripts/colab_exec_safe.py \
        -s l4-wave6 -f /path/to/remote_driver.py [--retries 2] [--connect-timeout 35]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time

HANG_SIGNATURES = (
    "Connection was lost.",
    "UNEXPECTED_EOF_WHILE_READING",
    "MaxRetryError",
)


def restart_kernel(session: str) -> None:
    print(f"[colab_exec_safe] Restarting kernel on '{session}'...", flush=True)
    subprocess.run(["colab", "restart-kernel", "-s", session], check=False)
    time.sleep(4.0)


def run_once(session: str, script_path: str, connect_timeout: float) -> tuple[int, bool]:
    cmd = ["colab", "exec", "-s", session, "--timeout", "0", "-f", script_path]
    p = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert p.stdout is not None
    got_output = threading.Event()
    hung_reason: list[str] = []

    def connect_watchdog() -> None:
        if not got_output.wait(connect_timeout):
            hung_reason.append(f"no output within {connect_timeout:.0f}s")
            try:
                p.kill()
            except OSError:
                pass

    wd = threading.Thread(target=connect_watchdog, daemon=True)
    wd.start()

    for line in p.stdout:
        got_output.set()
        print(line, end="", flush=True)
        for sig in HANG_SIGNATURES:
            if sig in line:
                hung_reason.append(sig)
                try:
                    p.kill()
                except OSError:
                    pass
                break
        if hung_reason:
            break

    rc = p.wait()
    if hung_reason:
        print(f"\n[colab_exec_safe] Aborted hung colab exec ({hung_reason[0]})", flush=True)
        return (42, True)
    return (rc, False)


def main() -> int:
    ap = argparse.ArgumentParser(description="Watchdog wrapper for colab exec")
    ap.add_argument("-s", "--session", required=True, help="Colab session name")
    ap.add_argument("-f", "--file", required=True, help="Local Python driver file to execute")
    ap.add_argument("--retries", type=int, default=2, help="Auto restart-kernel retries on socket drop")
    ap.add_argument("--connect-timeout", type=float, default=35.0, help="Max seconds to wait for first output line")
    ap.add_argument("--restart-first", action="store_true", help="Restart kernel before first attempt (recommended right after colab upload)")
    args = ap.parse_args()

    if args.restart_first:
        restart_kernel(args.session)

    for attempt in range(args.retries + 1):
        rc, retriable = run_once(args.session, args.file, args.connect_timeout)
        if rc == 0:
            return 0
        if not retriable or attempt >= args.retries:
            return rc
        restart_kernel(args.session)
    return 1


if __name__ == "__main__":
    sys.exit(main())
