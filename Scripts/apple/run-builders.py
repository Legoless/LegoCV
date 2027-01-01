"""Build one SDK, stopping its other architecture on the first failure."""

from contextlib import suppress
import os
from pathlib import Path
import signal
import subprocess
import sys


sdk, stage, budget, *archs = sys.argv[1:]
jobs = int(budget)
running = {}
signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def interrupt(signum, frame):
    sys.exit(128 + signum)


def wait_one():
    pid, status = os.wait()
    log = running.pop(pid)
    if status:
        subprocess.run(["tail", "-n", "50", log], stdout=sys.stderr)
        sys.exit(1)


for sig in signals:
    signal.signal(sig, interrupt)
try:
    for index, arch in enumerate(archs):
        if len(running) == jobs:
            wait_one()
        count = max(1, (jobs + index) // len(archs))
        log = Path("local/apple") / f"{sdk}-{arch}.log"
        print(f"Building {sdk} {arch} ({count} jobs), see {log}", flush=True)
        args = ["nice", "Scripts/apple/build-arch.sh", sdk, arch, str(count), f"{stage}/{sdk}-{arch}"]
        with log.open("w") as stream:
            redirect = [(os.POSIX_SPAWN_DUP2, stream.fileno(), fd) for fd in (1, 2)]
            # Start an independent group without changing the caller's terminal.
            # Defer cancellation until we know which group to stop.
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
            try:
                pid = os.posix_spawnp("nice", args, os.environ, file_actions=redirect, setpgroup=0, setsigmask=mask)
                running[pid] = log
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
    while running:
        wait_one()
finally:
    for sig in signals:
        signal.signal(sig, signal.SIG_IGN)
    for pid in running:
        with suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGTERM)
    for pid in running:
        with suppress(ChildProcessError):
            os.waitpid(pid, 0)
