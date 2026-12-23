"""Limit the RAM of a training run and forbid swap, enforced by Linux.

Linux can put processes into a memory group (a "cgroup") and limit the memory of
the whole group. `systemd` manages these groups. A temporary group for processes
that already run is called a "scope".
"""

import logging
import os
import subprocess
import time
from pathlib import Path

logger = logging.getLogger(__name__)


def limit_ram(max_ram_gb):
    """Move this process into its own memory group. Child processes join it.

    Call this before anything large is loaded: memory that the process used
    before the move stays counted in the old group.
    """
    group_name = f"training-{os.getpid()}.scope"
    try:
        _create_group(group_name, max_ram_gb)
        group = _wait_until_moved(group_name)
        # at the limit, stop all processes of the group, not only one
        (group / "memory.oom.group").write_text("1")
    except (OSError, subprocess.CalledProcessError, RuntimeError) as error:
        raise RuntimeError(
            f"Could not set the RAM limit (max_ram_gb={max_ram_gb}). "
            "The limit needs a systemd user session. "
            "To train without a RAM limit, set max_ram_gb=null."
        ) from error
    logger.info(
        f"RAM limit is active: {max_ram_gb} GB for this run and its child processes, "
        "no swap. If the run ends with 'Killed' (exit code 137), it needed more RAM "
        "than max_ram_gb."
    )


def _create_group(group_name, max_ram_gb):
    """Ask systemd to create the group, with this process in it."""
    function = [
        "org.freedesktop.systemd1",          # the program: systemd
        "/org/freedesktop/systemd1",         # its main object
        "org.freedesktop.systemd1.Manager",  # the interface of that object
        "StartTransientUnit",                # the function: create a temporary group
    ]
    argument_types = "ssa(sv)a(sa(sv))"  # name, mode, settings, extra groups
    settings = [
        # name, type, value
        ["PIDs", "au", "1", str(os.getpid())],  # a list with 1 number: this process
        ["MemoryMax", "t", str(int(max_ram_gb * 2**30))],  # bytes
        ["MemorySwapMax", "t", "0"],
    ]
    arguments = [group_name, "fail"]  # "fail": stop if the name already exists
    arguments += [str(len(settings))] + [word for setting in settings for word in setting]
    arguments += ["0"]  # no extra groups
    subprocess.run(
        ["busctl", "--user", "--quiet", "call", *function, argument_types, *arguments],
        check=True,
    )


def _wait_until_moved(group_name):
    """Return the folder of the group as soon as this process is in it."""
    for _ in range(100):
        # the file holds one line, for example "0::/user.slice/training-123.scope"
        path = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
        group = Path("/sys/fs/cgroup" + path)
        if group.name == group_name:
            return group
        time.sleep(0.05)
    raise RuntimeError(f"RAM limit is not active: not moved into {group_name}")
