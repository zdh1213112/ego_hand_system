"""An advisory GPU lease shared by cooperating recording exporters on this host."""
import fcntl
import os
from pathlib import Path
import subprocess

LOCK_ENV = 'EGO_LABEL_EXPORT_GPU_LOCK'


def default_lock():
    runtime = Path(os.environ.get('XDG_RUNTIME_DIR') or Path.home()/'.cache')
    return runtime/'ego_hand_system'/'label_export_gpu.lock'


def run(command, *, lock_path, runner=subprocess.run, **kwargs):
    if not lock_path:
        return runner(command, **kwargs)
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        # The command also holds the lease if its orchestrator exits unexpectedly.
        return runner(command, **kwargs, pass_fds=(lease.fileno(),))
