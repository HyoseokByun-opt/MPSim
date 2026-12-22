"""Folders for the files of the GPU worker, in the system's temporary folder (5.18.0).

Every solve of the worker (amr_fv.py, cv_gpu.py) has one: the labels and tables the worker reads and the fields it writes, for
the stresses of an elasticity solve 24 bytes per voxel and load case. The solve removes its folder when it ends. A run that is
stopped does not get that far, its process ends at once, and up to 5.17.4 its folder stayed. The folder's name now carries the
number of the process, and the folders of processes that are gone are removed when a run is stopped (web/jobs.py) and before
the next solve, as are those that earlier versions left more than two days ago.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import time

_OWN = re.compile(r"mpsim_(?:amr|fans|cv)_p(\d+)_[a-z0-9_]{8}")
_OLD = re.compile(r"mpsim_(?:amr|fans|cv)_[a-z0-9_]{8}")
_OLD_AGE = 2 * 86400.0
_last = 0.0


def _gone(pid, made):
    """The process that made a folder at the time `made` has ended (a number is given again: a younger process is another)."""
    try:
        import psutil
        try:
            return psutil.Process(pid).create_time() > made + 2.0
        except psutil.NoSuchProcess:
            return True
    except Exception:                                                   # noqa: BLE001
        return False


def sweep():
    """Remove the folders of processes that are gone; the number removed."""
    global _last
    _last = time.time()
    n = 0
    try:
        found = [e for e in os.scandir(tempfile.gettempdir()) if e.name.startswith("mpsim_")]
    except OSError:
        return 0
    for e in found:
        try:
            m, made = _OWN.fullmatch(e.name), e.stat().st_ctime
            if (_gone(int(m.group(1)), made) if m else _OLD.fullmatch(e.name) and _last - e.stat().st_mtime > _OLD_AGE) and e.is_dir():
                shutil.rmtree(e.path, ignore_errors=True)
                n += not os.path.exists(e.path)
        except OSError:
            continue
    return n


def make(kind):
    """A new folder for one solve of this process: kind amr, fans or cv."""
    if time.time() - _last > 60.0:
        sweep()
    return tempfile.mkdtemp(prefix=f"mpsim_{kind}_p{os.getpid()}_")
