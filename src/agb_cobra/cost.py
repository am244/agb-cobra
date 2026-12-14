"""The computer and software a run was made on.

``agb-run`` writes ``environment.json`` (this module) next to the results. Energy use and emissions
are measured by CodeCarbon (``cli._start_energy_tracker``) and written to ``emissions.csv``; the
seconds each model takes to fit and to predict are recorded in ``experiment.run_fold`` and written
to ``cost.csv``. Nothing here changes the numerical results.
"""
from __future__ import annotations

import os
import platform
import sys
from typing import Dict, Optional


def environment_info(n_jobs: Optional[int] = None) -> Dict:
    """Hardware and software description to publish alongside the results."""
    info = {
        "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "n_jobs": n_jobs, "python": platform.python_version(),
    }
    for mod in ("numpy", "pandas", "sklearn", "scipy", "lightgbm"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:        # pragma: no cover
            info[mod] = None
    try:                          # total RAM where available (macOS / Linux)
        if sys.platform == "darwin":
            import subprocess
            info["ram_gb"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 1e9
        else:
            info["ram_gb"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except Exception:             # pragma: no cover
        info["ram_gb"] = None
    return info


__all__ = ["environment_info"]
