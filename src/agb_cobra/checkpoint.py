"""Saving finished pieces of a run so that an interrupted run continues where it stopped.

A run writes three kinds of piece into ``<results folder>/checkpoints``:

    machines_<stage>_repeat<k>_share<f>.npz   the machines' predictions on D_l and on the validation
                                              or test set (the expensive part: fitting the underlying models)
    tuning_<variant>_repeat<k>_share<f>.csv   every (epsilon, alpha) already scored on validation
    result_<variant>_repeat<k>.*              the finished result of one variant on one fold

(``repeat<k>`` in these file names is the number of the fold.)

Every file is written to a temporary name and then renamed, so a crash or a closed laptop can
never leave a half-written file behind. ``fingerprint.json`` records what the run was (config,
data, seed, package version); a folder made by a different run is refused instead of mixed in.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


def fingerprint(config: Dict, y: pd.Series, splits, version: str, X: Optional[pd.DataFrame] = None) -> Dict:
    """What identifies a run: its settings, its data, its partitions and the code that runs it."""
    def digest(b: bytes) -> str:
        return hashlib.sha256(b).hexdigest()[:16]
    return {
        "config": digest(json.dumps(config, sort_keys=True, default=str).encode()),
        "data": digest(np.ascontiguousarray(y.to_numpy(dtype=float)).tobytes()),
        "splits": digest(b"".join(np.ascontiguousarray(part).tobytes() for split in splits for part in split)),
        "features": digest(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes()) if X is not None else None,
        "code": digest(b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.rglob("*.py")))),
        "package_version": version,
    }


class Checkpoint:
    """A folder of finished pieces. With ``directory=None`` nothing is saved or loaded."""

    def __init__(self, directory: Optional[Path] = None, run_fingerprint: Optional[Dict] = None):
        self.directory = Path(directory) if directory is not None else None
        if self.directory is None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        marker = self.directory / "fingerprint.json"
        if run_fingerprint is not None:
            if marker.exists():
                found = json.loads(marker.read_text())
                if found != run_fingerprint:
                    changed = sorted(k for k in run_fingerprint if found.get(k) != run_fingerprint[k])
                    raise RuntimeError(
                        f"{self.directory} holds checkpoints of a different run (changed: {', '.join(changed)}). "
                        "Use --fresh to discard them, or --out to write somewhere else.")
            else:
                self._write(marker, json.dumps(run_fingerprint, indent=2).encode())

    # ---------------------------------------------------------------- helpers
    @property
    def active(self) -> bool:
        return self.directory is not None

    def path(self, name: str) -> Path:
        return self.directory / name

    def has(self, name: str) -> bool:
        return self.active and self.path(name).exists()

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)                      # atomic: the file is either the old or the new one

    # ---------------------------------------------------------------- formats
    def save_arrays(self, name: str, **arrays) -> None:
        if not self.active:
            return
        tmp = self.path(name + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, self.path(name))

    def load_arrays(self, name: str) -> Dict[str, np.ndarray]:
        with np.load(self.path(name), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def save_table(self, name: str, table: pd.DataFrame) -> None:
        if self.active:
            self._write(self.path(name), table.to_csv(index=False).encode())

    def load_table(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.path(name))

    def save_json(self, name: str, obj) -> None:
        if self.active:
            self._write(self.path(name), json.dumps(obj, indent=2, default=str).encode())

    def load_json(self, name: str):
        return json.loads(self.path(name).read_text())
