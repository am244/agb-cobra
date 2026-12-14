"""Reading the compiled, preprocessed dataset."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import pandas as pd

from ..config import REDWOOD_STUDIES, TARGET


def data_root() -> Path:
    """Folder holding the compiled CSVs.

    Looked for in this order: ``AGB_DATA_ROOT`` (an explicit folder of compiled CSVs);
    ``<AGB_DATA_DIR>/Compiled`` (written by ``agb-data build``; ``AGB_DATA_DIR`` defaults to
    ``./data``).
    """
    env = os.environ.get("AGB_DATA_ROOT")
    if env:
        return Path(env)
    from .sources import data_dir

    built = data_dir() / "Compiled"
    if built.exists():
        return built
    raise FileNotFoundError("no compiled dataset found: run `agb-data status` to see what is needed, then `agb-data build`")


# File names of the compiled datasets, as written by `agb-data build`
PAPER_FILES = {
    "destructive_harvest": ["destructive_harvest.csv"],
    "extended": ["extended.csv"],
    "raw": ["raw.csv"],
}


def load_compiled(name_or_path: str = "destructive_harvest") -> pd.DataFrame:
    """Load a compiled dataset by name or by path.

    "destructive_harvest"  : the destructive harvest dataset of the paper (felled and weighed trees, cleaned)
    "extended" : the extended dataset (the destructive harvest dataset plus the studies of very large trees)
    "raw"      : the four source databases combined, before cleaning
    """
    p = Path(name_or_path)
    if not p.exists():
        root = data_root()
        candidates = [root / f for f in PAPER_FILES.get(name_or_path, [name_or_path])]
        p = next((c for c in candidates if c.exists()), candidates[0])
    return pd.read_csv(p)


def load_dataset(name_or_path: str = "destructive_harvest") -> Tuple[pd.DataFrame, pd.Series]:
    """(X, y) with the target column removed from X. Row order and index match the CSV."""
    df = load_compiled(name_or_path)
    return df.drop(columns=[TARGET]), df[TARGET]


def drop_redwood_studies(df: pd.DataFrame) -> pd.DataFrame:
    """The 'destructive_harvest' dataset is the 'extended' one without the very large tree studies."""
    return df[~df["study_reference"].isin(REDWOOD_STUDIES)]
