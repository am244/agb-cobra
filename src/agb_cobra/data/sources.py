"""Where the data come from, and a check of what is already on disk.

The data are not redistributed with the code (each source has its own terms). ``SOURCES`` lists,
for every input, where to get it and where the pipeline expects it under the data folder
(``AGB_DATA_DIR``, default ``./data``). ``status`` reports what is present and what is missing,
with the download page for anything missing.

Folder layout expected by ``agb-data build``::

    <AGB_DATA_DIR>/
      baad_data/baad_data.csv
      chave_data/Chave_GCB_Direct_Harvest_Data.csv, chave_metadata.csv
      FIA_LegacyTreeData/NSVB_TREE.csv, NSVB_LOCS.csv, FIATreeSpeciesCode.csv
      Schepaschenko_data/Biomass_tree_DB.xlsx
      Tallo_data/Tallo.csv
      WorldClim2/WorldClim2_30s/wc2.1_30s_bio_1.tif ... wc2.1_30s_bio_19.tif
      WWF_Ecoregions/wwf_terr_ecos.shp (+ .dbf, .shx, .prj)
      R_BIOMASS/wdData.rda
      elevation_lookup.csv                      (latitude, longitude, altitude_masl)
      Compiled/                                 (written by ``agb-data build``)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import pandas as pd


@dataclass(frozen=True)
class Source:
    name: str
    role: str                 # what it contributes
    files: Sequence[str]      # paths relative to the data folder that must exist
    where: str                # page to download it from
    note: str = ""


SOURCES: List[Source] = [
    Source("BAAD (Falster et al. 2015)", "trees", ["baad_data/baad_data.csv"],
           "https://doi.org/10.6084/m9.figshare.3562221", "file baad_data.zip; also at https://github.com/dfalster/baad"),
    Source("Chave et al. (2014)", "trees", ["chave_data/Chave_GCB_Direct_Harvest_Data.csv", "chave_data/chave_metadata.csv"],
           "https://doi.org/10.5281/zenodo.14932971", "file pantropical_allometry.zip"),
    Source("Legacy Tree Data (Radtke et al. 2015)", "trees",
           ["FIA_LegacyTreeData/NSVB_TREE.csv", "FIA_LegacyTreeData/NSVB_LOCS.csv", "FIA_LegacyTreeData/FIATreeSpeciesCode.csv"],
           "https://doi.org/10.7294/22582432", "LegacyTreeData v2"),
    Source("Schepaschenko et al. (2017)", "trees", ["Schepaschenko_data/Biomass_tree_DB.xlsx"],
           "https://doi.org/10.1594/PANGAEA.871492", "tree-level database"),
    Source("Tallo (Jucker et al. 2022)", "size thresholds and outlier flags", ["Tallo_data/Tallo.csv"],
           "https://doi.org/10.5281/zenodo.6637599", "version 1.0.0"),
    Source("WorldClim 2.1 bioclimatic variables, 30 arc-seconds", "climate features",
           [f"WorldClim2/WorldClim2_30s/wc2.1_30s_bio_{i}.tif" for i in range(1, 20)],
           "https://www.worldclim.org/data/worldclim21.html", "about 10 GB unzipped"),
    Source("WWF terrestrial ecoregions (Olson et al. 2001)", "ecoregion and biome", ["WWF_Ecoregions/wwf_terr_ecos.shp"],
           "https://www.worldwildlife.org/publications/terrestrial-ecoregions-of-the-world"),
    Source("Global Wood Density database (R package BIOMASS)", "wood density infill", ["R_BIOMASS/wdData.rda"],
           "https://cran.r-project.org/package=BIOMASS", "file data/wdData.rda inside the package source"),
    Source("Elevation lookup", "altitude", ["elevation_lookup.csv"],
           "https://developers.google.com/maps/documentation/elevation/overview",
           "made by `agb-data build --google-api-key ...` on first use, then reused"),
]

COMPILED_FILES = {"harvest": "Compiled/harvest.csv", "expanded": "Compiled/expanded.csv"}


def data_dir() -> Path:
    """The data folder: ``AGB_DATA_DIR`` if set, else ``./data``, else ``data`` at the root of the repository."""
    env = os.environ.get("AGB_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    here = Path("data")
    if here.exists():
        return here.resolve()
    from ..config import PACKAGE_ROOT

    return (PACKAGE_ROOT / "data").resolve()


def status(root: Path = None) -> pd.DataFrame:
    """One row per source: how many of its files are present, and where to get it."""
    root = Path(root) if root is not None else data_dir()
    rows = []
    for s in SOURCES:
        present = sum((root / f).exists() for f in s.files)
        rows.append({"source": s.name, "used for": s.role, "files present": f"{present}/{len(s.files)}",
                     "ready": present == len(s.files), "get it from": s.where, "note": s.note,
                     "first missing file": next((f for f in s.files if not (root / f).exists()), "")})
    for name, f in COMPILED_FILES.items():
        rows.append({"source": f"compiled dataset: {name}", "used for": "the experiments", "files present": f"{int((root / f).exists())}/1",
                     "ready": (root / f).exists(), "get it from": "run `agb-data build`", "note": "", "first missing file": "" if (root / f).exists() else f})
    return pd.DataFrame(rows)
