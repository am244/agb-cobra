"""Cleaning and imputation: from the compiled raw table to the modelling datasets.

Port of `Dataset_preprocessing.ipynb` (2024), step by step and in the same order:

 1. keep rows with an AGB value (this also removes every Tallo row, which has no AGB)
 2. drop duplicates ignoring study_reference, database and location
 3. normalise missing-value strings to NaN; lower-case the taxonomic columns
 4. drop rows with no biome, biome code 98 (rock and ice / water), negative altitude
    (coordinates in the sea) or a Tallo height-outlier flag
 5. size filter: DBH >= 1 cm and height >= 1.3 m (Jucker et al. 2022)
 6. drop duplicates again
 7. taxonomy infill: genus / family from the NCBI taxonomy for the species name (green plants only),
    standardised names for the rest (optional; needs the `compile` extras and network access);
    the taxonomic names are lower-cased again afterwards
 8. add a _missing_<column> indicator for every column that has missing values
 9. wood density: species mean, then genus mean, then global mean of the Global Wood Density
    database shipped with the R `BIOMASS` package (wdData.rda)
10. drop duplicates once more
10a. taxon_class: the NCBI class of each tree (flowering plants or conifers), replacing phylum
10b. drop the second copy of the studies that are in two source databases (the BAAD copy is kept)
11. "expanded" dataset = everything; "harvest" dataset = without the redwood studies

Step 7 is the only step that cannot be reproduced bit for bit offline (the NCBI database is a
moving snapshot). `preprocess()` therefore accepts `taxonomy=None` to skip it, in which case
the taxonomy columns are left as compiled.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

from ..config import EXCLUDED_BIOME_CODE, METADATA_COLS, NCBI_PLANT_ROOT, STUDIES_ALSO_IN_BAAD, TAXON_CLASS, MIN_DBH_CM, MIN_HEIGHT_M, MISSING_FLAG_PREFIX, MISSING_INDICATORS, TARGET, TAXON_COLS, WOOD_DENSITY_UNIT_THRESHOLD, WORLDCLIM_NO_DATA_BELOW
from ..features import normalise_taxon_names
from .io import drop_redwood_studies

# --------------------------------------------------------------------------------------------
# individual steps (pure functions on a DataFrame)
# --------------------------------------------------------------------------------------------

def drop_duplicates_ignoring_metadata(df: pd.DataFrame, extra_ignore=()) -> pd.DataFrame:
    """Rows identical in every column except the metadata columns are the same tree."""
    ignore = list(METADATA_COLS) + list(extra_ignore)
    mask = df.drop(columns=[c for c in ignore if c in df.columns]).duplicated(keep="first")
    return df[~mask]


def normalise_missing_strings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].replace(MISSING_INDICATORS, np.nan)
    for col in TAXON_COLS:
        if col in df.columns:
            notna = df[col].notna()
            df.loc[notna, col] = df.loc[notna, col].astype(str).str.lower()
    return df


def drop_locations_without_climate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop trees whose coordinates fall on a cell without climate data (sea, in the WorldClim grid)."""
    bio = [c for c in df.columns if c.startswith("bio_")]
    if not bio:
        return df
    return df[~(df[bio] < WORLDCLIM_NO_DATA_BELOW).any(axis=1)]


def drop_unusable_locations(df: pd.DataFrame) -> pd.DataFrame:
    """Underwater locations (no biome, biome 98, altitude below sea level, no climate data) or flagged height outlier."""
    df = drop_locations_without_climate(df)
    df = df.dropna(subset=["BIOME"])
    drop = (df["BIOME"] == EXCLUDED_BIOME_CODE) | (df["altitude_masl"] < 0)
    if "height_outlier" in df.columns:
        drop |= df["height_outlier"] == "Y"
        df = df.drop(columns=["height_outlier"])
        drop = drop.reindex(df.index, fill_value=False)
    return df[~drop]


def size_filter(df: pd.DataFrame, min_dbh: float = MIN_DBH_CM, min_height: float = MIN_HEIGHT_M) -> pd.DataFrame:
    return df[(df["DBH_cm"] >= min_dbh) & (df["height_m"] >= min_height)]


def add_missing_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean _missing_<col> column for every column that has at least one missing value."""
    df = df.copy()
    for col in list(df.columns):
        if df[col].isnull().any():
            df[f"{MISSING_FLAG_PREFIX}{col}"] = df[col].isnull()
    return df


def drop_studies_in_two_databases(df: pd.DataFrame, copies=STUDIES_ALSO_IN_BAAD) -> pd.DataFrame:
    """Remove the non-BAAD copy of every study that is in BAAD and in another source database.

    The exact-duplicate step cannot catch these: the two copies of a tree differ slightly (unit
    conversion and rounding, coordinates given to a different precision, wood density measured in
    one source and filled in the other).
    """
    key = pd.Series(list(zip(df["database"], df["study_reference"])), index=df.index)
    return df[~key.isin(list(copies))]


def wood_density_in_g_per_cm3(df: pd.DataFrame) -> pd.DataFrame:
    """Wood density of every tree in g per cubic centimetre.

    BAAD records wood density in kg per cubic metre; ``compile.load_baad`` converts it. A table
    compiled before that conversion existed still holds BAAD's values in kg per cubic metre:
    those (BAAD rows above ``WOOD_DENSITY_UNIT_THRESHOLD``, which no wood reaches in g per cubic
    centimetre) are divided by 1000 here. Applying this twice changes nothing.
    """
    if "wood_density" not in df.columns:
        return df
    df = df.copy()
    old_unit = (df["database"] == "baad") & (df["wood_density"] > WOOD_DENSITY_UNIT_THRESHOLD)
    df.loc[old_unit, "wood_density"] = df.loc[old_unit, "wood_density"] / 1000
    return df


def finalise(df: pd.DataFrame, ncbi=None, wd_reference: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """The last cleaning steps, which can also be applied to an already compiled dataset:
    wood density in one unit, locations without climate data, the NCBI class of each tree,
    lower-cased names, the wood-density fill-in (when ``wd_reference`` is given), exact duplicates,
    studies in two databases."""
    df = wood_density_in_g_per_cm3(df)
    df = drop_locations_without_climate(df)
    if TAXON_CLASS not in df.columns:
        df = assign_taxon_class(df, ncbi)
    df = normalise_taxon_names(df)
    if wd_reference is not None:
        df = impute_wood_density(df, wd_reference)
    df = drop_duplicates_ignoring_metadata(df)
    df = drop_studies_in_two_databases(df)
    return df.reset_index(drop=True)


def load_wood_density_reference(path: Path) -> pd.DataFrame:
    """Global Wood Density database as shipped in the R BIOMASS package (wdData.rda).

    Reads the .rda with `rdata` (pure Python) or `pyreadr`, whichever is installed.
    """
    try:
        import rdata  # optional dependency

        return rdata.read_rda(str(path))["wdData"]
    except ImportError:
        import pyreadr  # optional dependency

        return pyreadr.read_r(str(path))["wdData"]


def _clean_name(names: pd.Series) -> pd.Series:
    return names.astype("string").str.strip().str.lower()


def impute_wood_density(df: pd.DataFrame, wd_reference: pd.DataFrame) -> pd.DataFrame:
    """Fill every wood density that was not measured: species mean, then genus mean, then global mean.

    The means come from the Global Wood Density database (Chave et al. 2014; Réjou-Méchain et al.
    2017). The reference table holds the genus and the species epithet in separate columns, so
    names are compared as lower-case "genus epithet". A tree whose species is only known to the
    genus (e.g. "fraxinus spp") or is not in the table gets the mean of its genus; a tree whose
    genus is not in the table gets the mean of the whole table.

    A value counts as not measured when it is missing or, in a table that was filled in before,
    when its ``_missing_wood_density`` flag is set; those are filled again, so the result does
    not depend on an earlier fill-in.
    """
    df = df.copy()
    flag = MISSING_FLAG_PREFIX + "wood_density"
    if flag in df.columns:
        df.loc[df[flag].astype(bool), "wood_density"] = np.nan
    ref_genus = _clean_name(wd_reference["genus"])
    ref_binomial = ref_genus + " " + _clean_name(wd_reference["species"])
    wd = wd_reference["wd"].astype(float)
    species_mean = wd.groupby(ref_binomial.to_numpy()).mean()
    genus_mean = wd.groupby(ref_genus.to_numpy()).mean()

    species = _clean_name(df["species"])
    genus = _clean_name(df["genus"]) if "genus" in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")
    genus = genus.fillna(species.str.split().str[0])            # no genus column value: the first word of the species
    missing = df["wood_density"].isna()
    df.loc[missing, "wood_density"] = species[missing].map(species_mean).astype(float)
    missing = df["wood_density"].isna()
    df.loc[missing, "wood_density"] = genus[missing].map(genus_mean).astype(float)
    df["wood_density"] = df["wood_density"].fillna(float(wd.mean()))
    return df


def _ncbi():
    from ete3 import NCBITaxa  # optional dependency; downloads the NCBI taxonomy on first use

    return NCBITaxa()


def ncbi_plant_lineages(names, ncbi=None) -> dict:
    """NCBI lineage {rank: name} of each scientific name, looking only at green plants.

    A name can belong to several taxa (the genus names Ficus and Robinia are also animal genera);
    only a taxon inside ``NCBI_PLANT_ROOT`` is accepted. Names are matched without regard to case.
    Names NCBI does not know are absent from the result.
    """
    ncbi = ncbi or _ncbi()
    plants = ncbi.get_name_translator([NCBI_PLANT_ROOT])[NCBI_PLANT_ROOT][0]
    names = sorted({str(n).strip().lower() for n in names if isinstance(n, str) and n.strip()})
    found = {k.lower(): v for k, v in ncbi.get_name_translator(names).items()}
    out = {}
    for name in names:
        for taxid in found.get(name, []):
            lineage = ncbi.get_lineage(taxid)
            if plants in lineage:
                ranks, labels = ncbi.get_rank(lineage), ncbi.get_taxid_translator(lineage)
                out[name] = {ranks[t]: labels[t] for t in lineage if ranks[t] not in ("no rank", "clade")}
                break
    return out


def assign_taxon_class(df: pd.DataFrame, ncbi=None) -> pd.DataFrame:
    """Add ``taxon_class``: the NCBI class of each tree (Magnoliopsida, flowering plants; Pinopsida, conifers).

    Looked up from the species name; if NCBI does not know the species, from the genus; if not the
    genus, from the family. Trees with no recorded species keep a missing value (imputed later, like
    the other taxonomic columns). Replaces the former ``phylum`` column, which held the name
    "Streptophyta" or "Tracheophyta" depending on which service had resolved the name, and so did
    not distinguish any group of trees. Raises if a tree with a species cannot be classified.
    """
    df = normalise_taxon_names(df.drop(columns=[c for c in ("phylum", f"{MISSING_FLAG_PREFIX}phylum") if c in df.columns]).assign(**{TAXON_CLASS: np.nan}))
    lineages = ncbi_plant_lineages(pd.concat([df["species"], df["genus"], df["family"]]).dropna().unique(), ncbi)
    classes = {name: lin.get("class") for name, lin in lineages.items() if lin.get("class")}
    result = pd.Series(np.nan, index=df.index, dtype=object)
    for col in ("species", "genus", "family"):
        result = result.where(result.notna(), df[col].map(classes))
    unresolved = sorted(df.loc[result.isna() & df["species"].notna(), "species"].unique())
    if unresolved:
        raise ValueError(f"no NCBI class found for {len(unresolved)} species, e.g. {unresolved[:5]}")
    df[TAXON_CLASS] = result.str.lower()
    df[f"{MISSING_FLAG_PREFIX}{TAXON_CLASS}"] = df[TAXON_CLASS].isna()
    return df


def infill_taxonomy_ncbi(df: pd.DataFrame) -> pd.DataFrame:
    """Genus and family from the NCBI taxonomy for the species name; names NCBI does not know are
    standardised with EcoNameTranslator. Requires `ete3` (downloads the NCBI dump on first use)
    and `EcoNameTranslator`. Not reproducible across NCBI snapshots."""
    from EcoNameTranslator import classify  # optional dependency

    df = df.copy()
    lineages = ncbi_plant_lineages(df["species"].dropna().unique())
    key = df["species"].astype(object).where(df["species"].isna(), df["species"].astype(str).str.strip().str.lower())
    for col in ["genus", "family"]:
        df[col] = key.map({name: lin.get(col) for name, lin in lineages.items()})
    unmatched = sorted(df.loc[~key.isin(list(lineages)) & df["species"].notna(), "species"].unique())
    if unmatched:
        std = classify(unmatched)
        for sp, (name, info) in std.items():
            rows = df["species"] == sp
            df.loc[rows, "species"] = name
            for col in ["genus", "family"]:
                df.loc[rows, col] = info.get(col)
    return df


# --------------------------------------------------------------------------------------------
# the whole pipeline
# --------------------------------------------------------------------------------------------

def preprocess(raw: pd.DataFrame, wd_reference: Optional[pd.DataFrame] = None,
               taxonomy: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
               verbose: bool = True) -> pd.DataFrame:
    """Raw compiled table -> the 'expanded' modelling dataset (all trees).

    wd_reference : Global Wood Density table (see load_wood_density_reference); if None the
                   wood-density step is skipped
    taxonomy     : function applied at step 7, e.g. infill_taxonomy_ncbi; None skips it
    """
    log = print if verbose else (lambda *a, **k: None)
    df = raw.dropna(subset=[TARGET])
    log(f"rows with AGB: {len(df)}")
    df = drop_duplicates_ignoring_metadata(df).reset_index(drop=True)
    log(f"after dropping duplicates: {len(df)}")
    df = normalise_missing_strings(df)
    df = drop_unusable_locations(df)
    log(f"after dropping unusable locations: {len(df)}")
    n = len(df)
    df = size_filter(df)
    log(f"size filter removed {n - len(df)} rows")
    df = drop_duplicates_ignoring_metadata(df)
    if taxonomy is not None:
        df = taxonomy(df)
        df["species"] = df["species"].replace(MISSING_INDICATORS, np.nan)
        df = normalise_taxon_names(df)      # the infill returns capitalised names: lower-case again
    df = add_missing_indicators(df)
    df = finalise(df, wd_reference=wd_reference)
    log(f"final rows: {len(df)}")
    return df


def split_variants(expanded: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(harvest, expanded): the harvest dataset drops the redwood studies."""
    return drop_redwood_studies(expanded).reset_index(drop=True), expanded
