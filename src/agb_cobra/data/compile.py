"""Combine the raw source databases into one tree-level table (port of Dataset_compilation.ipynb).

Sources (all public; see the paper's Tables 1 and 2):
  BAAD            baad_data/baad_data.csv
  Chave 2014      chave_data/Chave_GCB_Direct_Harvest_Data.csv + chave_metadata.csv
  Legacy Tree     FIA_LegacyTreeData/NSVB_TREE.csv, NSVB_LOCS.csv, FIATreeSpeciesCode.csv
  Schepaschenko   Schepaschenko_data/Biomass_tree_DB.xlsx (sheet Tree_db)
  Tallo           Tallo_data/Tallo.csv  (no AGB; dropped again in preprocessing)
Covariates:
  WorldClim 2.1   WorldClim2/WorldClim2_30s/wc2.1_30s_bio_{1..19}.tif
  WWF ecoregions  WWF_Ecoregions/wwf_terr_ecos.shp  (ECO_NAME, BIOME)
  Elevation       Google Maps Elevation API (needs a key) or a cached lookup table

Needs the `compile` extras (geopandas, rasterio, shapely, openpyxl). Everything here is a
plain function so the steps can be rerun or swapped individually.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

COMMON_COLUMNS = ["study_reference", "location", "latitude", "longitude", "species", "family", "genus", "phylum",
                  "growing_condition", "height_m", "DBH_cm", "AGB_kg", "wood_density", "database"]

GROWING_CONDITION_LABELS = {
    "FW": "Natural", "1.0": "Natural", 1.0: "Natural", 1: "Natural",
    "2.0": "Planted", 2.0: "Planted", 2: "Planted", 3.0: "Direct seeded", 3: "Direct seeded",
    "PM": "Plantation managed", "GH": "Glasshouse", "FE": "Field experimental",
    "PU": "Plantation unmanaged", "CG": "Common garden",
}

# Coordinates missing in the sources, taken from the original study / site descriptions
COORDINATE_FIXES = [
    ("study_reference", "Mori1979", 39.1362, 141.1500),
    ("location", "ORM", 44.005, -119.658),
]

LB_TO_KG, IN_TO_CM, FT_TO_M = 0.45359237, 2.54, 0.3048


# ---- individual databases --------------------------------------------------------------------

def load_baad(data_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "baad_data" / "baad_data.csv", low_memory=False)
    keep = {"studyName": "study_reference", "d.bh": "DBH_cm", "h.t": "height_m", "m.so": "AGB_kg",
            "location": "location", "latitude": "latitude", "longitude": "longitude", "r.st": "wood_density",
            "family": "family", "growingCondition": "growing_condition", "speciesMatched": "species"}
    df = df[list(keep)].rename(columns=keep)
    df["DBH_cm"] = df["DBH_cm"] * 100  # BAAD d.bh is in metres
    df["wood_density"] = df["wood_density"] / 1000  # BAAD r.st is in kg per cubic metre; every other source is in g per cubic cm
    df["database"] = "baad"
    return df


def load_chave(data_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "chave_data" / "Chave_GCB_Direct_Harvest_Data.csv")
    meta = pd.read_csv(data_dir / "chave_data" / "chave_metadata.csv")
    df = df.merge(meta, left_on="Site", right_on="Locality", how="left")
    keep = {"Site": "study_reference", "DBH(cm)": "DBH_cm", "Total.height(m)": "height_m", "Dry.total.AGB(kg)": "AGB_kg",
            "Locality.1": "location", "Lat. (N)": "latitude", "Long. (E)": "longitude", "Wood.specific.gravity": "wood_density"}
    df = df[list(keep)].rename(columns=keep)
    df["growing_condition"] = "Natural"
    df["database"] = "chave_df"
    return df


def load_legacy_tree(data_dir: Path) -> pd.DataFrame:
    d = data_dir / "FIA_LegacyTreeData"
    trees = pd.read_csv(d / "NSVB_TREE.csv", usecols=["AUTHOR", "LOC", "DO_BH", "HT_TOT", "TT_DW_ADJ", "ST_WD_SG", "TR_ORIGIN", "SPCD"])
    locs = pd.read_csv(d / "NSVB_LOCS.csv", usecols=["AUTHOR", "LOC", "LAT", "LON"])
    species = pd.read_csv(d / "FIATreeSpeciesCode.csv", usecols=["SPCD", "SCI_NAME"])
    df = trees.merge(locs, on=["AUTHOR", "LOC"], how="left")
    df["SPCD"] = df["SPCD"].map(species.set_index("SPCD")["SCI_NAME"])
    df["TT_DW_ADJ"] = df["TT_DW_ADJ"] * LB_TO_KG
    df["DO_BH"] = df["DO_BH"] * IN_TO_CM
    df["HT_TOT"] = df["HT_TOT"] * FT_TO_M
    keep = {"AUTHOR": "study_reference", "DO_BH": "DBH_cm", "HT_TOT": "height_m", "TT_DW_ADJ": "AGB_kg", "LOC": "location",
            "LAT": "latitude", "LON": "longitude", "ST_WD_SG": "wood_density", "TR_ORIGIN": "growing_condition", "SPCD": "species"}
    df = df[list(keep)].rename(columns=keep)
    df["database"] = "FIA_df"
    return df


def load_schepaschenko(data_dir: Path) -> pd.DataFrame:
    df = pd.read_excel(data_dir / "Schepaschenko_data" / "Biomass_tree_DB.xlsx", sheet_name="Tree_db")
    df["location"] = df["Location"] + ", " + df["Country"]
    keep = {"Reference": "study_reference", "DBH": "DBH_cm", "H tree": "height_m", "Pabo": "AGB_kg", "location": "location",
            "Latitude": "latitude", "Longitude": "longitude", "Origin": "growing_condition", "Species": "species"}
    df = df[list(keep)].rename(columns=keep)
    df["database"] = "sch_df"
    return df


def load_tallo(data_dir: Path, exclude_reference_ids: Iterable[int] = (10, 17, 47, 62)) -> pd.DataFrame:
    """Tallo has no AGB, so these rows are dropped in preprocessing; kept for completeness."""
    df = pd.read_csv(data_dir / "Tallo_data" / "Tallo.csv")
    df = df[~df["reference_id"].isin(list(exclude_reference_ids))]
    keep = {"reference_id": "study_reference", "stem_diameter_cm": "DBH_cm", "height_m": "height_m", "latitude": "latitude",
            "longitude": "longitude", "family": "family", "species": "species", "division": "phylum", "genus": "genus",
            "height_outlier": "height_outlier"}
    df = df[list(keep)].rename(columns=keep)
    df["growing_condition"] = "Natural"
    df["database"] = "tallo_df"
    return df


def combine(frames: List[pd.DataFrame]) -> pd.DataFrame:
    full = pd.concat(frames, ignore_index=True)
    full["growing_condition"] = full["growing_condition"].replace(GROWING_CONDITION_LABELS)
    for col, value, lat, lon in COORDINATE_FIXES:
        full.loc[full[col] == value, ["latitude", "longitude"]] = (lat, lon)
    return full


# ---- covariates ------------------------------------------------------------------------------

def add_bioclim(df: pd.DataFrame, tif_dir: Path, resolution: str = "30s") -> pd.DataFrame:
    import rasterio  # optional

    df = df.copy()
    points = list(zip(df["longitude"], df["latitude"]))
    for i in range(1, 20):
        with rasterio.open(tif_dir / f"wc2.1_{resolution}_bio_{i}.tif") as src:
            df[f"bio_{i}"] = [v[0] for v in src.sample(points)]
    return df


def add_ecoregions(df: pd.DataFrame, shapefile: Path) -> pd.DataFrame:
    import geopandas as gpd  # optional
    from shapely.geometry import Point

    wwf = gpd.read_file(shapefile)[["ECO_NAME", "BIOME", "geometry"]]
    gdf = gpd.GeoDataFrame(df.copy(), geometry=[Point(xy) for xy in zip(df["longitude"], df["latitude"])], crs=wwf.crs)
    joined = gpd.sjoin(gdf, wwf, how="left", predicate="within")
    return pd.DataFrame(joined.drop(columns=["geometry", "index_right"]))


def add_elevation_from_lookup(df: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    """Elevation from a table with latitude, longitude, altitude_masl (e.g. a previous compiled CSV)."""
    key = lookup.drop_duplicates(["latitude", "longitude"]).set_index(["latitude", "longitude"])["altitude_masl"]
    df = df.copy()
    df["altitude_masl"] = pd.Series(list(zip(df["latitude"], df["longitude"])), index=df.index).map(key)
    return df


def add_elevation_google(df: pd.DataFrame, api_key: str, batch: int = 512) -> pd.DataFrame:
    """Elevation from the Google Maps Elevation API (the source used for the paper)."""
    import googlemaps  # optional

    client = googlemaps.Client(key=api_key)
    locations = list(zip(df["latitude"], df["longitude"]))
    values: List[float] = []
    for i in range(0, len(locations), batch):
        values.extend(r["elevation"] for r in client.elevation(locations[i:i + batch]))
    df = df.copy()
    df["altitude_masl"] = values
    return df


def compile_all(data_dir: Path, elevation_lookup: Optional[pd.DataFrame] = None, google_api_key: Optional[str] = None,
                include_tallo: bool = True) -> pd.DataFrame:
    frames = [load_baad(data_dir), load_chave(data_dir), load_legacy_tree(data_dir), load_schepaschenko(data_dir)]
    if include_tallo:
        frames.append(load_tallo(data_dir))
    full = combine(frames)
    full = add_bioclim(full, data_dir / "WorldClim2" / "WorldClim2_30s")
    full = add_ecoregions(full, data_dir / "WWF_Ecoregions" / "wwf_terr_ecos.shp")
    if elevation_lookup is not None:
        full = add_elevation_from_lookup(full, elevation_lookup)
    elif google_api_key:
        full = add_elevation_google(full, google_api_key)
    return full
