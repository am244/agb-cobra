"""Project-wide constants and the global seed. Nothing here reads files."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# The one seed of the project. Every estimator, target encoder and split receives it as
# ``random_state``; a config file may override it with its own ``random_state`` entry, which the
# command line then passes to everything. No other module contains a seed value.
RANDOM_SEED = 21


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Seed Python's and numpy's global generators (and PYTHONHASHSEED for child processes).

    Every estimator and splitter in the package also receives an explicit ``random_state``; the
    global seed covers any library call that draws from global state instead.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

# --- columns of the compiled dataset ------------------------------------------------------
TARGET = "AGB_kg"
TREE_FEATURES = ["DBH_cm", "height_m", "wood_density"]
# taxon_class is the NCBI rank "class": Magnoliopsida (flowering plants) or Pinopsida (conifers)
TAXON_COLS = ["species", "family", "genus", "taxon_class"]
TAXON_CLASS = "taxon_class"
NCBI_PLANT_ROOT = "Viridiplantae"      # lookups are restricted to green plants (some plant names are also animal names)
COORD_COLS = ["latitude", "longitude", "altitude_masl"]
BIOCLIM_COLS = [f"bio_{i}" for i in range(1, 20)]
ECO_COLS = ["ECO_NAME", "BIOME"]
METADATA_COLS = ["study_reference", "database", "location"]  # never used as model inputs
HIGH_CARDINALITY = ["species", "family", "genus", "ECO_NAME"]  # target-encoded
MISSING_FLAG_PREFIX = "_missing_"

# Studies whose trees form the "expanded" dataset (very large Sequoia / Sequoiadendron / Eucalyptus)
REDWOOD_STUDIES = ["Sillett2010", "Stillett_et_al"]

# Studies that are present in BAAD and also in another source database (the same trees, with small
# differences from unit conversion and rounding). The BAAD copy is kept; these copies are dropped.
STUDIES_ALSO_IN_BAAD = [
    ("FIA_df", "Wang1995"), ("FIA_df", "Wang1996"), ("FIA_df", "Wang2000"), ("FIA_df", "Naidu1998"),
    ("FIA_df", "Aspinwall2013"), ("FIA_df", "Sillett2010"),
    ("chave_df", "Australia"),                    # Williams et al. (2005) in BAAD
    ("sch_df", "Watanabe, Yagi, 1985"),           # Watanabe (1985) in BAAD
]

# Size filters applied in preprocessing (Jucker et al. 2022, Tallo)
MIN_DBH_CM = 1.0
MIN_HEIGHT_M = 1.3
WORLDCLIM_NO_DATA_BELOW = -1e30      # WorldClim marks cells without data (sea) with about -3.4e38
WOOD_DENSITY_UNIT_THRESHOLD = 10.0   # wood density above this cannot be in g per cubic cm: it is in kg per cubic metre

# Biome code of "rock and ice / water" in Olson et al. (2001); such rows are dropped
EXCLUDED_BIOME_CODE = 98

# Strings treated as missing in categorical columns
MISSING_INDICATORS = ["unknown", "Unknown", "missing", "Missing", "n/a", "N/A", "na", "nan", "tree unknown"]

# --- machines -----------------------------------------------------------------------------
ALLOMETRIC_MACHINES = [
    "power_law_DBH", "power_law_H", "power_law_log_DBH", "power_law_log_H",
    "multiple_1", "multiple_2", "multiple_3",
]
ML_MACHINES = ["decision_tree", "random_forest", "bagging_regressor", "boosting_regressor", "lightgbm"]

# Display names used in the paper
DISPLAY_NAMES = {
    "power_law_DBH": "PL-DBH",
    "power_law_H": "PL-H",
    "power_law_log_DBH": "PL-log-DBH",
    "power_law_log_H": "PL-log-H",
    "multiple_1": "Multiple-log-DBH",
    "multiple_2": "Multiple-log-all",
    "multiple_3": "Multiple-log-compound",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "bagging_regressor": "Bagging Regressor",
    "boosting_regressor": "GBDT",
    "lightgbm": "LightGBM",
    "cobra": "COBRA",
}

# --- splits -------------------------------------------------------------------------------
N_OUTER_REPEATS = 3
TEST_FRACTION = 0.10          # of the whole dataset
VALIDATION_FRACTION = 0.10    # of the remaining train+validation data  -> 81 / 9 / 10 overall
N_STRATA_OUTER = 30           # AGB quantile bins for the outer splits
N_STRATA_INNER = 30           # AGB quantile bins for the D_k / D_l split

# --- grouped splits (out-of-domain evaluation: whole groups are held out of training) ----------
# A site is the set of trees with the same latitude and longitude after rounding to this many
# decimal places (0.1 degree, about 11 km north-south).
SITE_COORD_DECIMALS = 1
N_GROUP_FOLDS = 10            # number of folds when a level has many groups
# level -> (column holding the group, or None for the site label; "kfold" or "leave_one_out")
GROUPED_SPLIT_LEVELS = {
    "site": (None, "kfold"),
    "ecoregion": ("ECO_NAME", "kfold"),
    "biome": ("BIOME", "leave_one_out"),
    "database": ("database", "leave_one_out"),
}

# --- hyperparameter search (the same for every experiment and repeat) -------------------------
# epsilon candidates: these quantiles of the machines' prediction differences on D_l
EPSILON_QUANTILES = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
EPSILON_N_PAIRS = 200_000       # random pairs of D_l trees used to estimate the quantiles
EPSILON_REFINE_POINTS = 10      # second pass: evenly spaced values between the best value's neighbours
# alpha candidates in the notation of Biau et al. (2016): the proportion of the M machines that must
# agree, alpha in {1/M, 2/M, ..., 1}. "k/M" means k machines; a proportion such as "1/2" or "5/6" means
# that share of the machines, rounded up to a whole machine; "1" means all machines.
ALPHA_CANDIDATES = ["1/M", "2/M", "1/2", "5/6", "1"]
# Share of the training data given to the machines (D_k); the rest is the aggregation set (D_l).
# Fixed for every experiment, so that all experiments aggregate the same fitted machines.
MACHINE_FRACTION = 0.2

# --- Bayesian model averaging with EM (values of the R code of Picard et al. 2025) ------------
BEM_EPSILON = 1e-6            # stop when no weight or latent probability changes by more than this
BEM_MAX_ITERATIONS = 100_000
BEM_SCALE = "log"             # the mixture is fitted to log-transformed biomass (Picard et al. 2012)

# --- paths (relative to the repository root; override with environment variable AGB_DATA_ROOT) ---
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PACKAGE_ROOT / "results"
CONFIG_DIR = PACKAGE_ROOT / "configs"
