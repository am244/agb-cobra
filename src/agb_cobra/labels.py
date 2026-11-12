"""The names and labels used in every table and figure, defined once.

Abbreviations follow the paper and are used everywhere, never mixed with the spelled-out form:

    AGB   above-ground biomass of a tree (kg)
    DBH   diameter at breast height (cm)
    H     total tree height (m)
    RMSE  root mean squared error (kg)
    MAE   mean absolute error (kg)
    MBE   mean bias error, predicted minus observed (kg); positive = over-estimation
    BMA   Bayesian model averaging
"""
from __future__ import annotations

# --- the two datasets --------------------------------------------------------------------------
# key (used in configs, file names and on the command line) -> name in the paper and what it is
DATASETS = {
    "harvest": {
        "label": "Destructive harvest dataset",
        "description": "Trees that were felled and weighed, compiled from the four source databases and cleaned. "
                       "It excludes the studies of very large trees. Used in Experiments 1, 2 and 3.1.",
    },
    "expanded": {
        "label": "Expanded dataset",
        "description": "The destructive harvest dataset plus the studies of very large trees. Used in Experiment 3.2.",
    },
}

# --- source databases (values of the `database` column) -------------------------------------------
DATABASES = {
    "baad": "BAAD",
    "chave_df": "Chave et al. (2014)",
    "FIA_df": "Legacy Tree Data",
    "sch_df": "Schepaschenko et al. (2017)",
}

# --- methods ------------------------------------------------------------------------------------
VARIANTS = {
    "cobra_conventional": "COBRA-conventional",
    "cobra_combined": "COBRA-combined",
    "delta_cobra": "δ-COBRA",
    "delta_cobra_expanded": "δ-COBRA",
}
EXPERIMENTS = {
    "cobra_conventional": "Experiment 1",
    "cobra_combined": "Experiment 2",
    "delta_cobra": "Experiment 3.1",
    "delta_cobra_expanded": "Experiment 3.2",
}
BMA = {"cobra_conventional": "BMA (conventional models)", "cobra_combined": "BMA (all models)"}
BMA_DEFAULT = "BMA (all models)"
GROUPS = {
    "conventional": "Conventional allometric models",
    "ml": "Tree-based machine learning models",
    "bma": "Bayesian model averaging (BMA)",
    "cobra": "COBRA variants",
}
SPLITS = {None: "Random splits", "site": "Sites held out", "ecoregion": "Ecoregions held out",
          "biome": "Biomes held out", "database": "Databases held out"}

# --- axis labels --------------------------------------------------------------------------------
AGB = "AGB (kg)"
DBH = "DBH (cm)"
H = "H (m)"
OBSERVED_AGB = "Observed AGB (kg)"
PREDICTED_AGB = "Predicted AGB (kg)"
OBSERVED_AGB_CLASS = "Observed AGB class (kg)"
N_TREES = "Number of trees"
METRICS = {"RMSE": "RMSE (kg)", "MAE": "MAE (kg)", "MBE": "MBE (kg)"}
RELATIVE_MBE = "MBE (% of class mean AGB)"
EPSILON = "ε (kg)"

# --- size classes (lower bound included, upper bound excluded) -----------------------------------------
INF = float("inf")
AGB_CLASSES = ([0, 10, 100, 1_000, 10_000, INF], ["<10", "10–100", "100–1,000", "1,000–10,000", "≥10,000"])
DBH_CLASSES = ([0, 5, 10, 20, 30, 40, 60, 100, INF], ["<5", "5–10", "10–20", "20–30", "30–40", "40–60", "60–100", "≥100"])
H_CLASSES = ([0, 5, 10, 15, 20, 30, 40, INF], ["<5", "5–10", "10–15", "15–20", "20–30", "30–40", "≥40"])


def dataset_label(key: str) -> str:
    return DATASETS.get(key, {}).get("label", key)


def variant_label(key: str) -> str:
    return VARIANTS.get(key, key)


def latex(text: str) -> str:
    """The same label for a LaTeX table (Greek letters and dashes in LaTeX notation)."""
    return (text.replace("δ", "$\\delta$").replace("ε", "$\\epsilon$").replace("α", "$\\alpha$")
            .replace("–", "--").replace("≥", "$\\geq$").replace("<", "$<$").replace("%", "\\%"))
