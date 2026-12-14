"""The names and labels used in every table and figure, defined once.

Tables use the paper's abbreviations. Figures spell every quantity out on its axis (the ``AXIS_``
labels below), so that a figure can be read without the text; the two forms are never mixed
within tables or within figures. Model names are written as in the paper's tables. All wording in
a figure is kept to the name of the quantity and its unit, or the name of a model as in the paper;
anything else (which value was selected, how a percentage is defined) belongs in the caption. It
is in Title Case, like the paper's section headings: ``title_case`` below is applied to
text that is built while drawing.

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
    "destructive_harvest": {
        "label": "Destructive harvest dataset",
        "description": "Trees that were felled and weighed, compiled from the four source databases and cleaned. "
                       "It excludes the studies of very large trees.",
    },
    "extended": {
        "label": "Extended dataset",
        "description": "The destructive harvest dataset plus the studies of very large trees.",
    },
}

# --- source databases (values of the `database` column) -------------------------------------------
# Each database is named by its reference, written as the journal prints citations (Table 1 of the paper),
# so that a figure legend never carries a dataset title in place of a reference.
DATABASES = {
    "baad": "Falster et al (2015)",
    "chave_df": "Chave et al (2014)",
    "FIA_df": "Radtke et al (2015)",
    "sch_df": "Schepaschenko et al (2017)",
}

# --- methods ------------------------------------------------------------------------------------
VARIANTS = {
    "cobra_conventional": "COBRA-conventional",
    "cobra_combined": "COBRA-combined",
    "delta_cobra": "δ-COBRA",
}
BMA = {"cobra_conventional": "BMA (conventional models)", "cobra_combined": "BMA (all models)"}
BMA_DEFAULT = "BMA (all models)"
GROUPS = {
    "conventional": "Conventional allometric models",
    "ml": "Machine learning models",
    "bma": "Bayesian model averaging (BMA)",
    "cobra": "COBRA variants",
}
SPLITS = {None: "Random folds", "site": "Sites held out", "ecoregion": "Ecoregions held out",
          "biome": "Biomes held out", "database": "Source databases held out"}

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

# the same quantities spelled out, for the axes and panel titles of figures
AXIS_AGB = "Above-ground Biomass (kg)"
AXIS_DBH = "Diameter at Breast Height (cm)"
AXIS_H = "Height (m)"
AXIS_OBSERVED_AGB = "Observed Above-ground Biomass (kg)"
AXIS_PREDICTED_AGB = "Predicted Above-ground Biomass (kg)"
AXIS_OBSERVED_AGB_CLASS = "Observed Above-ground Biomass Class (kg)"
AXIS_METRICS = {"RMSE": "Root Mean Squared Error (kg)", "MAE": "Mean Absolute Error (kg)", "MBE": "Mean Bias Error (kg)"}
AXIS_RELATIVE_MBE = "Mean Bias Error (%)"
AXIS_N_TREES = "Number of Trees"
AXIS_LONGITUDE, AXIS_LATITUDE = "Longitude (°)", "Latitude (°)"
AXIS_NEIGHBOURS = "Median Number of Trees Kept"
AXIS_NO_NEIGHBOUR = "Trees with None Kept (%)"
AXIS_MEDIAN_RESIDUAL = "Median Residual (kg)"
AXIS_BMA_WEIGHT = "BMA Weight"
AXIS_SIZE = {"DBH_cm": AXIS_DBH, "height_m": AXIS_H, "AGB_kg": AXIS_AGB}

# --- size classes (lower bound included, upper bound excluded) -----------------------------------------
INF = float("inf")
AGB_CLASSES = ([0, 10, 100, 1_000, 10_000, INF], ["<10", "10–100", "100–1,000", "1,000–10,000", "≥10,000"])
DBH_CLASSES = ([0, 5, 10, 20, 30, 40, 60, 100, INF], ["<5", "5–10", "10–20", "20–30", "30–40", "40–60", "60–100", "≥100"])
H_CLASSES = ([0, 5, 10, 15, 20, 30, 40, INF], ["<5", "5–10", "10–15", "15–20", "20–30", "30–40", "≥40"])


SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "per", "the", "to", "with"}
AS_WRITTEN = {"kg", "cm", "m", "et", "al.", "al", "ground"}       # units and "et al." keep their case (the journal prints "et al" without a full stop); "Above-ground" as in the paper


def title_case(text: str) -> str:
    """Title Case, as in the paper's section headings.

    Every word starts with a capital, except short joining words after the first word. Units,
    symbols, numbers and words that already contain a capital (COBRA, BMA, GBDT) are left as they are.
    """
    import re

    from .config import DISPLAY_NAMES
    model_names = set(DISPLAY_NAMES.values())

    def part(w, first):
        if w in AS_WRITTEN or any(c.isupper() for c in w) or (w in SMALL_WORDS and not first):
            return w
        return w[0].upper() + w[1:]

    def word(match):
        w = match.group(0)
        if w in model_names or any(sum(c.isupper() for c in piece) >= 2 for piece in w.split("-")):
            return w                               # a model name, written as in the paper's tables (Multiple-log-all, PL-DBH)
        return "-".join(part(piece, match.start() == 0 or i > 0) for i, piece in enumerate(w.split("-")))

    parts = re.split(r"(\$[^$]*\$)", text)                      # leave mathematics untouched
    return "".join(p if p.startswith("$") else re.sub(r"[A-Za-z][A-Za-z.']*(?:-[A-Za-z][A-Za-z.']*)*", word, p) for p in parts)


def dataset_label(key: str) -> str:
    return DATASETS.get(key, {}).get("label", key)


def variant_label(key: str) -> str:
    return VARIANTS.get(key, key)


def latex(text: str) -> str:
    """The same label for a LaTeX table (Greek letters and dashes in LaTeX notation)."""
    return (text.replace("δ", "$\\delta$").replace("ε", "$\\epsilon$").replace("α", "$\\alpha$")
            .replace("–", "--").replace("≥", "$\\geq$").replace("<", "$<$").replace("%", "\\%"))
