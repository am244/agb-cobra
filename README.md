# agb-cobra

COBRA and δ-COBRA ensembles of conventional allometric model forms and tree-based learners for
predicting individual-tree above-ground biomass (AGB). Code for

> Magal A., Disney M., Guedj B. *Improved forest biomass estimation via out-of-domain allometric
> generalisation* (Environmental Data Science, under revision; manuscript EDS-2026-0069).

The package is one clean, modular pipeline from the public source databases to the results
tables. Every stochastic step is seeded, so a run can be repeated exactly.

## Quick start

```bash
conda env create -f environment.yml && conda activate agb-cobra     # or: pip install -e ".[report,dev]"
agb-data status                                # what data is on disk, what is missing and where to get it
agb-data build                                 # sources -> data/Compiled/harvest.csv and expanded.csv
agb-run configs/smoke_test.yaml --folds 0      # two-minute end-to-end check
agb-run configs/paper_harvest.yaml             # Experiments 1, 2 and 3.1
agb-run configs/paper_expanded.yaml            # Experiment 3.2
agb-report results/paper_harvest results/paper_expanded    # every table and figure of the paper
```

## Data

The data are not redistributed: each source has its own terms. `agb-data status` lists every
source the paper uses, says whether its files are in the data folder (`./data`, or the folder in
the environment variable `AGB_DATA_DIR`), and for anything missing prints the page to download it
from and the exact path where the file is expected:

| source | used for |
|---|---|
| BAAD (Falster et al. 2015) | trees |
| Chave et al. (2014) | trees |
| Legacy Tree Data (Radtke et al. 2015) | trees |
| Schepaschenko et al. (2017) | trees |
| Tallo (Jucker et al. 2022) | size thresholds and outlier flags |
| WorldClim 2.1 bioclimatic variables | climate features |
| WWF terrestrial ecoregions (Olson et al. 2001) | ecoregion and biome |
| Global Wood Density database (R package BIOMASS) | wood density infill |
| Google Maps Elevation API, or a saved lookup table | altitude |

`agb-data build` then compiles and cleans them (Section 3.1 and Supplement S1 of the paper) into
the two modelling datasets, `harvest` and `expanded`. It needs the `compile` extras
(`pip install -e ".[compile]"`). Two steps depend on outside services: elevation (a Google API key
is needed the first time; the values are then saved in `elevation_lookup.csv` and reused) and the
NCBI taxonomy (downloaded on first use; it is updated over time, so taxon names can differ
slightly from the paper's snapshot).

The data folder is ignored by git: nothing from it can be committed. If you already have the
compiled CSVs elsewhere, point `AGB_DATA_ROOT` at their folder and skip the build.

## Running the experiments

`agb-run <config>` runs every experiment in the config and writes to `results/<config name>/`:
`fold_metrics.csv`, `hyperparameters.csv`, `tuning.csv`, test predictions, and `results.ipynb`,
a notebook with every table and figure (also saved under `paper/`).

**Interruptions.** A run can be stopped at any time (closed laptop, crash, Ctrl-C). Run the same
command again and it continues from the last finished piece: fitted machines' predictions, every
scored (epsilon, alpha) pair and every finished repeat are saved as they are produced, in
`results/<config name>/checkpoints/`. Results are identical to an uninterrupted run. `--fresh`
discards the checkpoints. Checkpoints made with different settings, data or code are refused.
On macOS, `caffeinate -i agb-run ...` keeps the machine awake while it runs.

**The hyperparameter search** is the same for every experiment and repeat and is defined once, in
`src/agb_cobra/config.py`: epsilon candidates are quantiles of the machines' prediction
differences on D_l followed by a finer pass around the best one; alpha candidates are
1/M, 2/M, 1/2, 5/6 and 1 (the proportion of the machines that must agree). The machines are
fitted on D_k, 20% of the training data, in every experiment. A config file only names the
dataset, the seed and, per experiment, the machines and whether epsilon is dynamic.

## Layout

```
agb-cobra/
  configs/            paper_harvest.yaml, paper_expanded.yaml, smoke_test.yaml
  src/agb_cobra/
    config.py         every constant: the seed, the search candidates, split sizes, names
    data/sources.py   where each source comes from; what is on disk
    data/compile.py   combine the sources; add climate, ecoregion, elevation
    data/preprocess.py  cleaning (Supplement S1); harvest / expanded datasets
    data/splits.py    outer 81/9/10 stratified splits; D_k / D_l split
    features.py       FeatureImputer (fitted on the training set, no AGB); encoder of each tree-based machine
    machines.py       7 allometric forms + 5 tree-based learners
    cobra.py          ExtendedCobra(pycobra.cobra.Cobra): ">= alpha" rule, delta-COBRA
    epsilon_search.py the common epsilon search
    experiment.py     fit machines once per repeat, tune each variant, refit, test
    checkpoint.py     saving finished pieces so a run can continue after an interruption
    report.py         tables and figures; builds the results notebook
    evaluation.py     RMSE, MAE, MBE (predicted - observed)
    bma.py            Bayesian model averaging with EM (baseline), ported from the R code of Picard et al. (2025)
    cost.py           hardware and library versions for the cost report
    cli.py            agb-data, agb-run, agb-report, agb-tables, agb-make-splits
  tests/
```

**Verified versions.** Python 3.9.23, numpy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, scipy 1.13.1,
lightgbm 4.5.0, pycobra 0.2.4, on macOS (Apple silicon).

## Protocol in one paragraph

Each of three outer repeats draws a stratified 10% test set and a stratified 10% validation set
from the rest (30 AGB quantile bins, seed 21). A label-free imputer is fitted on the training set
and applied to every partition. The machines are fitted on D_k (20% of the training set, the same
in every experiment), predict D_l (the rest of the training set), and the (epsilon, alpha)
candidates are scored on the validation set by MAE. With the best combination, the machines are refitted on
train + validation (D_k / D_l split again), and COBRA and each machine predict the test set. The
COBRA variants (conventional machines only; all machines; δ-COBRA) aggregate the same fitted
machines within a repeat.

## Design choices that matter

**COBRA class.** `ExtendedCobra` inherits `pycobra.cobra.Cobra` and is used for all experiments.
It overrides `pred` so that a point of D_l is kept when *at least* alpha machines agree within
epsilon, as in Biau et al. (2016, eq. 2.1); pycobra 0.2.4 tests for *exactly* alpha machines,
which matches the published rule only when alpha equals the number of machines. `dynamic=True`
gives δ-COBRA (epsilon is widened for a test tree until at least one D_l point is kept).

**Imputation.** `FeatureImputer` is fitted on the training set without the response and applied
unchanged to D_k, D_l, validation and test: taxonomic names are lower-cased and stripped, missing
higher taxa are filled from the training trees of the same species, a missing species is given
the most frequent training species, a missing growing condition the most frequent training value.
Each row is transformed on its own, so a prediction never depends on the batch it is in.

**Encoders.** Target encoding uses the response, so it lives inside each tree-based machine's own
pipeline and is fitted on D_k only. Every machine gets a new encoder object and every fit works on
a clone; nothing fitted in one repeat can be changed by a later fit.

**Power laws.** PL-DBH and PL-H (AGB = a·DBH^b, AGB = a·H^b) are fitted by non-linear least
squares on untransformed AGB (`PowerLawRegressor`, scipy `curve_fit`, started from the log-log
fit). The other five allometric forms are ordinary least squares on the log scale.

**Randomness.** Every tree-based learner, every target encoder and every split receives an
explicit `random_state` (21 by default, `random_state` in the config), and `set_global_seed` also
seeds Python's and numpy's global generators at the start of a run. Results do not depend on what
was executed before.

**MBE.** Mean bias error is mean(predicted − observed); positive values are over-estimates.

**One search.** `agb_cobra.epsilon_search` derives the epsilon candidates from the machines'
predictions on D_l (quantiles of their pairwise differences), so the search needs no knowledge of
the scale of the validation or test trees and is identical for every experiment.

## Baseline and cost

**Bayesian model averaging** (`bma.py`). Every run also combines the same machines, on the same D_l,
by Bayesian model averaging using Expectation-Maximization (Picard et al. 2012, 2025). The EM loop
is a port of the R code published with the 2025 paper; the likelihood is the normal density of
the 2012 paper, on log-transformed biomass, because biomass is continuous. BMA rows appear in the
results table and the weights in `bma_weights.csv`.

**Cost.** `cost.csv` gives, for every machine, BMA and each COBRA variant, the seconds to fit and
to predict the test set; `environment.json` records the hardware and library versions. With
`pip install codecarbon`, energy use and CO2-equivalent are written to `emissions.csv`.

## Relation to the original code

The notebooks and modules used for the submitted manuscript are not part of this repository.
Compared with them, this pipeline uses the published ">= alpha" consensus rule in every
experiment, fits PL-DBH and PL-H as power laws, imputes consistently on training and test data,
gives every machine its own encoder, seeds every estimator, and reports MBE as predicted minus
observed.

## Licence

MIT. pycobra (MIT) is a dependency; Biau et al. (2016) is the method reference.
