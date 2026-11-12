# agb-cobra

COBRA and δ-COBRA ensembles of allometric models and tree-based learners for predicting the
above-ground biomass (AGB) of individual trees. This repository contains the code for

> Magal A., Disney M., Guedj B. *Improved forest biomass estimation via out-of-domain allometric
> generalisation.*

## Installation

```bash
conda env create -f environment.yml
conda activate agb-cobra
```

or, in an existing Python 3.9+ environment, `pip install -e ".[report]"`.

## Data

The data are not distributed with this repository. They are obtained from the original sources:

| Source | Used for |
|---|---|
| BAAD (Falster et al. 2015) | trees |
| Chave et al. (2014) | trees |
| Legacy Tree Data (Radtke et al. 2015) | trees |
| Schepaschenko et al. (2017) | trees |
| Tallo (Jucker et al. 2022) | size thresholds and outlier flags |
| WorldClim 2.1 bioclimatic variables | climate features |
| WWF terrestrial ecoregions (Olson et al. 2001) | ecoregion and biome |
| Global Wood Density Database | wood density |
| Google Maps Elevation API | altitude |

The sources are compiled into two datasets. Their short names are used in file names, configs and
on the command line:

| Short name | Name in the paper | What it is |
|---|---|---|
| `harvest` | Destructive harvest dataset | Trees that were felled and weighed, compiled from the four source databases and cleaned. It excludes the studies of very large trees. Used in Experiments 1, 2 and 3.1. |
| `expanded` | Expanded dataset | The destructive harvest dataset plus the studies of very large trees. Used in Experiment 3.2. |

```bash
agb-data status     # lists each source, whether it is on disk, where to download it and where to put it
agb-data build      # compiles and cleans the sources into data/Compiled/harvest.csv and expanded.csv
```

The data folder is `./data`, or the folder named in the environment variable `AGB_DATA_DIR`.
`agb-data build` needs the extra dependencies in `pip install -e ".[compile]"`, a Google Maps API
key for the elevation lookup (first build only; the values are then cached), and downloads the
NCBI taxonomy on first use.

## Usage

```bash
agb-run configs/smoke_test.yaml --folds 0     # short end-to-end check
agb-run configs/paper_harvest.yaml            # Experiments 1, 2 and 3.1 (destructive harvest dataset)
agb-run configs/paper_expanded.yaml           # Experiment 3.2 (expanded dataset)
agb-report results/paper_harvest results/paper_expanded
```

`agb-run` writes to `results/<config name>/`: metrics per repeat, selected hyperparameters, test
predictions, the weights of the Bayesian model averaging baseline, fitting and prediction times,
and `results.ipynb`, a notebook with the tables and figures of the paper. `agb-report` rebuilds
the notebook for one or more results folders.

| Experiment | Method | Underlying models | Dataset |
|---|---|---|---|
| 1 | COBRA-conventional | 7 conventional allometric models | destructive harvest |
| 2 | COBRA-combined | all 12 (7 allometric, 5 tree-based) | destructive harvest |
| 3.1 | δ-COBRA | all 12 | destructive harvest |
| 3.2 | δ-COBRA | all 12 | expanded |

Abbreviations used in every table and figure: AGB (above-ground biomass, kg), DBH (diameter at
breast height, cm), H (tree height, m), RMSE, MAE, MBE (mean bias error, predicted minus
observed) and BMA (Bayesian model averaging). They are defined once, in `labels.py`.

A run can be interrupted; the same command continues from where it stopped. `--fresh` starts
again from the beginning.

`--parallel-folds N` runs N repeats (or folds of a grouped run) at the same time, each in its own
process. The results are identical to running them one after another.

### Grouped splits

```bash
agb-run configs/paper_harvest.yaml --held-out site     # or: ecoregion, biome, database
```

Whole groups are held out of training instead of a random test set. A site is the set of trees
whose latitude and longitude are equal after rounding to 0.1 degree. Sites and ecoregions are
held out in ten grouped folds; each biome and each database is held out in turn. The validation
set is also made of whole groups: remaining groups are taken in a seeded random order until they
hold at least 10% of the remaining trees. Results are written to
`results/<config name>_held_out_<level>/`; pass them to `agb-report` together with the random-split
results to obtain the comparison table.

## Method

Three repeats each draw a stratified 10% test set and a stratified 10% validation set from the
remainder. In each repeat the models are fitted on D_k (20% of the training set) and predict D_l
(the rest of the training set). The COBRA hyperparameters, ε and α, are chosen on the validation
set by mean absolute error; the models are then refitted on the training and validation data and
evaluated on the test set.

- **Models.** Seven allometric forms and five tree-based learners (`machines.py`).
- **Aggregation.** `ExtendedCobra` (`cobra.py`) extends `pycobra.cobra.Cobra`. A point of D_l is
  kept when at least a proportion α of the models agree within ε (Biau et al. 2016). With
  `dynamic=True` (δ-COBRA), ε is widened for a test tree until at least one point is kept.
- **Hyperparameter search.** Defined once in `config.py` and used in every experiment. Candidate
  values of ε are quantiles of the differences between model predictions on D_l, followed by a
  finer pass around the best candidate; candidate values of α are 1/M, 2/M, 1/2, 5/6 and 1.
- **Pre-processing.** Missing categorical values are imputed from the training set without using
  AGB. Target encoders are fitted on D_k, inside each tree-based model's pipeline (`features.py`).
- **Baseline.** Bayesian model averaging with expectation-maximisation (Picard et al. 2012, 2025)
  over the same models (`bma.py`).
- **Metrics.** RMSE, MAE and mean bias error (predicted minus observed), in kg.
- **Reproducibility.** One seed (`random_state` in the config, 21 by default) is passed to every
  model, encoder and split.

## Repository layout

```
configs/              experiment definitions
src/agb_cobra/
  config.py           constants: seed, search candidates, split sizes
  data/               sources, compilation, cleaning, splits
  features.py         imputation and encoding
  machines.py         the underlying models
  cobra.py            COBRA and δ-COBRA
  epsilon_search.py   candidate values of ε
  bma.py              Bayesian model averaging baseline
  experiment.py       fitting, tuning and testing
  checkpoint.py       saving and resuming runs
  evaluation.py       metrics
  report.py           tables, figures and the results notebook
  labels.py           names of datasets, methods and variables; axis labels
  style.py            the visual style shared by all figures
  cli.py              command-line entry points
tests/
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tested with Python 3.9, numpy 1.26, pandas 2.2, scikit-learn 1.5, scipy 1.13, lightgbm 4.5 and
pycobra 0.2.4.

## Citation

See `CITATION.cff`.

## Licence

See `LICENSE`.

## References

- Biau G., Fischer A., Guedj B., Malley J. D. (2016). COBRA: a combined regression strategy. *Journal of Multivariate Analysis* 146, 18–28.
- Guedj B., Srinivasa Desikan B. (2018). Pycobra: a Python toolbox for ensemble learning and visualisation. *Journal of Machine Learning Research* 18(190), 1–5.
- Picard N., Besic N., Meliho M., Sainte-Marie J., Mortier F., Legay M. (2025). Bayesian model averaging of climate-dependent forest models using Expectation–Maximization. *Ecological Modelling* 510, 111355.
- Picard N., Henry M., Mortier F., Trotta C., Saint-André L. (2012). Using Bayesian model averaging to predict tree aboveground biomass in tropical moist forests. *Forest Science* 58(1), 15–23.
