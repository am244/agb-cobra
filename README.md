# agb-cobra

Code for the paper

> Magal A., Disney M., Guedj B. *Aggregating Allometric and Machine Learning Models for Forest
> Biomass Estimation under Distribution Shift.*

It predicts the above-ground biomass (AGB) of individual trees with COBRA and δ-COBRA ensembles of
conventional allometric models and machine learning models, and compares them with a Bayesian model
averaging (BMA) baseline. The methods are described in the paper.

## Installation

```bash
conda env create -f environment.yml
conda activate agb-cobra
```

or, in an existing Python 3.9+ environment, `pip install -e .`

## Data

The data are not distributed with this repository. They are obtained from the original sources:

| Source | Used for |
|---|---|
| BAAD (Falster et al. 2015) | trees |
| Chave et al. (2014) | trees |
| Legacy Tree Data (Radtke et al. 2015) | trees |
| Schepaschenko et al. (2017) | trees |
| WorldClim 2.1 bioclimatic variables | climate features |
| WWF terrestrial ecoregions (Olson et al. 2001) | ecoregion and biome |
| Global Wood Density Database | wood density |
| Google Maps Elevation API | altitude |

```bash
agb-data status     # lists each source, whether it is on disk, where to download it and where to put it
agb-data build      # compiles and cleans the sources into the two datasets below
```

| Dataset | File | What it is |
|---|---|---|
| Destructive harvest dataset | `data/Compiled/destructive_harvest.csv` | Trees that were felled and weighed, without the studies of very large trees |
| Extended dataset | `data/Compiled/extended.csv` | The destructive harvest dataset plus the studies of very large trees |

The data folder is `./data`, or the folder named in the environment variable `AGB_DATA_DIR`.
`agb-data build` needs `pip install -e ".[compile]"` and a Google Maps API key for the elevation
lookup, and downloads the NCBI taxonomy on first use.

The datasets used in the paper were compiled in 2024. The taxonomy step relies on online
databases that may have changed since; `agb-data build` flags any issues that need to be
addressed.

## Running the experiments

```bash
agb-run configs/smoke_test.yaml --folds 0           # short end-to-end check
agb-run configs/paper_destructive_harvest.yaml      # destructive harvest dataset, random folds
agb-run configs/paper_extended.yaml                 # extended dataset, random folds
agb-run configs/paper_destructive_harvest.yaml --held-out site     # or: ecoregion, biome, database
```

| Method | Underlying models |
|---|---|
| COBRA-conventional | 7 conventional allometric models |
| COBRA-combined | all 13 (7 conventional allometric, 6 machine learning) |
| δ-COBRA | all 13 |
| BMA (baseline) | all 13 |

Each paper config runs ten seeds (21 to 30) and writes each to
`results/<config name>/seed_<seed>/`: metrics per fold, selected hyperparameters, test predictions,
BMA weights and computation times. When the seeds are done, the significance tests between every
pair of methods are written to `results/<config name>/significance_tests.csv`.

BMA corrects its back-transformation from the log scale to kg. Set `bma_correction: false` in the
config to turn the correction off.

Options of `agb-run`:

- `--seeds 21 22` runs only some of the seeds.
- `--held-out site` (or `ecoregion`, `biome`, `database`) holds whole groups out of training.
  Results are written to `results/<config name>_held_out_<level>/`.
- `--parallel-folds N` runs N folds at the same time, with identical results.
- An interrupted run continues from where it stopped when the same command is run again;
  `--fresh` starts from the beginning.

`agb-test results/<config name>` recomputes the significance tests from finished runs.

## Repository layout

```
configs/                  experiment definitions
src/agb_cobra/
  config.py               constants: seeds, search candidates, split sizes
  data/                   sources, compilation, cleaning, splits
  data_preprocessing.py   imputation and encoding
  machines.py             the underlying models
  cobra.py                COBRA and δ-COBRA
  epsilon_search.py       candidate values of ε
  bma_baseline.py         Bayesian model averaging baseline
  experiment.py           fitting, tuning and testing
  checkpoint.py           saving and resuming runs
  evaluation.py           metrics
  significance.py         significance tests between methods over all seeds
  labels.py               display names of datasets, methods and variables
  cli.py                  command-line entry points
tests/
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tested with Python 3.9, numpy 1.26, pandas 2.2, scikit-learn 1.5, scipy 1.13, lightgbm 4.5 and
pycobra 0.2.4.

## Citation and licence

See `CITATION.cff` and `LICENSE`.

## References

- Biau G., Fischer A., Guedj B., Malley J. D. (2016). COBRA: a combined regression strategy. *Journal of Multivariate Analysis* 146, 18–28.
- Guedj B., Srinivasa Desikan B. (2018). Pycobra: a Python toolbox for ensemble learning and visualisation. *Journal of Machine Learning Research* 18(190), 1–5.
- Nadeau C., Bengio Y. (2003). Inference for the generalization error. *Machine Learning* 52, 239–281.
- Picard N., Besic N., Meliho M., Sainte-Marie J., Mortier F., Legay M. (2025). Bayesian model averaging of climate-dependent forest models using Expectation–Maximization. *Ecological Modelling* 510, 111355.
- Picard N., Henry M., Mortier F., Trotta C., Saint-André L. (2012). Using Bayesian model averaging to predict tree aboveground biomass in tropical moist forests. *Forest Science* 58(1), 15–23.
