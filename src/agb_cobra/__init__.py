"""agb-cobra: COBRA and delta-COBRA ensembles for individual-tree above-ground biomass.

Modules
-------
config           constants (column names, machine names, split sizes) and the global seed
data.compile     combine the raw source databases into one table (optional extras)
data.preprocess  cleaning, duplicate removal, size filter, taxonomy, wood density
data.splits      outer train / validation / test splits and the D_k / D_l split
features         label-free imputation (FeatureImputer) and the encoder of the tree-based machines
machines         the seven allometric model forms and five tree-based learners
cobra            ExtendedCobra: pycobra's COBRA with the published ">= alpha" rule and delta-COBRA
experiment       nested validation with machines shared across COBRA variants
epsilon_search   the common epsilon search (quantiles of prediction differences on D_l)
checkpoint       saving finished pieces so an interrupted run continues
report           every table and figure of the paper from a results folder; builds the results notebook
labels           names of datasets, methods and variables, and axis labels, defined once
style            the visual style shared by all figures
data.sources     where each source dataset comes from and what is on disk
evaluation       RMSE, MAE, MBE, per-fold tables and LaTeX export
bma              Bayesian model averaging baseline (Picard et al. 2012)
cost             computational-cost recorder
"""

__version__ = "0.3.0"
