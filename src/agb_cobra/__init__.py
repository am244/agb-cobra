"""agb-cobra: COBRA and delta-COBRA ensembles for individual-tree above-ground biomass.

Modules
-------
config           constants (column names, machine names, split sizes) and the global seed
data.compile     combine the raw source databases into one table (optional extras)
data.preprocess  cleaning, duplicate removal, size filter, taxonomy, wood density
data.splits      outer train / validation / test splits and the D_k / D_l split
data_preprocessing  label-free imputation (FeatureImputer) and the encoder of the machine learning models
machines         the seven allometric model forms, five tree-based learners and a multi-layer perceptron
cobra            ExtendedCobra: pycobra's COBRA with the published ">= alpha" rule and delta-COBRA
experiment       nested validation with machines shared across COBRA variants
epsilon_search   the common epsilon search (quantiles of prediction differences on D_l)
checkpoint       saving finished pieces so an interrupted run continues
labels           names of datasets, methods and variables, and axis labels, defined once
data.sources     where each source dataset comes from and what is on disk
evaluation       RMSE, MAE, MBE, per-fold tables and LaTeX export
bma_baseline     Bayesian model averaging baseline (Picard et al. 2012, 2025)
cost             description of the computer and software a run was made on
"""

__version__ = "0.3.0"
