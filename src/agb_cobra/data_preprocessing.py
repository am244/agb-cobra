"""Imputation and feature transformers.

Two stages, kept separate because one uses the response and the other does not:

``FeatureImputer`` (label-free)
    Fitted once per fold on the whole training set D_t (it never sees AGB), then applied
    unchanged to D_k, D_l, the validation set and the test set. It
      1. lower-cases and strips the taxonomic names, so that "Pinus" and "pinus" are one genus;
      2. fills a missing family / genus / class from the training trees of the same species;
      3. fills a missing species with the most frequent training species (and its taxa);
      4. fills a missing growing condition with the most frequent training value.
    Everything it uses is learned in ``fit``; ``transform`` treats each row on its own, so the
    result for a tree does not depend on which other trees are transformed with it.

``make_ml_preprocessor`` (uses the response, through target encoding)
    The encoding in front of each tree-based machine. A new, independent instance is created for
    every machine and fitted on D_k only, inside that machine's pipeline.

Small transformers used by the preprocessor: ``MtoCMConverter``, ``LLAtoECEFTransformer``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

from .config import COORD_COLS, METADATA_COLS, RANDOM_SEED, TAXON_COLS

HIGHER_TAXA = ["family", "genus", "taxon_class"]
EPSG_WGS84_3D = 4979     # latitude, longitude, ellipsoidal height
EPSG_ECEF = 4978         # Earth-centred, Earth-fixed x, y, z


def normalise_taxon_names(X: pd.DataFrame) -> pd.DataFrame:
    """Lower-case and strip the taxonomic columns; missing values stay missing."""
    X = X.copy()
    for col in TAXON_COLS:
        if col in X.columns:
            X[col] = X[col].astype(object)
            present = X[col].notna()
            X.loc[present, col] = X.loc[present, col].astype(str).str.strip().str.lower()
    return X


class FeatureImputer(BaseEstimator, TransformerMixin):
    """Label-free imputation of the taxonomic columns and the growing condition (see module docstring).

    Fitted attributes
    -----------------
    species_taxa_ : DataFrame indexed by species with the family, genus and class seen in training
    modal_species_ : the most frequent training species
    modal_taxa_ : family, genus and class of ``modal_species_``
    modal_growing_condition_ : the most frequent training growing condition
    """

    def fit(self, X: pd.DataFrame, y=None):
        X = normalise_taxon_names(X)
        known = X.dropna(subset=["species"])
        # one row per species: the first non-missing value of each higher taxon
        self.species_taxa_ = known.groupby("species", sort=True)[HIGHER_TAXA].first()
        self.modal_species_ = known["species"].mode().iloc[0]
        self.modal_taxa_ = self.species_taxa_.loc[self.modal_species_]
        self.modal_growing_condition_ = X["growing_condition"].mode().iloc[0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = normalise_taxon_names(X)
        for col in HIGHER_TAXA:                                    # same species -> same higher taxa
            X[col] = X[col].where(X[col].notna(), X["species"].map(self.species_taxa_[col]))
        X["species"] = X["species"].where(X["species"].notna(), self.modal_species_)
        for col in HIGHER_TAXA:
            X[col] = X[col].where(X[col].notna(), self.modal_taxa_[col])
        X["growing_condition"] = X["growing_condition"].where(X["growing_condition"].notna(), self.modal_growing_condition_)
        return X


class MtoCMConverter(BaseEstimator, TransformerMixin):
    """Convert the height_m column from metres to centimetres (kept under the same name)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["height_m"] = X["height_m"] * 100
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(["height_m"], dtype=object)


class LLAtoECEFTransformer(BaseEstimator, TransformerMixin):
    """WGS84 latitude, longitude, altitude -> ECEF x, y, z (metres), EPSG:4979 -> EPSG:4978."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        transformer = Transformer.from_crs(CRS.from_epsg(EPSG_WGS84_3D), CRS.from_epsg(EPSG_ECEF), always_xy=True)
        x, y, z = transformer.transform(
            X["longitude"].to_numpy(float), X["latitude"].to_numpy(float), X["altitude_masl"].to_numpy(float)
        )
        return pd.DataFrame({"ecef_x": x, "ecef_y": y, "ecef_z": z}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(["ecef_x", "ecef_y", "ecef_z"], dtype=object)


def make_ml_preprocessor(random_state: int = RANDOM_SEED) -> ColumnTransformer:
    """A new, unfitted encoder for one tree-based machine (expects imputed input).

    growing_condition, taxon_class, BIOME : one-hot
    species, family, genus, ECO_NAME : target encoding (5-fold cross fitting, seeded)
    height_m                         : metres -> centimetres
    latitude, longitude, altitude    : ECEF x, y, z
    study_reference, database, location : dropped (never model inputs)
    everything else (DBH_cm, wood_density, bio_1..bio_19, _missing_* flags) : passed through
    """
    return ColumnTransformer(
        transformers=[
            ("drop_metadata", "drop", METADATA_COLS),
            ("growing_condition", OneHotEncoder(handle_unknown="ignore"), ["growing_condition"]),
            ("taxa", TargetEncoder(random_state=random_state), ["species", "family", "genus"]),
            ("taxon_class", OneHotEncoder(handle_unknown="ignore"), ["taxon_class"]),
            ("biome", OneHotEncoder(handle_unknown="ignore"), ["BIOME"]),
            ("ecoregion", TargetEncoder(random_state=random_state), ["ECO_NAME"]),
            ("height_cm", MtoCMConverter(), ["height_m"]),
            ("ecef", LLAtoECEFTransformer(), COORD_COLS),
        ],
        remainder="passthrough",
    )
