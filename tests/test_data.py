"""Tests that need the compiled CSVs (marked slow; needs the data folder)."""
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow


def _have_data():
    try:
        from agb_cobra.data.io import data_root

        return data_root().exists()
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _have_data(), reason="compiled CSVs not available (run agb-data status)")
def test_outer_splits_sizes_and_reproducibility():
    from agb_cobra.data import load_dataset, make_outer_splits

    _, y = load_dataset("destructive_harvest")
    assert len(y) == 26815
    splits, again = make_outer_splits(y), make_outer_splits(y)
    assert len(splits) == 10
    for (tr, va, te), (tr2, va2, te2) in zip(splits, again):
        assert len(te) in (2681, 2682) and len(va) == 2414 and len(tr) + len(va) + len(te) == 26815
        assert np.array_equal(tr, tr2) and np.array_equal(va, va2) and np.array_equal(te, te2)
    tested = np.concatenate([te for _, _, te in splits])          # 10-fold: every tree is tested exactly once
    assert len(tested) == 26815 and len(np.unique(tested)) == 26815


@pytest.mark.skipif(not _have_data(), reason="compiled CSVs not available (run agb-data status)")
def test_imputer_merges_capitalisation_on_the_real_data():
    from agb_cobra.data import load_dataset
    from agb_cobra.data_preprocessing import FeatureImputer

    X, _ = load_dataset("destructive_harvest")
    out = FeatureImputer().fit(X).transform(X)
    for col in ["species", "family", "genus", "taxon_class"]:
        assert not out[col].isna().any()
        assert (out[col] == out[col].str.lower()).all()
    assert out["family"].nunique() <= X["family"].nunique()


@pytest.mark.skipif(not _have_data(), reason="compiled CSVs not available (run agb-data status)")
def test_no_study_is_in_two_databases():
    from agb_cobra.config import STUDIES_ALSO_IN_BAAD
    from agb_cobra.data import load_compiled

    df = load_compiled("extended")
    present = set(zip(df["database"], df["study_reference"]))
    assert not present & set(STUDIES_ALSO_IN_BAAD)


def test_wood_density_is_in_one_unit():
    """BAAD's wood density (kg per cubic metre) is converted to g per cubic cm; other rows and repeated calls are untouched."""
    from agb_cobra.data.preprocess import wood_density_in_g_per_cm3

    df = pd.DataFrame({"database": ["baad", "baad", "baad", "chave_df", "FIA_df"], "wood_density": [450.0, 0.45, np.nan, 0.61, 0.918]})
    once = wood_density_in_g_per_cm3(df)
    assert once["wood_density"].round(6).tolist()[:2] == [0.45, 0.45] and np.isnan(once["wood_density"][2])
    assert once["wood_density"].tolist()[3:] == [0.61, 0.918]
    pd.testing.assert_frame_equal(wood_density_in_g_per_cm3(once), once)
    assert df["wood_density"][0] == 450.0                     # the input is not modified


def test_wood_density_fill_in_uses_species_then_genus_then_overall_mean():
    from agb_cobra.data.preprocess import impute_wood_density

    reference = pd.DataFrame({"genus": ["Pinus", "Pinus", "Pinus", "Betula"], "species": ["sylvestris", "sylvestris", "taeda", "pendula"],
                              "wd": [0.40, 0.44, 0.50, 0.60]})
    trees = pd.DataFrame({
        "species": ["pinus sylvestris", "Pinus Sylvestris ", "pinus spp", "betula nana", "quercus robur", None, "pinus taeda", "pinus taeda"],
        "genus": ["pinus", "pinus", "pinus", "betula", "quercus", None, "pinus", None],
        "wood_density": [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0.47, 0.613],
        "_missing_wood_density": [True, True, True, True, True, True, False, True]})
    out = impute_wood_density(trees, reference)["wood_density"].round(4).tolist()
    overall = round(reference["wd"].mean(), 4)
    assert out[:2] == [0.42, 0.42]              # species mean, whatever the capitalisation or spacing
    assert out[2] == round((0.40 + 0.44 + 0.50) / 3, 4)   # known to the genus only: genus mean
    assert out[3] == 0.60                       # species not in the table: genus mean
    assert out[4] == overall and out[5] == overall        # genus not in the table, or no name: overall mean
    assert out[6] == 0.47                       # a measured value is never changed
    assert out[7] == 0.50                       # an earlier fill-in (flag set) is replaced; genus taken from the species name


def test_trees_at_locations_without_climate_data_are_dropped():
    from agb_cobra.data.preprocess import drop_locations_without_climate

    df = pd.DataFrame({"bio_1": [12.0, -3.4e38, 8.0], "bio_12": [900.0, -3.4e38, 0.0], "AGB_kg": [1.0, 2.0, 3.0]})
    assert drop_locations_without_climate(df)["AGB_kg"].tolist() == [1.0, 3.0]
