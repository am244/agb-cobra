"""Tests that need the compiled CSVs (marked slow; needs the data folder)."""
import numpy as np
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

    _, y = load_dataset("harvest")
    assert len(y) == 26850
    splits, again = make_outer_splits(y), make_outer_splits(y)
    for (tr, va, te), (tr2, va2, te2) in zip(splits, again):
        assert (len(tr), len(va), len(te)) == (21748, 2417, 2685)
        assert np.array_equal(tr, tr2) and np.array_equal(va, va2) and np.array_equal(te, te2)


@pytest.mark.skipif(not _have_data(), reason="compiled CSVs not available (run agb-data status)")
def test_imputer_merges_capitalisation_on_the_real_data():
    from agb_cobra.data import load_dataset
    from agb_cobra.features import FeatureImputer

    X, _ = load_dataset("harvest")
    out = FeatureImputer().fit(X).transform(X)
    for col in ["species", "family", "genus", "taxon_class"]:
        assert not out[col].isna().any()
        assert (out[col] == out[col].str.lower()).all()
    assert out["family"].nunique() <= X["family"].nunique()


@pytest.mark.skipif(not _have_data(), reason="compiled CSVs not available (run agb-data status)")
def test_no_study_is_in_two_databases():
    from agb_cobra.config import STUDIES_ALSO_IN_BAAD
    from agb_cobra.data import load_compiled

    df = load_compiled("expanded")
    present = set(zip(df["database"], df["study_reference"]))
    assert not present & set(STUDIES_ALSO_IN_BAAD)
