"""The NCBI class of each tree, looked up from its species, genus or family (green plants only)."""
import numpy as np
import pandas as pd
import pytest

from agb_cobra.data.preprocess import assign_taxon_class, finalise, ncbi_plant_lineages


class FakeNCBI:
    """A tiny stand-in for ete3.NCBITaxa: taxid -> (name, rank, parent)."""

    TAXA = {
        1: ("root", "no rank", None), 33090: ("Viridiplantae", "kingdom", 1), 33208: ("Metazoa", "kingdom", 1),
        10: ("Magnoliopsida", "class", 33090), 11: ("Pinopsida", "class", 33090), 12: ("Gastropoda", "class", 33208),
        20: ("Pinaceae", "family", 11), 21: ("Moraceae", "family", 10), 22: ("Salicaceae", "family", 10),
        30: ("Pinus", "genus", 20), 31: ("Ficus", "genus", 12), 32: ("Ficus", "genus", 21),      # Ficus: a snail genus and a fig genus
        40: ("Pinus sylvestris", "species", 30), 41: ("Ficus carica", "species", 32),
    }

    def get_name_translator(self, names):
        out = {}
        for n in names:
            ids = [t for t, (name, _, _) in self.TAXA.items() if name.lower() == n.lower()]
            if ids:
                out[n] = ids
        return out

    def get_lineage(self, taxid):
        lineage = []
        while taxid is not None:
            lineage.append(taxid)
            taxid = self.TAXA[taxid][2]
        return lineage[::-1]

    def get_rank(self, taxids):
        return {t: self.TAXA[t][1] for t in taxids}

    def get_taxid_translator(self, taxids):
        return {t: self.TAXA[t][0] for t in taxids}


def trees():
    return pd.DataFrame({
        "species": ["Pinus sylvestris", "ficus carica", "ficus unknownii", "chosenia arbutifolia", np.nan],
        "genus": ["pinus", "Ficus", "ficus", "chosenia", np.nan],
        "family": ["pinaceae", "moraceae", "moraceae", "Salicaceae", np.nan],
        "phylum": ["Streptophyta", "tracheophyta", "chordata", "tracheophyta", np.nan],
        "_missing_phylum": [False, False, False, False, True],
        "database": "d", "study_reference": "s", "location": "l", "AGB_kg": [1.0, 2.0, 3.0, 4.0, 5.0],
    })


def test_a_name_shared_with_an_animal_resolves_to_the_plant():
    lineages = ncbi_plant_lineages(["Ficus", "pinus"], FakeNCBI())
    assert lineages["ficus"]["class"] == "Magnoliopsida" and lineages["pinus"]["class"] == "Pinopsida"


def test_class_comes_from_species_then_genus_then_family_and_replaces_phylum():
    out = assign_taxon_class(trees(), FakeNCBI())
    assert "phylum" not in out.columns and "_missing_phylum" not in out.columns
    # species known; species known; species unknown -> genus; species and genus unknown -> family; no species -> missing
    assert out["taxon_class"].tolist()[:4] == ["pinopsida", "magnoliopsida", "magnoliopsida", "magnoliopsida"]
    assert pd.isna(out["taxon_class"].iloc[4]) and out["_missing_taxon_class"].tolist() == [False, False, False, False, True]


def test_a_tree_that_cannot_be_classified_stops_the_build():
    df = trees()
    df.loc[3, ["species", "genus", "family"]] = ["mystery tree", "mysterium", "mysteriaceae"]
    with pytest.raises(ValueError, match="no NCBI class"):
        assign_taxon_class(df, FakeNCBI())


def test_finalise_adds_the_class_once():
    out = finalise(trees(), FakeNCBI())
    assert "taxon_class" in out.columns
    pd.testing.assert_frame_equal(finalise(out), out)          # already has the class: no lookup needed
