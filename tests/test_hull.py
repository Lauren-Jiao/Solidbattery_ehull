"""Small, analytic hulls independent of MACE, MP and network access."""
from itertools import permutations

import pytest

from Solidbattery_ehull.hull import Entry, score, reduced_formula
from Solidbattery_ehull.snapshot import subsets

def phase(name, formula, energy, status="ok"):
    return Entry(name, formula, energy, "same", status)


REF = [phase("li", "Li2", 0), phase("f", "F2", 0), phase("solid", "LiF", -1)]
X = phase("test", "Li2F2", -.95)


def test_hull_per_atom_balanced():
    r = score(X, REF, [X], "fixture")
    assert r["E_hull"] == pytest.approx(.05)
    assert r["E_hull_meV_per_atom"] == pytest.approx(50)
    assert not r["on_hull"] and r["decomposition"][0]["id"] == "solid"
    assert r["decomposition"][0]["atom_fraction"] == pytest.approx(1)
    assert r["system"] == "F-Li"


def test_frozen_candidates_and_permutation():
    lower = phase("lower", "Li3F3", -1.10)
    ids = set()
    for order in permutations(REF):
        for batch in ([lower, X], [X, lower]):
            r = score(X, list(order), batch, "fixture")
            ids.add(r["hull_id"])
            assert r["E_hull_meV_per_atom"] == pytest.approx(150)
            stable = score(lower, list(order), batch, "fixture")
            assert stable["on_hull"] and stable["E_hull"] == 0
            assert stable["decomposition"] == []
    assert len(ids) == 1
    assert score(X, REF, [X], "fixture")["hull_id"] not in ids


def test_two_phase_decomposition_across_subsystems():
    target = phase("mixed", "CaMgO2", -1.9)
    refs = [phase(el, el, 0.) for el in ("Ca", "Mg", "O")]
    refs.extend([phase("mgo", "Mg4O4", -1.), phase("cao", "CaO", -3.),
                 phase("foreign", "LiO", -100., "failed")])
    r = score(target, refs, [target], "fixture")
    assert r["E_hull_meV_per_atom"] == pytest.approx(100.)
    assert r["n_reference"] == 5
    assert r["empty_subsystems"] == ["Ca-Mg", "Ca-Mg-O"]
    assert {p["id"]:p["atom_fraction"] for p in r["decomposition"]} == pytest.approx({"cao":.5,"mgo":.5})


@pytest.mark.parametrize("refs,reason", [
    (REF[1:], "missing_endpoint"),
    (REF + [phase("bad", "Li2F", None, "not_converged")], "incomplete_reference")
])
def test_missing_never_zero(refs, reason):
    r = score(X, refs, [X], "fixture")
    assert r["hull_status"] == reason
    assert r["E_hull"] is None and r["E_hull_meV_per_atom"] is None and r["on_hull"] is None


def test_mix_or_absence_rejected():
    with pytest.raises(ValueError, match="Mixed"):
        score(X, REF + [Entry("bad", "LiF", -3, "unrelated")], [X], "fixture")
    with pytest.raises(ValueError, match="absent"):
        score(X, REF, [], "fixture")
    with pytest.raises(ValueError):
        phase("bad", "Li", float("nan"))
    bad = phase("bad", "LiF", None, "failed")
    assert score(bad, REF, [bad], "fixture")["hull_status"] == "candidate_failed"


def test_collapsed_formula():
    assert reduced_formula(dict(element_a="Mg", element_b="Mg",cell_formula="Mg6O6")) == "MgO"
    assert reduced_formula(dict(element_a="Li", element_b="Co",cell_formula="Co3Li3O6")) == "LiCoO2"
    assert len(subsets([{"Mg", "O"}])) == 3
