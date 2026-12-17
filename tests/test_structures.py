from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from ase.io import read

from Solidbattery_ehull import plan
from Solidbattery_ehull.structures import resolve_count
from Solidbattery_ehull.singlepoint import single_point, UnsupportedElement, load_model

CONFIG = Path(__file__).resolve().parents[1] / "examples" / "licoo2_full.toml"


def test_full_matrix():
    case = plan(CONFIG)
    assert Counter(case.parent.symbols) == {"Li": 3, "Co": 3, "O": 6}
    variants = [r for r in case.conditions if r["condition_id"] != "parent"]
    assert len(variants) == 100
    assert all(r["element_b"] != "Ra" for r in variants)
    assert len({r["condition_id"] for r in case.conditions}) == 101
    assert Counter(r["n_replaced_a"] for r in variants) == {0: 20, 3: 80}
    assert all(r["pct_b_actual"] == 100.0 for r in variants)
    assert all(r["occupancy_a"] == 1.0 for r in variants)
    for row in variants:
        structure = case.structure(row)
        assert all(structure[i].symbol == row["element_a"] for i in case.sites["a"])
        assert all(structure[i].symbol == row["element_b"] for i in case.sites["b"])
        assert Counter(structure.symbols)["O"] == 6
        assert not (set(case.sites["a"]) & set(case.sites["b"]))
    assert Counter(case.parent.symbols) == {"Li": 3, "Co": 3, "O": 6}


@pytest.mark.parametrize("factor", [1, 2])
def test_one_substitution(tmp_path, factor):
    text = CONFIG.read_text().replace("structures/LiCoO2.cif", str(CONFIG.parent / "structures/LiCoO2.cif"))
    text = text.replace('[["all", "all"]]', '[[1, 0]]')
    text = text.replace("supercell = [1, 1, 1]", f"supercell = [{factor}, 1, 1]")
    cfg = tmp_path / "count.toml"
    cfg.write_text(text)
    scan = plan(cfg)
    row = next(r for r in scan.conditions if r["element_a"] == "Ca")
    assert row["pct_a_actual"] == pytest.approx(100 / (3 * factor))
    assert row["x_b_actual"] == 0
    assert Counter(scan.structure(row).symbols)["Ca"] == 1


@pytest.mark.parametrize("request_count", [-1, 4, True, 0.5, "100%", "1/3"])
def test_bad_count(request_count):
    with pytest.raises(ValueError):
        resolve_count(request_count, 3)


def test_all_cif_roundtrips(tmp_path):
    case = plan(CONFIG)
    case.export(tmp_path)
    for row in case.conditions:
        new = read(tmp_path / "structures" / (row["condition_id"] + ".cif"))
        original = case.structure(row)
        assert np.array_equal(new.numbers, original.numbers)
        assert np.allclose(new.cell, original.cell, atol=1e-7)
        delta = new.get_scaled_positions() - original.get_scaled_positions()
        assert np.allclose(delta - np.rint(delta), 0, atol=1e-7)
    with pytest.raises(FileExistsError):
        case.export(tmp_path)


def test_bad_checkpoint(tmp_path):
    checkpoint = tmp_path / "test.model"
    checkpoint.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="SHA256"):
        load_model(checkpoint, "cpu")


def test_missing_element():
    from types import SimpleNamespace
    scan = plan(CONFIG)
    row = next(r for r in scan.conditions if r["element_b"] == "La")
    with pytest.raises(UnsupportedElement, match="La"):
        single_point(scan.structure(row), SimpleNamespace(z_table=SimpleNamespace(zs=[3, 8])))
