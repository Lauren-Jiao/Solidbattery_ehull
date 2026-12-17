"""Unit fixtures use artificial energies. The GPU run is documented in runs/cache_validation/."""
from pathlib import Path

import numpy as np
import pytest
from ase.io import read

from Solidbattery_ehull.phase_cache import PhaseCache, geometry, structure_id
from Solidbattery_ehull.references import calculate, NotConverged

EX = Path(__file__).resolve().parents[1] / "examples"
SPEC = {"mode": "relax", "sha256": "test-only", "fmax_eV_per_A": .05,
        "relax_cell": True, "smax_GPa": .2, "max_steps": 10}
SOURCE = {"snapshot": "fixture", "source": "test", "sha256": "unit-test"}


def fixture_energy(atoms):
    return {"status": "ok", "energy_eV": -len(atoms), "energy_eV_per_atom": -1.,
            "steps": 2, "max_force_eV_per_A": .02, "max_stress_GPa": .1,
            "final_geometry": geometry(atoms)}


def crystal(name="MgO"):
    return read(EX / "reference_demo" / f"{name}.cif")


def test_durable_cache_and_provenance(tmp_path):
    db = tmp_path / "phases.sqlite3"
    original = crystal()
    with PhaseCache(db) as cache:
        a = cache.evaluate(original, SPEC, fixture_energy, **SOURCE)
    with PhaseCache(db) as cache:
        reordered = original[::-1]
        reordered.positions += original.cell[0]
        b = cache.evaluate(reordered, SPEC, lambda _: pytest.fail("unnecessary recompute"),
                           **{**SOURCE, "snapshot": "other", "source": "another.cif"})
        assert not a["cache_hit"] and b["cache_hit"]
        assert a["energy_eV"] == b["energy_eV"]
        assert cache.db.execute("SELECT count(*) FROM energies").fetchone()[0] == 1
        assert cache.db.execute("SELECT count(*) FROM sources").fetchone()[0] == 2
        assert len(cache.compatible({"Mg", "O"}, a["protocol_id"], "other")) == 1
        assert not cache.compatible({"Ca", "O"}, a["protocol_id"], "fixture")


def test_geometry_change():
    a = crystal()
    b = a.copy()
    b.positions[0][0] += 0.03
    assert structure_id(geometry(a)) != structure_id(geometry(b))
    b = a.copy()
    b.set_cell(a.cell * 1.01, scale_atoms=True)
    assert structure_id(geometry(a)) != structure_id(geometry(b))


@pytest.mark.parametrize("update", [
    {"mode": "single_point"}, {"sha256": "new-model"}, {"fmax_eV_per_A": .03},
    {"smax_GPa": .15}, {"relax_cell": False}, {"max_steps": 20},
])
def test_different_protocol_never_hits(tmp_path, update):
    with PhaseCache(tmp_path / "test.sqlite3") as cache:
        a = cache.evaluate(crystal(), SPEC, fixture_energy, **SOURCE)
        b = cache.evaluate(crystal(), {**SPEC, **update}, fixture_energy, **SOURCE)
        assert a["protocol_id"] != b["protocol_id"] and not b["cache_hit"]
        if update.get("mode") == "single_point":
            assert not cache.compatible({"Mg", "O"}, b["protocol_id"], "fixture")


@pytest.mark.parametrize("bad", [
    {"max_stress_GPa": .21}, {"max_force_eV_per_A": .1}, {"status": "failed"},
    {"energy_eV": float("nan")}, {"energy_eV_per_atom": -50},
])
def test_bad_result_not_committed(tmp_path, bad):
    with PhaseCache(tmp_path / "test.sqlite3") as cache:
        with pytest.raises(ValueError):
            cache.evaluate(crystal(), SPEC, lambda a: {**fixture_energy(a), **bad}, **SOURCE)
        assert cache.db.execute("SELECT count(*) FROM energies").fetchone()[0] == 0
        assert not cache.evaluate(crystal(), SPEC, fixture_energy, **SOURCE)["cache_hit"]


def test_subsystem_scope(tmp_path):
    with PhaseCache(tmp_path / "test.sqlite3") as cache:
        entries = [cache.evaluate(crystal(name), SPEC, fixture_energy, **SOURCE)
                   for name in ("CaO", "MgO")]
        pid = entries[0]["protocol_id"]
        matches = cache.compatible({"Ca", "Mg", "O"}, pid, "fixture")
        assert {row["elements"] for row in matches} == {"Ca-O", "Mg-O"}
        assert cache.compatible({"Ca", "Mg", "O"}, pid, "absent") == []


def test_unconverged_force_is_not_a_success():
    from ase.calculators.calculator import Calculator, all_changes
    class NonzeroForce(Calculator):
        implemented_properties = ["energy", "forces"]
        z_table = type("Table", (), {"zs": [8, 12]})
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": 0., "forces": np.ones((len(atoms), 3))}
    with pytest.raises(NotConverged):
        calculate(crystal(), NonzeroForce(), {**SPEC, "max_steps": 1, "relax_cell": False})


def test_extra_stage_requires_identical_fire_prefix(tmp_path):
    spec = dict(SPEC, optimizer="FIRE")
    extended = dict(spec, fallback={"optimizer": "BFGS", "max_steps": 1000})
    with PhaseCache(tmp_path / "staged.sqlite3") as cache:
        a = cache.evaluate(crystal(), spec, fixture_energy, **SOURCE)
        b = cache.evaluate(crystal(), extended, lambda _: pytest.fail("FIRE already converged"), **SOURCE)
        assert a["protocol_id"] != b["protocol_id"]
        assert b["reused_fire_protocol"] == a["protocol_id"]
        assert b["energy_eV"] == a["energy_eV"]
        changed = dict(extended, smax_GPa=.19)
        assert cache.evaluate(crystal(), changed, fixture_energy, **SOURCE)["reused_fire_protocol"] is None
