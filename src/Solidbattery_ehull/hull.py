"""0 K closed-system hull using atom fractions and eV/atom throughout."""
import csv
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase.formula import Formula
from scipy.optimize import linprog

from .phase_cache import PhaseCache, digest, geometry, structure_id, to_atoms
from .relax import input_info, save_json
from .snapshot import MP_HASH, read_snapshot, subsets

TOL = 1e-8


@dataclass(frozen=True)
class Entry:
    name: str
    formula: str
    energy: float | None
    protocol: str
    status: str = "ok"
    fractions: dict = field(init=False, repr=False, compare=False)
    elements: frozenset = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        counts = Formula(self.formula).count()
        n = sum(counts.values())
        if not n or min(counts.values()) <= 0:
            raise ValueError("Invalid formula")
        if self.status == "ok" and (self.energy is None or not math.isfinite(self.energy)):
            raise ValueError("Invalid per-atom energy")
        object.__setattr__(self, "elements", frozenset(counts))
        object.__setattr__(self, "fractions", {k: v / n for k, v in counts.items()})

    def vector(self, axis):
        return [self.fractions.get(k, 0.0) for k in axis]

    def manifest(self):
        return dict(id=self.name, formula=self.formula, status=self.status,
                    energy_eV_per_atom=self.energy)


def system_name(elements):
    return "-".join(sorted(elements))


def score(target, references, candidates, snapshot):
    """Include the entire eligible scan (including the target) in the lower envelope."""
    scope = target.elements
    ref = [p for p in references if p.elements <= scope]
    batch = [p for p in candidates if p.elements <= scope and p.status == "ok"]
    if any(p.protocol != target.protocol for p in ref + batch):
        raise ValueError("Mixed energy protocols")
    if target.status == "ok" and target not in batch:
        raise ValueError("Target absent from frozen batch")
    failed = [p.name for p in ref if p.status != "ok"]
    observed = {p.elements for p in ref}
    missing = sorted(k for k in scope if {k} not in [p.elements for p in ref if p.status == "ok"])
    phases = sorted([p for p in ref if p.status == "ok"] + batch, key=lambda p: p.name)
    fingerprint = digest(dict(protocol=target.protocol, snapshot=snapshot,
                              entries=[p.manifest() for p in phases]))
    info = dict(system=system_name(scope), hull_id=fingerprint, n_reference=len(ref),
                n_candidates=len(batch), missing_endpoints=missing, failed_reference=failed,
                empty_subsystems=sorted(map(system_name, subsets([scope]) - observed)),
                E_hull=None, E_hull_meV_per_atom=None, mixture_energy_eV_per_atom=None,
                decomposition=[], on_hull=None)
    if target.status != "ok":
        return dict(info, hull_status="candidate_"+target.status)
    if missing or failed:
        return dict(info, hull_status="missing_endpoint" if missing else "incomplete_reference")
    axis = sorted(scope)
    # Each column sums to one. Element balance also enforces sum(weights) == 1.
    matrix = np.array([p.vector(axis) for p in phases]).T
    c = target.vector(axis)
    obj = [p.energy for p in phases]
    solution = linprog(obj, A_eq=matrix, b_eq=c, bounds=(0., None), method="highs",
                       options={"primal_feasibility_tolerance": 1e-9,
                                "dual_feasibility_tolerance": 1e-9})
    if not solution.success or not np.allclose(matrix @ solution.x, c, atol=TOL, rtol=0):
        raise ArithmeticError(f"Unbalanced solution for {target.name}: {solution.message}")
    delta = float(target.energy - solution.fun)
    if not math.isfinite(delta) or delta < -TOL:
        raise ArithmeticError(f"Invalid E_hull for {target.name}: {delta}")
    if abs(delta) <= TOL:
        delta = 0.
    products = [] if delta == 0 else [
        {"id": p.name, "formula": str(Formula(p.formula).reduce()[0].format("metal")),
         "atom_fraction": float(x)}
        for p, x in zip(phases, solution.x, strict=True) if x > 1e-10]
    return dict(info, hull_status="ok", E_hull=delta, E_hull_meV_per_atom=1000 * delta,
                on_hull=delta == 0., mixture_energy_eV_per_atom=float(solution.fun),
                decomposition=products)


def verified_entry(cache, record, atoms, name, spec, snapshot):
    """Bind the input structure, run metadata and cached relaxed energy together."""
    pid = digest(spec)
    if record["protocol_id"] != pid:
        raise ValueError(f"Wrong energy protocol for {name}")
    energy = None
    if record["status"] == "ok":
        sid = structure_id(geometry(atoms))
        data = cache.lookup(sid, pid)
        linked = cache.db.execute("SELECT 1 FROM sources WHERE structure_id=? AND snapshot=?",
                                  (sid, snapshot)).fetchone()
        if not linked or data is None or record["structure_id"] != sid:
            raise ValueError(f"Missing cache provenance for {name}")
        energy = data["energy_eV_per_atom"]
        if (energy != record["energy_eV_per_atom"] or data["energy_eV"] != record["energy_eV"]
                or not math.isclose(energy*len(atoms), data["energy_eV"], abs_tol=1e-8)
                or data["max_force_eV_per_A"] > spec["fmax_eV_per_A"]
                or (spec["relax_cell"] and data["max_stress_GPa"] > spec["smax_GPa"])):
            raise ValueError(f"Energy or convergence mismatch for {name}")
    return Entry(name, atoms.get_chemical_formula(), energy, pid, record["status"])


def _load_records(config, relax, folder):
    run = json.loads((relax / "run.json").read_text())
    meta, structures = read_snapshot(folder)
    scan, _, _, dbpath, spec, run_id = input_info(config, run["protocol"]["device"])
    if (run["run_id"] != run_id or meta["run_id"] != run_id or meta["dataset"] != MP_HASH
            or run["protocol_id"] != digest(spec) or spec != run["protocol"]):
        raise ValueError("Input, relaxation protocol or snapshot mismatch")
    if not dbpath.is_file():
        raise FileNotFoundError(dbpath)
    records, candidates, references = [], [], []
    with PhaseCache(dbpath) as cache:
        for row in scan.conditions:
            key = row["condition_id"]
            record = json.loads((relax / "records" / (key+".json")).read_text())
            if record["run_id"] != run_id or any(record[k] != v for k, v in row.items()):
                raise ValueError(f"Candidate mismatch for {key}")
            atoms = scan.structure(row)
            if Formula(row["cell_formula"]).count() != Counter(atoms.symbols):
                raise ValueError(f"Incorrect composition for {key}")
            candidates.append(verified_entry(cache, record, atoms, key, spec, run_id))
            records.append(record)
        for item in structures:
            key = item["id"]
            f = folder / "records" / (key+".json")
            if not f.exists():
                raise FileNotFoundError(f"Missing MP relaxation record: {key}")
            record = json.loads(f.read_text())
            if (key != f"mp20260928-row-{item['index']:06d}" or record["id"] != key
                    or record["snapshot"] != meta["snapshot"]):
                raise ValueError(f"MP record mismatch for {key}")
            atoms = to_atoms(item["geometry"])
            references.append(verified_entry(cache, record, atoms, key, spec, meta["snapshot"]))
    return scan, run, meta, candidates, references, records


def reduced_formula(row):
    counts = Formula(row["cell_formula"]).reduce()[0].count()
    order = dict.fromkeys([row["element_a"], row["element_b"], *counts])
    return "".join(k + (str(counts[k]) if counts[k] > 1 else "") for k in order if k in counts)


def write_results(out, rows):
    primary = ["condition_id", "element_a", "element_b", "reduced_formula",
               "E_hull_meV_per_atom", "hull_status", "on_hull", "n_replaced_a", "n_sites_a",
               "pct_a_actual", "n_replaced_b", "n_sites_b", "pct_b_actual", "charge_status",
               "volume_change_pct", "volume_review", "system", "n_reference", "n_candidates",
               "empty_subsystems", "decomposition", "energy_eV_per_atom", "E_hull", "relaxed_cif"]
    fields = list(dict.fromkeys(primary + [k for row in rows for k in row]))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, list)
                             else v for k, v in row.items()})
    save_json(out / "results.json", rows)


def analyze(config, relax, folder, out):
    """Analyze one frozen batch. Only entries linked to this snapshot or scan are admitted."""
    relax, folder, out = map(Path, (relax, folder, out))
    scan, run, meta, candidates, refs, records = _load_records(config, relax, folder)
    v0 = float(scan.parent.get_volume())
    rows = []
    for target, data in zip(candidates, records, strict=True):
        result = score(target, refs, candidates, meta["snapshot"])
        row = {**data, **result, "snapshot": meta["snapshot"],
               "reduced_formula": reduced_formula(data), "initial_volume_A3": v0,
               "model": run["protocol"]["model"]}
        if data["status"] == "ok":
            row["volume_change_pct"] = (data["volume_A3"] / v0 - 1.) * 100
            row["volume_review"] = bool(abs(row["volume_change_pct"]) > 50.)
            row["relaxed_cif"] = os.path.relpath(relax / data["relaxed_cif"], out)
        rows.append(row)
    considered = {c.elements for c in candidates}
    groups = subsets(considered)
    observed = {p.elements for p in refs}
    if len(considered) != meta["systems"] or not observed <= groups:
        raise ValueError("Unexpected reference systems")
    summary = dict(snapshot=meta["snapshot"], dataset=meta["dataset"], source=meta["source"],
                   protocol=run["protocol"], protocol_id=run["protocol_id"], run_id=run["run_id"],
                   scope="0 K closed systems, observed snapshot plus all converged scan entries",
                   solver="scipy.optimize.linprog (HiGHS)", tolerance_eV_per_atom=TOL,
                   reference_status=dict(Counter(p.status for p in refs)), reference_count=len(refs),
                   systems=len(considered), requested_subsystems=len(groups),
                   empty_subsystems=sorted(map(system_name, groups-observed)),
                   candidate_status=dict(Counter(r["hull_status"] for r in rows)),
                   volume_review_rule="abs(percent change vs initial expanded parent) > 50",
                   parent_formula=scan.parent.get_chemical_formula(), initial_volume_A3=v0,
                   on_hull=sum(bool(r["on_hull"]) for r in rows))
    out.mkdir(parents=True, exist_ok=False)
    write_results(out, rows)
    save_json(out / "entries.json", {"references":[p.manifest() for p in refs],
                                     "candidates":[p.manifest() for p in candidates]})
    save_json(out / "summary.json", summary)
    print("References", summary["reference_status"], "candidates including parent",
          summary["candidate_status"], "on hull", summary["on_hull"])
    return rows
