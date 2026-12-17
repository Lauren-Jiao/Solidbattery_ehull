"""Persistent cache of reproducible, ordered phase calculations."""
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
from ase import Atoms

DDL = """
CREATE TABLE IF NOT EXISTS protocols(
    protocol_id TEXT PRIMARY KEY, settings TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS structures(
    structure_id TEXT PRIMARY KEY, formula TEXT NOT NULL, elements TEXT NOT NULL,
    natoms INTEGER NOT NULL CHECK(natoms > 0), geometry TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS energies(
    structure_id TEXT NOT NULL REFERENCES structures,
    protocol_id TEXT NOT NULL REFERENCES protocols,
    energy_eV REAL NOT NULL, energy_eV_per_atom REAL NOT NULL,
    max_force_eV_per_A REAL NOT NULL, max_stress_GPa REAL,
    steps INTEGER NOT NULL, final_geometry TEXT NOT NULL,
    created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(structure_id, protocol_id)
);
CREATE TABLE IF NOT EXISTS prefix_reuse(
    structure_id TEXT NOT NULL, protocol_id TEXT NOT NULL, from_protocol_id TEXT NOT NULL,
    PRIMARY KEY(structure_id,protocol_id),
    FOREIGN KEY(structure_id,protocol_id) REFERENCES energies(structure_id,protocol_id),
    FOREIGN KEY(structure_id,from_protocol_id) REFERENCES energies(structure_id,protocol_id)
);
CREATE INDEX IF NOT EXISTS by_protocol ON energies(protocol_id,structure_id);
CREATE TABLE IF NOT EXISTS sources(
    structure_id TEXT NOT NULL REFERENCES structures,
    snapshot TEXT NOT NULL, path TEXT NOT NULL, file_sha256 TEXT NOT NULL,
    PRIMARY KEY(structure_id,snapshot,path,file_sha256)
);
"""


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def geometry(atoms):
    if not len(atoms) or atoms.cell.rank != 3 or not atoms.pbc.all():
        raise ValueError("Expected a non-empty, fully periodic 3D crystal")
    if atoms.constraints:
        raise ValueError("Constrained structures require a separate protocol")
    # Only neutral, unconstrained inputs to the fixed MPA-0 model are handled here.
    if np.any(atoms.get_initial_charges()) or np.any(atoms.get_initial_magnetic_moments()):
        raise ValueError("Explicit charges or magnetic moments are not supported")
    for occ in atoms.info.get("occupancy", {}).values():
        if len(occ) != 1 or not np.isclose(sum(occ.values()), 1, rtol=0, atol=1e-8):
            raise ValueError("Partial occupancy: provide an ordered structure")
    return {"numbers": atoms.numbers.tolist(), "cell": atoms.cell.array.tolist(),
            "scaled_positions": atoms.get_scaled_positions(wrap=True).tolist()}


def structure_id(geom):
    # Ignore atom order and integer lattice translations, not different polymorphs.
    xyz = np.round(geom["scaled_positions"], 10) % 1.0
    cell = np.round(geom["cell"], 10) + 0.
    sites = sorted(zip(geom["numbers"], xyz.tolist(), strict=True))
    return digest({"cell": cell.tolist(), "sites": sites})


def to_atoms(geom):
    return Atoms(**geom, pbc=True)


class PhaseCache:
    """Commit one completed phase at a time. Never hold a SQL lock during MACE."""
    def __init__(self, database):
        db = Path(database).expanduser()
        db.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(DDL)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def lookup(self, sid, pid):
        record = self.db.execute(
            "SELECT energy_eV,energy_eV_per_atom,max_force_eV_per_A,max_stress_GPa,"
            "steps,final_geometry,created_utc FROM energies WHERE structure_id=? AND protocol_id=?",
            (sid, pid)).fetchone()
        if record is None:
            return None
        result = dict(record)
        result["final_geometry"] = json.loads(result["final_geometry"])
        return result

    def evaluate(self, atoms, protocol, compute, *, snapshot, source, sha256):
        """compute takes a fresh ASE structure and returns metrics and final geometry."""
        geom = geometry(atoms)
        sid, pid = structure_id(geom), digest(protocol)
        result = self.lookup(sid, pid)
        hit = result is not None
        if not hit:
            # The fallback runs only upon failure of the exact same initial FIRE stage.
            # Reuse only successes with an identical prefix, including its step limit.
            prefix_id = None
            if protocol.get("fallback") and protocol.get("optimizer") == "FIRE":
                prefix = {k: v for k, v in protocol.items() if k != "fallback"}
                prior = self.lookup(sid, digest(prefix))
                if prior and 0 <= prior["steps"] <= prefix["max_steps"]:
                    prefix_id = digest(prefix)
                    result = dict(prior, status="ok")
            if result is None:
                result = compute(to_atoms(geom))
            if result.get("status") != "ok":
                raise ValueError("Calculation failed or did not converge")
            vals = [result[k] for k in ("energy_eV","energy_eV_per_atom","max_force_eV_per_A")]
            if not np.isfinite(vals).all() or not np.isclose(vals[0]/len(atoms),vals[1],atol=1e-10,rtol=1e-10):
                raise ValueError("Invalid energy or normalization")
            final = result["final_geometry"]
            if sorted(final["numbers"]) != sorted(geom["numbers"]):
                raise ValueError("Composition changed in calculation")
            if protocol["mode"] == "relax":
                if vals[2] > protocol["fmax_eV_per_A"]:
                    raise ValueError("Force did not converge")
                if protocol["relax_cell"]:
                    stress = result["max_stress_GPa"]
                    if stress is None or not np.isfinite(stress) or stress > protocol["smax_GPa"]:
                        raise ValueError("Stress did not converge")
        with self.db:
            if not hit:
                self.db.execute("INSERT OR IGNORE INTO protocols VALUES (?,?)", (pid, encode(protocol)))
                self.db.execute("INSERT OR IGNORE INTO structures VALUES (?,?,?,?,?)",
                                (sid, atoms.get_chemical_formula(), "-".join(sorted(set(atoms.symbols))),
                                 len(atoms), encode(geom)))
                self.db.execute(
                    "INSERT OR IGNORE INTO energies(structure_id,protocol_id,energy_eV,"
                    "energy_eV_per_atom,max_force_eV_per_A,max_stress_GPa,steps,final_geometry) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (sid, pid, *map(float, vals), result.get("max_stress_GPa"),
                     result["steps"], encode(final)))
                if prefix_id is not None:
                    self.db.execute("INSERT OR IGNORE INTO prefix_reuse VALUES (?,?,?)",
                                    (sid, pid, prefix_id))
            self.db.execute("INSERT OR IGNORE INTO sources VALUES (?,?,?,?)",
                            (sid, snapshot, source, sha256))
        reused = self.db.execute(
            "SELECT from_protocol_id FROM prefix_reuse WHERE structure_id=? AND protocol_id=?",
            (sid, pid)).fetchone()
        return {**self.lookup(sid, pid), "structure_id": sid, "protocol_id": pid,
                "reused_fire_protocol": reused[0] if reused else None,
                "cache_hit": hit, "status": "ok"}

    def compatible(self, elements, protocol_id, snapshot):
        """Return relaxed entries of a specific source snapshot, including subsystems."""
        target = set(elements)
        rows = self.db.execute(
            "SELECT DISTINCT s.structure_id,s.formula,s.elements,s.natoms,e.energy_eV,"
            "e.energy_eV_per_atom,e.protocol_id FROM structures s "
            "JOIN energies e USING(structure_id) JOIN protocols p USING(protocol_id) "
            "JOIN sources f USING(structure_id) "
            "WHERE e.protocol_id=? AND f.snapshot=? AND json_extract(p.settings,'$.mode')='relax' "
            "ORDER BY s.structure_id", (protocol_id, snapshot))
        return [dict(row) for row in rows if set(row["elements"].split("-")) <= target]
