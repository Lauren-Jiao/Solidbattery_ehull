"""Offline formula search and explicit CIF selection from a configured source."""
import csv
import hashlib
import json
import tomllib
from pathlib import Path

from ase import Atoms
from ase.data import atomic_numbers
from ase.formula import Formula
from ase.io import read, write

from .phase_cache import geometry
from .snapshot import MP_HASH, MP_URL


def find_local(directory, formula):
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(root)
    for path in sorted(root.iterdir()):
        if path.suffix.lower() != ".cif" or not path.is_file():
            continue
        for i, atoms in enumerate(read(path,index=":",format="cif")):
            if Formula(atoms.get_chemical_formula()).reduce()[0] == formula:
                geometry(atoms)
                yield f"{path.name}#{i}", atoms, str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def find_mp(file, formula):
    """Use integer atom counts, never rounded floating-point formula ratios."""
    import h5py
    import numpy as np
    with file.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != MP_HASH:
            raise ValueError("Unexpected MP snapshot SHA-256")
    with h5py.File(file, "r") as h:
        ptr, counts, z = h["ptr"][:], h["num_atoms"][:], h["z"][:]
        mask = counts % len(formula) == 0
        for el, stoich in formula.count().items():
            nt = np.add.reduceat((z == atomic_numbers[el]).astype(np.int64), ptr.astype(np.int64))
            mask &= (nt * len(formula) == stoich * counts)
        for i in np.flatnonzero(mask):
            start,n = int(ptr[i]), int(counts[i])
            atoms = Atoms(numbers=z[start:start+n], scaled_positions=h["x"][start:start+n],
                          cell=h["lattice"][i],pbc=True)
            yield f"mp20260928-row-{i:06d}", atoms, MP_URL, MP_HASH


def search(config, formula, out, select=None):
    config = Path(config).resolve()
    ref = tomllib.loads(config.read_text())["reference"]
    target = Formula(formula,strict=True).reduce()[0]
    if not len(target) or min(target.count().values())<1:
        raise ValueError("Invalid formula")
    if ref["source"] == "mp_snapshot":
        found = find_mp(config.parent / ref["file"], target)
    elif ref["source"] == "local":
        found = find_local(config.parent / ref["directory"], target)
    else:
        raise ValueError("Expected source mp_snapshot or local")
    rows = []
    chosen = None
    for key, atoms, source, sha in found:
        record = dict(id=key, cell_formula=atoms.get_chemical_formula(), natoms=len(atoms),
                      volume_A3=float(atoms.get_volume()), source=source, source_sha256=sha)
        rows.append(record)
        if select == key:
            chosen = atoms, record
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    with (out/"matches.csv").open("w", newline="") as f:
        w = csv.DictWriter(f,["id","cell_formula","natoms","volume_A3","source","source_sha256"])
        w.writeheader()
        w.writerows(rows)
    print("Matches",len(rows),out/"matches.csv")
    if select is not None:
        if chosen is None:
            raise ValueError("No matching structure ID for this formula")
        atoms, info = chosen
        write(out/"selected.cif", atoms, format="cif")
        (out/"selected.json").write_text(json.dumps(info,indent=2)+"\n")
        print("Selected", select, out/"selected.cif")
    return rows
