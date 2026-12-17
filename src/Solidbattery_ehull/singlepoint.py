"""Verified MPA-0 energy and force checks only. No thermodynamic ranking."""
from hashlib import file_digest
from pathlib import Path

import numpy as np
from ase.data import chemical_symbols

MPA_SHA256 = "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"


def load_model(checkpoint: Path, device: str):
    with checkpoint.open("rb") as fh:
        if file_digest(fh, "sha256").hexdigest() != MPA_SHA256:
            raise ValueError("Unexpected MACE-MPA-0 checkpoint SHA256")
    import torch
    from mace.calculators import mace_mp
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    calc = mace_mp(model=str(checkpoint.resolve()), device=device, default_dtype="float64",
                   dispersion=False)
    return calc, device


class UnsupportedElement(ValueError):
    """The checkpoint lacks one or more elements in this structure."""


def single_point(atoms, calculator):
    unsupported = set(atoms.numbers) - set(calculator.z_table.zs)
    if unsupported:
        names = ", ".join(f"{chemical_symbols[z]} (Z={int(z)})" for z in sorted(unsupported))
        raise UnsupportedElement(f"MACE-MPA-0 does not cover: {names}")
    atoms.calc = calculator
    energy = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    if forces.shape != (len(atoms), 3) or not np.isfinite(forces).all() or not np.isfinite(energy):
        raise ValueError("Invalid atomic energy or forces")
    return {"status": "ok", "energy_eV": energy, "energy_eV_per_atom": energy / len(atoms),
            "max_force_eV_per_A": float(np.linalg.norm(forces, axis=1).max()),
            "E_hull": None, "hull_status": "not_computed"}
