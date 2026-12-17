"""Calculate reference energies from a local, content-addressed CIF snapshot."""
import hashlib
import io
import json
import time
import tomllib
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import units
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import BFGS, FIRE

from .phase_cache import PhaseCache, digest, geometry, to_atoms
from .singlepoint import MPA_SHA256, UnsupportedElement, load_model, single_point


class NotConverged(ValueError):
    pass


def protocol(settings, device):
    if (settings.get("backend"), settings.get("checkpoint")) != ("mace", "medium-mpa-0"):
        raise ValueError("Expected backend=mace and checkpoint=medium-mpa-0")
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cuda", "cpu"):
        raise ValueError("Unknown device")
    mode = settings["mode"]
    if mode not in ("single_point", "relax"):
        raise ValueError("Expected single_point or relax")
    options = dict(schema=1, model="MACE-MPA-0", sha256=MPA_SHA256, dtype="float64",
                   dispersion=False, mode=mode, device=device,
                   versions={k: version(k) for k in ("ase","torch","mace-torch","numpy","e3nn")})
    if mode == "relax":
        options.update(optimizer="FIRE", relax_cell=settings.get("relax_cell", True),
                       fmax_eV_per_A=settings.get("fmax_eV_per_A", 0.05),
                       smax_GPa=settings.get("smax_GPa", 0.2),
                       max_steps=settings.get("max_steps", 300))
        if type(options["relax_cell"]) is not bool or type(options["max_steps"]) is not int or options["max_steps"] < 1:
            raise ValueError("Invalid relaxation options")
        for key in ("fmax_eV_per_A", "smax_GPa"):
            value = options[key]
            if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid threshold {key}")
        extra = settings.get("extra_bfgs_steps", 0)
        if type(extra) is not int or extra < 0:
            raise ValueError("extra_bfgs_steps must be a nonnegative integer")
        if extra:
            options["fallback"] = {"optimizer": "BFGS", "max_steps": extra,
                                   "maxstep_A": 0.12, "cell_factor": "sqrt_natoms"}
    return options


def calculate(atoms, calc, spec):
    metrics = single_point(atoms, calc)
    steps, stress = 0, None
    if spec["mode"] == "relax":
        variable_cell = spec["relax_cell"]
        stages = [(FIRE, spec["max_steps"], {}, None)]
        if fallback := spec.get("fallback"):
            stages.append((BFGS, fallback["max_steps"],
                           {"maxstep": fallback["maxstep_A"]}, len(atoms)**0.5))
        converged = False
        for method, budget, kwargs, scale in stages:
            system = FrechetCellFilter(atoms, exp_cell_factor=scale) if variable_cell else atoms
            with method(system, logfile=None, **kwargs) as opt:
                for _ in opt.irun(fmax=0.0, steps=budget):
                    force = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
                    if variable_cell:
                        stress = float(np.abs(atoms.get_stress()).max() / units.GPa)
                    if force <= spec["fmax_eV_per_A"] and (stress is None or stress <= spec["smax_GPa"]):
                        converged = True
                        break
                steps += opt.nsteps
            if converged:
                break
        if not converged:
            raise NotConverged(f"{steps} steps, Fmax={force:.5g} eV/A, stress={stress} GPa")
        metrics = single_point(atoms, calc)
    return {**metrics, "steps": steps, "max_stress_GPa": stress, "final_geometry": geometry(atoms)}


def cache_phases(config, out, checkpoint, *, device=None, database=None):
    start = time.perf_counter()
    config, out, checkpoint = Path(config).resolve(), Path(out), Path(checkpoint)
    with config.open("rb") as f:
        cfg = tomllib.load(f)
    ref = cfg["reference"]
    if ref.get("source") != "local":
        raise ValueError("Reference source must be a local CIF directory")
    root = (config.parent / ref["directory"]).resolve()
    dbpath = (Path(database).expanduser() if database else config.parent / cfg["cache"]["database"]).resolve()
    if not root.is_dir():
        raise ValueError(f"Directory not found: {root}")
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".cif")
    if not files:
        raise ValueError(f"No CIFs in {root}")
    spec = protocol(cfg["energy"], device or cfg["energy"].get("device","auto"))
    with checkpoint.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("Unexpected MACE-MPA-0 checkpoint SHA256")
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    snapshot = digest(manifest)
    out.mkdir(exist_ok=False, parents=True)
    (out / "structures").mkdir()
    model = None
    def compute(atoms):
        nonlocal model
        if model is None:
            model, _ = load_model(checkpoint, spec["device"])
        return calculate(atoms, model, spec)

    records = []
    with PhaseCache(dbpath) as cache:
        for path in files:
            record = dict(source=path.name, file_sha256=manifest[path.name])
            try:
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != record["file_sha256"]:
                    raise ValueError("Source changed after snapshot")
                structures = read(io.BytesIO(content), format="cif", index=":")
                if len(structures) != 1:
                    raise ValueError("One phase required per CIF")
                atoms = structures[0]
                record.update(formula=atoms.get_chemical_formula(), n_atoms=len(atoms))
                result = cache.evaluate(atoms, spec, compute, snapshot=snapshot,
                                        source=str(path), sha256=record["file_sha256"])
                final = to_atoms(result.pop("final_geometry"))
                write(out / "structures" / path.name, final, format="cif")
                record.update(result)
            except UnsupportedElement as exc:
                record.update(status="unsupported_element", error=str(exc))
            except NotConverged as exc:
                record.update(status="not_converged", error=str(exc))
            except (ValueError, RuntimeError, OSError, IndexError, KeyError, AssertionError, TypeError) as exc:
                record.update(status="failed", error=str(exc))
            records.append(record)
            print(path.name, record["status"], "hit" if record.get("cache_hit") else
                  record.get("error","computed"), flush=True)
    counts = Counter(item["status"] for item in records)
    hits = sum(item.get("cache_hit", False) for item in records)
    report = dict(snapshot=snapshot, source_directory=str(root), database=str(dbpath),
                  protocol_id=digest(spec), protocol=spec, files=len(files),
                  hits=hits, computed=counts["ok"]-hits, failed=len(files)-counts["ok"],
                  model_loaded=model is not None, elapsed_s=round(time.perf_counter()-start, 4),
                  entries=records)
    (out / "report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report
