"""Select structures (not DFT energies) from a pinned public MP HDF5 snapshot."""
import hashlib
import itertools
import json
import time
from pathlib import Path

from ase import Atoms
from ase.data import chemical_symbols
from .phase_cache import PhaseCache, digest, geometry, to_atoms
from .relax import save_json, input_info
from .references import calculate, NotConverged
from .singlepoint import MPA_SHA256, load_model, UnsupportedElement

MP_HASH = 'd9c1effda1cc0bfaeedabcc061ed120f08c31fdef8460829daa63abe71271f94'
MP_URL = 'https://huggingface.co/datasets/materials-toolkits/materials-project/resolve/150160ba292d1f1142c1a7749b65477c490a518f/all.hdf5'


def subsets(systems):
    return {frozenset(c) for s in systems for n in range(1, len(s)+1)
            for c in itertools.combinations(s,n)}


def prepare(config, filename, folder):
    import h5py
    folder = Path(folder)
    scan, _, _, _, _, run_id = input_info(config, None)
    with open(filename, 'rb') as fh:
        if hashlib.file_digest(fh,'sha256').hexdigest() != MP_HASH:
            raise ValueError("Unexpected MP snapshot SHA-256")
    systems = {frozenset(scan.structure(row).numbers) for row in scan.conditions}
    groups = subsets(systems)
    selected = []
    with h5py.File(filename,"r") as h:
        ptr, numbers, counts = h["ptr"][:], h["z"][:], h["num_atoms"][:]
        lattices, xyz = h["lattice"][:], h["x"][:]
        for i,(start,n) in enumerate(zip(ptr,counts,strict=True)):
            z = numbers[start:start+n]
            elems = frozenset(z)
            if elems not in groups:
                continue
            atoms = Atoms(numbers=z, scaled_positions=xyz[start:start+n],
                          cell=lattices[i], pbc=True)
            selected.append({"id":f"mp20260928-row-{i:06d}", "index":int(i),
                             "formula":atoms.get_chemical_formula(), "natoms":int(n),
                             "elements":sorted(chemical_symbols[k] for k in elems),
                             "geometry":geometry(atoms)})
    index = {str(row["index"]):digest(row["geometry"]) for row in selected}
    snapshot = digest({"dataset":MP_HASH,"selected":index})
    manifest = {"snapshot":snapshot,"dataset":MP_HASH, "source":MP_URL, "run_id":run_id,
                "systems":len(systems), "requested_subsystems":len(groups),
                "structures":len(selected), "index":index}
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"manifest.json").exists():
        raise FileExistsError("Use a new snapshot folder")
    save_json(folder/"structures.json", sorted(selected,key=lambda e:-e["natoms"]))
    save_json(folder/"manifest.json",manifest)
    print("systems:",len(systems), "subsystems:",len(groups), "reference entries:",len(selected))


def read_snapshot(folder):
    folder = Path(folder)
    meta = json.loads((folder/"manifest.json").read_text())
    rows = json.loads((folder/"structures.json").read_text())
    index = {str(row["index"]):digest(row["geometry"]) for row in rows}
    if (len(index)!=len(rows) or meta["structures"]!=len(rows)
            or digest({"dataset":meta["dataset"], "selected":index}) != meta["snapshot"]):
        raise ValueError("Reference snapshot does not match manifest")
    return meta, rows


def run_references(config, folder, checkpoint, shard, *, selected_ids=None):
    start = time.perf_counter()
    folder = Path(folder)
    meta, all_rows = read_snapshot(folder)
    _, _, _, dbpath, spec, run = input_info(config,None)
    if run != meta["run_id"]:
        raise ValueError("Candidate settings differ from snapshot")
    rank,nshards=shard
    if not 0<=rank<nshards:
        raise ValueError("Need 0 <= index < total")
    with Path(checkpoint).open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=MPA_SHA256:
            raise ValueError("Wrong model")
    model = None
    def compute(atoms):
        nonlocal model
        if model is None:
            model, _ = load_model(Path(checkpoint),spec["device"])
        return calculate(atoms,model,spec)

    dest = folder/"records"
    dest.mkdir(exist_ok=True)
    if selected_ids is not None:
        all_rows = [r for r in all_rows if r["id"] in selected_ids]
    jobs=all_rows[rank::nshards]
    with PhaseCache(dbpath) as cache:
        for pos,job in enumerate(jobs,1):
            record={key:value for key,value in job.items() if key!="geometry"}
            record.update(snapshot=meta["snapshot"], protocol_id=digest(spec))
            try:
                result=cache.evaluate(to_atoms(job["geometry"]),spec,compute,
                    snapshot=meta["snapshot"],source=job["id"],sha256=MP_HASH)
                result.pop("final_geometry")
                record.update(result)
            except UnsupportedElement as error:
                record.update(status="unsupported_element",error=str(error))
            except NotConverged as error:
                record.update(status="not_converged",error=str(error))
            except (ValueError,RuntimeError,ArithmeticError,AssertionError) as error:
                record.update(status="failed",error=str(error))
            save_json(dest/(job["id"]+".json"),record)
            print(f"{pos}/{len(jobs)}",job["id"],job["formula"],record["status"],
                  record.get("steps",record.get("error")),round(time.perf_counter()-start,1),flush=True)
