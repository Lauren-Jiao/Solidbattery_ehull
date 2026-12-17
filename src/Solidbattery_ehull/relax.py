"""Restartable relaxation of TOML candidate scans, sharded across visible GPUs."""
import csv
import hashlib
import json
import os
import time
import tomllib
from collections import Counter
from pathlib import Path

from ase.io import write

from .phase_cache import PhaseCache, digest, to_atoms
from .references import calculate, protocol, NotConverged
from .singlepoint import MPA_SHA256, UnsupportedElement, load_model
from .structures import plan


def save_json(path, data):
    tmp = path.with_name(path.name + f".{os.getpid()}.part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def input_info(config, device):
    config = Path(config).resolve()
    with config.open("rb") as f:
        cfg = tomllib.load(f)
    spec = protocol(cfg["energy"], device or cfg["energy"].get("device", "auto"))
    if spec["mode"] != "relax":
        raise ValueError('Use mode = "relax" for candidate relaxation')
    source = (config.parent / cfg["host"]["path"]).resolve()
    db = (config.parent / cfg["cache"]["database"]).resolve()
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    run = digest({"config":cfg, "host_sha256":sha, "protocol":spec})
    return plan(config), source, sha, db, spec, run


def run_shard(config, out, checkpoint, device=None, shard=(0,1)):
    start = time.perf_counter()
    index, total = shard
    if not 0 <= index < total:
        raise ValueError("Need 0 <= index < total")
    scan, source, sha, dbpath, spec, run = input_info(config, device)
    with Path(checkpoint).open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != MPA_SHA256:
            raise ValueError("Unexpected MACE-MPA-0 checkpoint SHA256")
    out = Path(out)
    (out / "records").mkdir(parents=True, exist_ok=True)
    (out / "structures").mkdir(exist_ok=True)
    metadata = out / "run.json"
    if metadata.exists() and json.loads(metadata.read_text())["run_id"] != run:
        raise ValueError("Different settings in output directory. Choose a new path.")
    save_json(metadata,dict(run_id=run,config=str(Path(config).resolve()),host_sha256=sha,
                           source=str(source),database=str(dbpath),count=len(scan.conditions),
                           protocol=spec,protocol_id=digest(spec)))
    model = None
    def compute(atoms):
        nonlocal model
        if model is None:
            model, _ = load_model(Path(checkpoint), spec["device"])
        return calculate(atoms,model,spec)

    tasks = scan.conditions[index::total]
    summary = Counter()
    with PhaseCache(dbpath) as cache:
        for pos,row in enumerate(tasks,1):
            t0=time.perf_counter()
            cid=row["condition_id"]
            record=dict(**row,run_id=run,protocol_id=digest(spec), E_hull=None, hull_status="not_computed")
            try:
                result=cache.evaluate(scan.structure(row),spec,compute,snapshot=run,
                                      source=f"{source}#{cid}",sha256=sha)
                final = to_atoms(result.pop("final_geometry"))
                path = Path("structures") / (cid+".cif")
                write(out / path, final, format="cif")
                record.update(result,relaxed_cif=str(path),volume_A3=final.get_volume())
            except UnsupportedElement as exc:
                record.update(status="unsupported_element",error=str(exc))
            except NotConverged as exc:
                record.update(status="not_converged",error=str(exc))
            except (RuntimeError,ValueError,ArithmeticError) as exc:
                record.update(status="failed",error=str(exc))
            record["seconds"]=round(time.perf_counter()-t0,3)
            save_json(out / "records" / (cid+".json"),record)
            summary[record["status"]]+=1
            print(f"{index}/{total} {pos}/{len(tasks)} {cid}",record["status"],
                  record.get("steps",record.get("error")), "hit" if record.get("cache_hit") else "",
                  record["seconds"],flush=True)
    print("Finished",dict(summary),round(time.perf_counter()-start,2),"seconds",flush=True)
    if total == 1:
        merge(out)


def merge(out):
    out = Path(out)
    meta = json.loads((out/"run.json").read_text())
    rows = [json.loads(p.read_text()) for p in sorted((out/"records").glob("*.json"))]
    if len(rows)!=meta["count"] or any(r["run_id"]!=meta["run_id"] for r in rows):
        raise ValueError(f"Records incomplete or incompatible: {len(rows)}/{meta['count']}")
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with (out/"results.csv").open("w",newline="", encoding="utf-8") as fh:
        writer=csv.DictWriter(fh,keys)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"count":len(rows),"status":dict(Counter(r["status"] for r in rows)),
               "cache_hits":sum(bool(r.get("cache_hit")) for r in rows)}
    save_json(out/"summary.json",summary)
    print(summary)
    return summary
