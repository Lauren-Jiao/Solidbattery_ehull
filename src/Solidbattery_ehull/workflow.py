"""Non-interactive, file-driven workflow. GPU indices respect CUDA_VISIBLE_DEVICES."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib

from .hull import analyze
from .plot import plot
from .relax import input_info, merge, save_json
from .snapshot import prepare, read_snapshot
from .structures import plan


def devices(settings, device):
    if device == "cpu":
        return [None]
    import torch
    n = torch.cuda.device_count()
    count = settings.get("gpus", 1)
    workers = settings.get("workers_per_gpu", 1)
    if type(count) is not int or not (0 < count <= n) or type(workers) is not int or workers < 1:
        raise ValueError(f"Invalid GPU allocation, {n} visible devices")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = [s.strip() for s in visible.split(",")] if visible else list(map(str, range(n)))
    return ids[:count] * workers


def launch(command, args, gpu_ids, logdir):
    logdir.mkdir(exist_ok=True, parents=True)
    procs = []
    try:
        for i, card in enumerate(gpu_ids):
            env = {**os.environ, "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1",
                   "MKL_NUM_THREADS":"1"}
            if card is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(card)
            log = logdir / f"{command}-{i}.log"
            cmd = [sys.executable, "-m", "Solidbattery_ehull.cli", command, *map(str, args),
                   "--shard", str(i), str(len(gpu_ids))]
            with log.open("a") as f:
                procs.append(subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                              stdin=subprocess.DEVNULL, env=env))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f"{command} failed. See {logdir} for worker logs.")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait()


def run(config, out=None, *, dry_run=False, resume=False):
    """Run candidate generation, relaxation, reference selection, hull and plots."""
    start = time.perf_counter()
    config = Path(config).resolve()
    cfg = tomllib.loads(config.read_text())
    scan = plan(config)
    info = dict(natoms=len(scan.parent), conditions=len(scan.conditions),
                groups={key:{"indices":sites, "minimum_pct":100/len(sites)}
                        for key,sites in scan.sites.items()},
                systems=len({frozenset(scan.structure(r).numbers) for r in scan.conditions}))
    if dry_run:
        print(json.dumps(info, indent=2))
        return info
    if out is None:
        raise ValueError("--out is required for a real calculation")
    opts = cfg.get("execution", {})
    if cfg.get("reference",{}).get("source") != "mp_snapshot":
        raise ValueError("Use the mp_snapshot source for a complete screening run")
    mp_file = (config.parent / cfg["reference"]["file"]).resolve()
    checkpoint = (config.parent / opts["model_path"]).resolve()
    _, _, _, _, spec, run_id = input_info(config, None)
    out = Path(out).resolve()
    if out.exists() and not resume:
        raise FileExistsError("Use --resume or a different output folder")
    job_file = out/"job.json"
    if out.exists() and (not job_file.exists() or json.loads(job_file.read_text())["run_id"] != run_id):
        raise ValueError("Unrecognized folder, changed configuration or incompatible protocol")
    result = out/"analysis"
    if (result/"summary.json").is_file():
        previous = json.loads((result/"summary.json").read_text())
        if previous["run_id"] != run_id:
            raise ValueError("Inconsistent analysis metadata")
        if set(previous["candidate_status"]) == {"ok"}:
            plot(result/"summary.csv", config, out/"plots")
            print("Completed result", result/"summary.csv")
            return previous
    cards = devices(opts,spec["device"])
    for p in (mp_file, checkpoint):
        if not p.is_file():
            raise FileNotFoundError(p)
    out.mkdir(parents=True,exist_ok=True)
    save_json(job_file,dict(info,run_id=run_id,protocol=spec,config=str(config)))
    (out/"settings.toml").write_bytes(config.read_bytes())
    refs, relax = out/"mp", out/"relax"
    if not (refs/"manifest.json").is_file():
        prepare(config,mp_file,refs)
    meta, _ = read_snapshot(refs)
    if meta["run_id"] != run_id:
        raise ValueError("Reference manifest from a different run")
    print(f"Starting {info['conditions']} candidates and {meta['structures']} reference structures "
          f"with {len(cards)} worker(s)",flush=True)
    common = [config, "--model", checkpoint]
    launch("relax", [*common,"--out",relax], cards[:len(scan.conditions)], out/"logs")
    merge(relax)
    launch("relax-mp", [*common,"--snapshot",refs], cards, out/"logs")
    tmp = out / ("analysis-" + str(time.time_ns()))
    analyze(config,relax,refs,tmp)
    if result.exists():
        result.rename(out/("previous-analysis-"+str(time.time_ns())))
    tmp.rename(result)
    plot(result/"summary.csv",config,out/"plots")
    report = json.loads((result/"summary.json").read_text())
    print("Wrote", result/"summary.csv", "in", round(time.perf_counter()-start,1), "s")
    return report
