"""Development CLI for structure generation and MACE validation."""
import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path

from .structures import plan


def main():
    parser = argparse.ArgumentParser(prog="Solidbattery_ehull")
    parser.add_argument("--version", action="version", version=version("Solidbattery_ehull"))
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "generate", "check-mace"):
        cmd = commands.add_parser(name)
        cmd.add_argument("config", type=Path)
        if name == "generate":
            cmd.add_argument("--out", type=Path, required=True)
        if name == "check-mace":
            cmd.add_argument("--model", type=Path, default=Path(".cache/mace/mace-mpa-0-medium.model"))
            cmd.add_argument("--device", choices=["auto", "cpu", "cuda"])
            cmd.add_argument("--all", action="store_true", help="Include substitutions in the single-point check")
            cmd.add_argument("--out", type=Path, required=True)
    ref = commands.add_parser("cache-phases", help="Evaluate or reuse local reference CIF energies")
    ref.add_argument("config", type=Path)
    ref.add_argument("--out", type=Path, required=True, help="New directory for report and final structures")
    ref.add_argument("--database", type=Path)
    ref.add_argument("--device", choices=["auto", "cpu", "cuda"])
    ref.add_argument("--model", type=Path, default=Path(".cache/mace/mace-mpa-0-medium.model"))
    relax = commands.add_parser("relax", help="Relax candidate structures and cache successful results")
    relax.add_argument("config", type=Path)
    relax.add_argument("--out", type=Path, required=True)
    relax.add_argument("--device", choices=["auto","cpu","cuda"])
    relax.add_argument("--shard", type=int, nargs=2, default=(0,1), metavar=("INDEX","TOTAL"))
    relax.add_argument("--model", type=Path, default=Path(".cache/mace/mace-mpa-0-medium.model"))
    commands.add_parser("merge", help="Combine completed shards").add_argument("out", type=Path)
    prep = commands.add_parser("prepare-mp",help="Select relevant MP snapshot structures")
    prep.add_argument("config",type=Path)
    prep.add_argument("--file",type=Path,required=True)
    prep.add_argument("--out",type=Path,required=True)
    refs = commands.add_parser("relax-mp",help="Relax a prepared MP reference set")
    refs.add_argument("config",type=Path)
    refs.add_argument("--snapshot",type=Path,required=True)
    refs.add_argument("--shard",nargs=2,type=int,default=(0,1))
    refs.add_argument("--model", type=Path, default=Path(".cache/mace/mace-mpa-0-medium.model"))
    hull = commands.add_parser("hull", help="Calculate energy above hull in eV/atom and meV/atom")
    hull.add_argument("config",type=Path)
    hull.add_argument("--relax",type=Path,required=True)
    hull.add_argument("--snapshot",type=Path,required=True)
    hull.add_argument("--out",type=Path,required=True)
    chart = commands.add_parser("plot",help="Render a TOML-defined pair heatmap from CSV")
    chart.add_argument("csv_file",type=Path)
    chart.add_argument("--config",type=Path,required=True)
    chart.add_argument("--out",type=Path,required=True)
    run_cmd = commands.add_parser("run", help="Complete TOML-driven scan with cached references")
    run_cmd.add_argument("config", type=Path)
    run_cmd.add_argument("--out", type=Path)
    run_cmd.add_argument("--dry-run", action="store_true")
    run_cmd.add_argument("--resume", action="store_true")
    query = commands.add_parser("search",help="Search an MP snapshot or local CIF directory")
    query.add_argument("--config",type=Path,required=True)
    query.add_argument("--formula",required=True)
    query.add_argument("--select",help="Exact id from matches.csv to export as selected.cif")
    query.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.cmd == "search":
        from .search import search
        search(args.config,args.formula,args.out,args.select)
        return
    if args.cmd == "run":
        from .workflow import run
        try:
            r = run(args.config,args.out,dry_run=args.dry_run,resume=args.resume)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))
        if not args.dry_run and set(r["candidate_status"]) != {"ok"}:
            raise SystemExit(2)
        return
    if args.cmd=="plot":
        from .plot import plot
        plot(args.csv_file, args.config, args.out)
        return
    if args.cmd == "hull":
        from .hull import analyze
        analyze(args.config, args.relax, args.snapshot, args.out)
        return
    if args.cmd in ("prepare-mp","relax-mp"):
        from .snapshot import prepare, run_references
        if args.cmd=="prepare-mp":
            prepare(args.config, args.file, args.out)
        else:
            run_references(args.config, args.snapshot, args.model, args.shard)
        return
    if args.cmd in ("relax","merge"):
        from .relax import run_shard,merge
        if args.cmd=="merge":
            merge(args.out)
        else:
            run_shard(args.config,args.out,args.model,args.device,args.shard)
        return
    if args.cmd == "cache-phases":
        from .references import cache_phases
        try:
            report = cache_phases(args.config, args.out, args.model, device=args.device, database=args.database)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        print("Reference cache:", {k: report[k] for k in ("hits","computed","failed","elapsed_s")})
        print("Report:", args.out / "report.json")
        if report["failed"]:
            raise SystemExit(1)
        return
    scan = plan(args.config)
    if args.cmd == "plan":
        print(json.dumps({"sites": scan.sites, "conditions": scan.conditions}, indent=2))
    elif args.cmd == "generate":
        print(scan.export(args.out))
    else:
        from .singlepoint import MPA_SHA256, UnsupportedElement, load_model, single_point
        if scan.energy.get("backend") != "mace" or scan.energy.get("checkpoint") != "medium-mpa-0":
            parser.error("check-mace requires the MACE medium-mpa-0 preset")
        csv_out = args.out.with_suffix(".csv")
        if args.out.suffix.lower() != ".json" or args.out.exists() or csv_out.exists():
            parser.error("Select a new JSON path with an unused sibling CSV path.")
        calc, device = load_model(args.model, args.device or scan.energy.get("device", "auto"))
        results = {"model": "MACE-MPA-0", "sha256": MPA_SHA256, "device": device,
                   "dtype": "float64", "mode": "single_point",
                   "versions": {s: version(s) for s in ("torch", "ase", "mace-torch")},
                   "parent": single_point(scan.parent.copy(), calc), "conditions": []}
        if args.all:
            for row in scan.conditions:
                if row["condition_id"] == "parent":
                    continue
                try:
                    record = single_point(scan.structure(row), calc)
                except (ValueError, RuntimeError) as exc:
                    status = "unsupported_element" if isinstance(exc, UnsupportedElement) else "failed"
                    record = {"status": status, "error": str(exc), "E_hull": None,
                              "hull_status": "not_computed"}
                results["conditions"].append({**row, **record})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(results, stream, indent=2, allow_nan=False)
        parent_row = next((r for r in scan.conditions if r["condition_id"] == "parent"),
                          {"condition_id": "parent"})
        rows = [{**parent_row, **results["parent"]}, *results["conditions"]]
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with csv_out.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, keys)
            writer.writeheader()
            writer.writerows(rows)
        nfail = sum("error" in r for r in results["conditions"])
        print("Device:", device, "Parent:", results["parent"])
        print(len(results["conditions"]), "substitutions checked,", nfail, "without a result.")
        print("Single-point check only. E_hull has not been calculated.")


if __name__ == "__main__":
    main()
