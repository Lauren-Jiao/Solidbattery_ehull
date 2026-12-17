"""Count-based, two-sublattice screening. One reproducible ordering per condition."""
import csv
import itertools
import json
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ase import Atoms
from ase.data import atomic_numbers
from ase.io import read, write


def resolve_count(value, size: int) -> int:
    if size <= 0:
        raise ValueError("No matching sites in the expanded parent")
    if value == "all":
        return size
    if type(value) is not int or not 0 <= value <= size:
        raise ValueError(f"Expected an integer in [0, {size}] or 'all', got {value!r}")
    return value


@dataclass
class Plan:
    parent: Atoms
    conditions: list[dict]
    sites: dict[str, list[int]]
    energy: dict

    def structure(self, row: dict) -> Atoms:
        """Apply both substitutions to a new copy using frozen parent indices."""
        atoms = self.parent.copy()
        for axis, ids in self.sites.items():
            for i in ids[:row[f"n_replaced_{axis}"]]:
                atoms[i].symbol = row[f"element_{axis}"]
        # Input CIF metadata still describes the original occupancies and symmetry.
        return Atoms(atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc)

    def export(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        index = out / "conditions.csv"
        if index.exists() or (out / "structures").exists():
            raise FileExistsError(f"Choose a new output directory: {out}")
        (out / "structures").mkdir()
        rows = []
        for row in self.conditions:
            atoms = self.structure(row)
            relative = Path("structures") / (row["condition_id"] + ".cif")
            write(out / relative, atoms, format="cif")
            check = read(out / relative)
            if Counter(check.symbols) != Counter(atoms.symbols):
                raise ValueError(f"CIF composition mismatch: {relative}")
            rows.append({**row, "initial_cif": str(relative)})
        with index.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (out / "parent_sites.json").write_text(json.dumps(self.sites, indent=2) + "\n")
        return index


def plan(config: str | Path) -> Plan:
    path = Path(config)
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    scan, = cfg["pair_scan"]
    setup = cfg["generation"]
    if cfg["host"]["source"] != "local":
        raise ValueError("This first version reads a server-side CIF")
    host = read(path.parent / cfg["host"]["path"])
    for occ in host.info.get("occupancy", {}).values():
        if len(occ) != 1 or abs(sum(occ.values()) - 1) > 1e-7:
            raise ValueError("An ordered, fully occupied parent is required")
    repeat = setup.get("supercell", [1, 1, 1])
    if len(repeat) != 3 or any(type(n) is not int or n < 1 for n in repeat):
        raise ValueError("supercell must contain three positive integers")
    parent = host.repeat(repeat)
    symbols = parent.get_chemical_symbols()
    sites, originals, choices = {}, {}, {}
    for axis in ("a", "b"):
        selector = cfg["site_groups"][scan[f"site_{axis}"]]["selector"]
        if set(selector) != {"element"}:
            raise ValueError("Only element selectors are implemented")
        source = originals[axis] = selector["element"]
        sites[axis] = [i for i, element in enumerate(symbols) if element == source]
        if not sites[axis]:
            raise ValueError(f"No {source} sites found")
        options = choices[axis] = scan[f"elements_{axis}"]
        if not options or len(set(options)) != len(options) or any(
            el not in atomic_numbers or el == "X" for el in options
        ):
            raise ValueError(f"Invalid or repeated element in {options!r}")
    if set(sites["a"]) & set(sites["b"]):
        raise ValueError("Overlapping sublattices")

    rows = []
    def add(identifier, elements, requests):
        row = {"condition_id": identifier}
        counts = Counter(symbols)
        for axis, el, request in zip(("a", "b"), elements, requests, strict=True):
            n = len(sites[axis])
            selected = resolve_count(request, n)
            source = originals[axis]
            k = selected if el != source else 0
            counts[source] -= k
            counts[el] += k
            row.update({
                f"element_{axis}": el, f"count_{axis}": request,
                f"n_sites_{axis}": n, f"n_selected_{axis}": selected,
                f"n_replaced_{axis}": k, f"x_{axis}_actual": k / n,
                f"pct_{axis}_actual": 100 * k / n,
                f"occupancy_{axis}": 1.0 if source == el else k / n,
            })
        row["cell_formula"] = "".join(
            el + (str(n) if n > 1 else "") for el, n in sorted(counts.items()) if n
        )
        row["charge_status"] = "unchecked"
        rows.append(row)

    if not scan["count_pairs"]:
        raise ValueError("At least one count pair is required")
    for batch, pair in enumerate(scan["count_pairs"], 1):
        for b, a in itertools.product(choices["b"], choices["a"]):
            add(f"{batch:02d}_{a}_{b}", (a, b), pair)
    if setup.get("include_parent", False):
        add("parent", (originals["a"], originals["b"]), (0, 0))
    return Plan(parent, rows, sites, cfg.get("energy", {}))
