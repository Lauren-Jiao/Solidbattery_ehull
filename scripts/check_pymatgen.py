"""Independently recompute each E_hull with pymatgen from a frozen result."""
import json
from pathlib import Path
import sys
from importlib.metadata import version

from pymatgen.core import Composition
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram

root = Path(sys.argv[1])
catalog = json.loads((root/"entries.json").read_text())
observed = json.loads((root/"results.json").read_text())
entries = {}
for item in catalog["references"]+catalog["candidates"]:
    if item["status"] != "ok":
        continue
    composition = Composition(item["formula"])
    entries[item["id"]] = PDEntry(composition, item["energy_eV_per_atom"]*composition.num_atoms,
                                  name=item["id"])
errors = {}
diagrams = {}
for row in observed:
    if row["hull_status"]!="ok":
        continue
    phase=entries[row["condition_id"]]
    elements=frozenset(phase.composition.elements)
    if elements not in diagrams:
        in_scope = [p for p in entries.values() if set(p.composition.elements) <= elements]
        diagrams[elements] = PhaseDiagram(in_scope)
    _, gap = diagrams[elements].get_decomp_and_e_above_hull(phase)
    errors[row["condition_id"]] = abs(gap - row["E_hull"])
result = dict(checked=len(errors), systems=len(diagrams), pymatgen_version=version("pymatgen"),
              max_abs_error_eV_per_atom=max(errors.values()), tolerance_eV_per_atom=1e-7)
print(result)
if len(errors)!=len(observed) or result["max_abs_error_eV_per_atom"]>1e-7:
    raise RuntimeError("Incomplete or inconsistent hull")
(root/"pymatgen_check.json").write_text(json.dumps(result,indent=2)+"\n")
