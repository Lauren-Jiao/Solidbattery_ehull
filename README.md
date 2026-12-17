# Solidbattery_ehull

Screen substitutions in battery crystals and plot energy above the convex hull. A TOML file defines the parent crystal, two site groups, elements and replacement counts. The full workflow relaxes candidates and competing phases with MACE-MPA-0, caches their energies in SQLite and exports VESTA-compatible CIFs.

## 1. Install

Use Python 3.11 or later. The commands below use Bash on Linux. Clone the repository to get the source, the LiCoO₂ input and the sample results.

```bash
git clone https://github.com/Lauren-Jiao/Solidbattery_ehull.git
cd Solidbattery_ehull
```

If you downloaded the ZIP, open the extracted folder instead. Choose one of the following installation methods.

**pip** in an active virtual environment

```bash
python -m pip install .
```

**Anaconda or Miniconda** using the supplied environment file

```bash
conda env create -f environment.yml
conda activate solidbattery-ehull
```

Both methods install the tools for preparing structures and plotting existing results. Run `solidbattery-ehull --version` to check the installation.

<details>
<summary>Installing from the wheel alone</summary>

In a new working directory containing the wheel, install it and copy its examples into the current directory. Skip this step if you already have the project folder.

```bash
python -m pip install ./solidbattery_ehull-0.1.0.dev2-py3-none-any.whl
python - <<'PY'
from importlib.resources import files
from shutil import copytree
copytree(files("Solidbattery_ehull") / "examples", "examples")
PY
```

For full calculations in step 4, use `python -m pip install "./solidbattery_ehull-0.1.0.dev2-py3-none-any.whl[full]"` instead of the source install command.

</details>

## 2. Prepare LiCoO₂ structures

No GPU, model or database is needed for steps 2 and 3.

```bash
solidbattery-ehull run examples/licoo2.toml --dry-run
solidbattery-ehull generate examples/licoo2.toml --out runs/initial
```

Expect 12 atoms, 101 conditions and 95 chemical systems. Open `runs/initial/structures/01_Ca_Mg.cif` in VESTA to inspect Ca on the original Li sites and Mg on the original Co sites. Check `runs/initial/conditions.csv` for the actual percentages.

The [input file](examples/licoo2.toml) uses three Li sites (A) and three Co sites (B). Five A choices and twenty B choices give 100 combinations plus one parent control. The Li column keeps the original A atoms, so its actual A replacement is 0%.

| Edit `count_pairs` under `[[pair_scan]]` | Effect when both elements change |
| --- | --- |
| `[["all", "all"]]` | Replace all three A and all three B atoms |
| `[[1, 2]]` | Replace 1/3 of A and 2/3 of B |
| `[[1, 1], [1, 2], [2, 2]]` | Run three independent scans and plot three maps |

Each pair starts from the expanded parent. Partial substitution currently selects the first *k* matching sites. Only one ordering is evaluated per condition.

## 3. Plot the included LiCoO₂ results

The [sample CSV](examples/licoo2_sample.csv) contains the full-replacement results. Reproduce the figure below without running MACE. Use a separate plotting file to keep the original scan settings intact.

```bash
mkdir -p runs
cp examples/licoo2.toml runs/figures.toml
cat >> runs/figures.toml <<'TOML'

[plot]
vmin = 0
vmax = 300
ticks = [0, 50, 100, 150, 200, 250, 300]
TOML

solidbattery-ehull plot examples/licoo2_sample.csv \
  --config runs/figures.toml --out runs/figures
```

Columns show A elements and rows show B elements. The **0–300 meV/atom** color scale highlights differences near the hull. Values above 300 share the darkest red and retain their numeric labels. Zero is a valid result. Gray `N/A` cells indicate missing scores.

<a href="docs/licoo2-heatmap.png"><img src="docs/licoo2-heatmap-0-300-preview.png" width="520" alt="LiCoO₂ substitution heatmap with five A columns and twenty B rows. Green to red spans 0 to 300 meV per atom."></a>

Open `runs/figures/ehull_01.png` (300 dpi), `ehull_01.svg` (editable) or `ehull_01_preview.png`. To scale the colors across the entire energy range, use `--config examples/licoo2.toml` in the plot command.

## 4. Calculate a new screen

Install [PyTorch](https://pytorch.org/get-started/locally/) for your CPU or CUDA environment first if you need a specific build. The `full` extra installs the MACE and HDF5 dependencies.

```bash
python -m pip install ".[full]"
```

The two external files are separate from the Python package. Use existing copies at the paths below or download them once. The program verifies their SHA-256 checksums. The [snapshot provider](https://huggingface.co/datasets/materials-toolkits/materials-project/blob/main/README.md) advises treating this Materials Project snapshot as non-commercial unless individual licenses have been checked.

```bash
mkdir -p .cache/mace data/mp
curl -fL --retry 3 -o .cache/mace/mace-mpa-0-medium.model \
  https://huggingface.co/mace-foundations/mace-mpa-0/resolve/main/mace-mpa-0-medium.model
curl -fL --retry 3 -o data/mp/mp-2026-09-28.hdf5 \
  https://huggingface.co/datasets/materials-toolkits/materials-project/resolve/150160ba292d1f1142c1a7749b65477c490a518f/all.hdf5
```

The example uses one visible GPU and one worker, or falls back to CPU. Paths in TOML are relative to that file. To use more GPUs, adjust `gpus` under `[execution]`. Start in a new output directory.

```bash
solidbattery-ehull run examples/licoo2.toml --out runs/scan
```

To resume an interrupted run, repeat the same command with `--resume` and unchanged inputs. The first run evaluates 1,831 reference records for this example. Later runs can reuse matching structures and calculation settings from `data/phase_energies.sqlite3`.

| Output under `runs/scan/` | What to inspect |
| --- | --- |
| `analysis/summary.csv` | Actual counts and percentages, `hull_status`, decomposition and energies |
| `analysis/summary.json` | Model, convergence settings and gaps in reference coverage |
| `relax/structures/*.cif` | Relaxed structures for VESTA |
| `plots/ehull_01.png` | First heatmap generated by the run |

## 5. Post-process your own scan

Use the saved settings with the matching **analysis** CSV. The plot command reads existing results and does not run the model.

```bash
solidbattery-ehull plot runs/scan/analysis/summary.csv \
  --config runs/scan/settings.toml --out runs/replot
```

For more contrast near the hull, copy the settings and add a color scale. This changes the colors only. Values above 300 meV/atom keep their numeric labels.

```bash
cp runs/scan/settings.toml runs/plot-300.toml
cat >> runs/plot-300.toml <<'TOML'

[plot]
cmap = "RdYlGn_r"
vmin = 0
vmax = 300
ticks = [0, 50, 100, 150, 200, 250, 300]
number_format = ".1f"
TOML

solidbattery-ehull plot runs/scan/analysis/summary.csv \
  --config runs/plot-300.toml --out runs/detail
```

The equivalent Python call is

```python
from Solidbattery_ehull.plot import plot

plot("runs/scan/analysis/summary.csv", "runs/plot-300.toml", "runs/detail")
```

## Interpreting the screen

`E_hull` is in eV/atom. The heatmap uses `E_hull_meV_per_atom`. A value of zero places the structure on the computed hull for the included phases. The parent control stays in the CSV and is excluded from the grid.

The calculation treats each composition as a closed system near 0 K. The snapshot supplies structures, and [MACE-MPA-0](https://huggingface.co/mace-foundations/mace-mpa-0) supplies energies for candidates and references alike. Missing low-energy phases can lower the estimated gap. Check `empty_subsystems` and `volume_review` before interpreting a low value. Charge compensation and alternative orderings remain unchecked. The [example crystal](examples/structures/LiCoO2.cif) records its literature source.

## License

The software is available under the [MIT License](LICENSE). The external model weights and Materials Project snapshot retain their respective terms. See the [MACE-MPA-0 model card](https://huggingface.co/mace-foundations/mace-mpa-0) and the [dataset license notes](https://huggingface.co/datasets/materials-toolkits/materials-project/blob/main/README.md) before using or redistributing those files.
