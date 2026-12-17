import csv
from pathlib import Path
import tomllib
import numpy as np
import pytest

from Solidbattery_ehull import run
from Solidbattery_ehull.plot import panels, plot, matrix, METRIC

EX = Path(__file__).resolve().parents[1]/"examples"


def test_example_figure(tmp_path):
    cfg = tomllib.loads((EX/"ab_plot.toml").read_text())
    with (EX/"ab_reference.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    name,z,_ = panels(rows,cfg)[0]
    assert z.shape == (4,6)
    assert np.isnan(z[1,4]) and np.isfinite(z).sum()==23 and np.sum(z==0)==3
    assert z[2,5] == 81 and z[-1,-1] == 80
    plot(EX/"ab_reference.csv", EX/"ab_plot.toml", tmp_path)
    assert (tmp_path/(name+".png")).is_file() and (tmp_path/(name+".svg")).is_file()


def test_count_facets_and_missing():
    cfg = tomllib.loads((EX/"run.toml").read_text())
    cfg["pair_scan"][0]["count_pairs"] = [[1,2],[2,2]]
    base = dict(element_a="Li",element_b="Be",protocol_id="xyz",run_id="run",
                snapshot="ref",model="test",count_b="2",hull_status="ok")
    rows = [dict(base,condition_id="01_Li_Be",count_a="1",E_hull_meV_per_atom="1.5"),
            dict(base,condition_id="02_Li_Be",count_a="2",E_hull_meV_per_atom="0")]
    figures = panels(rows,cfg)
    assert len(figures)==2 and figures[0][1].shape==(20,5)
    assert figures[0][1][0,0]==1.5 and figures[1][1][0,0]==0
    assert np.isnan(figures[1][1][2,2])
    rows[0]["hull_status"]="incomplete_reference"
    assert np.isnan(panels(rows,cfg)[0][1][0,0])
    rows[1]["protocol_id"] = "mixed"
    with pytest.raises(ValueError):
        panels(rows,cfg)


def test_dry_run_does_not_need_model(tmp_path):
    info = run(EX/"run.toml",out=tmp_path/"unused",dry_run=True)
    assert info["natoms"]==12 and info["conditions"]==101 and info["systems"]==95
    assert info["groups"]["b"]["minimum_pct"]==pytest.approx(100/3)
    assert not (tmp_path/"unused").exists()
