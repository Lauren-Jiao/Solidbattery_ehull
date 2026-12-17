from pathlib import Path
import json

from ase.io import read
import pytest

from Solidbattery_ehull.search import search

EX = Path(__file__).resolve().parents[1] / "examples"


def test_local_match_by_ratio_and_select(tmp_path):
    out = tmp_path/"query"
    found = search(EX/"cache_phases.toml", "O2Mg2", out, select="MgO.cif#0")
    assert len(found)==1 and found[0]["id"]=="MgO.cif#0"
    assert set(read(out/"selected.cif").symbols)=={"Mg","O"}
    assert json.loads((out/"selected.json").read_text())["source_sha256"] == found[0]["source_sha256"]


def test_empty_different_from_failed(tmp_path):
    out = tmp_path/"empty"
    assert search(EX/"cache_phases.toml", "LiCoO2", out)==[]
    assert len((out/"matches.csv").read_text().splitlines())==1
    with pytest.raises(ValueError, match="No matching"):
        search(EX/"cache_phases.toml","CaO",tmp_path/"wrong",select="MgO.cif#0")
    bad = tmp_path/"cfg.toml"
    bad.write_text('[reference]\nsource="local"\ndirectory="missing"\n')
    with pytest.raises(FileNotFoundError):
        search(bad,"CaO",tmp_path/"missing")


def test_mp_snapshot_preserves_full_cell(tmp_path,monkeypatch):
    h5py = pytest.importorskip("h5py")
    import hashlib
    import numpy as np
    path = tmp_path/"mp.h5"
    with h5py.File(path,"w") as h:
        h["num_atoms"]=[2,4,3]
        h["ptr"]=[0,2,6]
        h["z"]=[8,12,12,12,8,8,12,8,8]
        h["lattice"]=[5*np.eye(3)]*3
        h["x"]=np.array([[i/10]*3 for i in range(9)])
    from importlib import import_module
    monkeypatch.setattr(import_module("Solidbattery_ehull.search"),"MP_HASH",
                        hashlib.sha256(path.read_bytes()).hexdigest())
    config=tmp_path/"config.toml"
    config.write_text('[reference]\nsource="mp_snapshot"\nfile="mp.h5"\n')
    out = tmp_path/"out"
    rows=search(config,"MgO",out,"mp20260928-row-000001")
    assert [r["natoms"] for r in rows]==[2,4]
    assert len(read(out/"selected.cif"))==4
