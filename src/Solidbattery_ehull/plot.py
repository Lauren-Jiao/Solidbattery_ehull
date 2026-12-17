"""Offline pair heatmaps, one panel per requested count pair."""
import csv
import math
import re
import tomllib
from pathlib import Path

import numpy as np

METRIC = "E_hull_meV_per_atom"


def ion(s):
    return re.sub(r"(\d+[+-])$", lambda m: m[0].translate(
        str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")), s)


def matrix(rows, options):
    a, b = options["x_order"], options["y_order"]
    z = np.full((len(b),len(a)), np.nan)
    used = set()
    for r in rows:
        i = b.index(r[options["y"]])
        j = a.index(r[options["x"]])
        if (i,j) in used:
            raise ValueError("Duplicate pair within a facet")
        used.add((i,j))
        raw = r[options.get("metric", METRIC)]
        if raw in ("", None, "N/A") or r.get("hull_status","ok") != "ok":
            continue
        v = float(raw)
        if v < 0 or not np.isfinite(v):
            raise ValueError("Invalid E_hull")
        z[i,j] = v
    return z


def panels(rows, cfg):
    """Reproduce the supplied figure separately from production values."""
    rows = [r for r in rows if r.get("condition_id") != "parent"]
    if not rows:
        raise ValueError("No pairs to plot")
    if "pair_scan" not in cfg:
        opt = cfg["plot"]
        if any(r.get("data_origin") != "figure_example" for r in rows):
            raise ValueError("Use scan TOML for computed values")
        return [("ab_reference", matrix(rows,opt),opt)]
    for field in ("protocol_id","run_id","snapshot","model"):
        if len({r[field] for r in rows}) != 1 or not rows[0][field]:
            raise ValueError(f"Inconsistent {field}")
    scan, = cfg["pair_scan"]
    a, b = scan["elements_a"], scan["elements_b"]
    opt = {"x":"element_a","y":"element_b","x_order":a,"y_order":b,
           "x_label":"A","y_label":"B", "na_color":"#d6dbe0","number_format":".1f"}
    for k in ("cmap","vmin","vmax","ticks","number_format","na_color","na_label"):
        if k in cfg.get("plot",{}):
            opt[k] = cfg["plot"][k]
    expected = {f"{i:02d}_{x}_{y}" for i in range(1,len(scan["count_pairs"])+1) for x in a for y in b}
    if not {r["condition_id"] for r in rows} <= expected:
        raise ValueError("Unexpected scan conditions")
    orig_a, orig_b = (cfg["site_groups"][scan[k]]["selector"]["element"] for k in ("site_a","site_b"))
    opt["x_label"] = f"A site ({orig_a})"
    opt["y_label"] = f"B site ({orig_b})"
    out = []
    for i, pair in enumerate(scan["count_pairs"],1):
        group = [r for r in rows if r["condition_id"].startswith(f"{i:02d}_")]
        if any([str(v) for v in pair] != [r["count_a"],r["count_b"]] for r in group):
            raise ValueError("Requested counts differ from scan")
        label = f"A = {pair[0]}   ·   B = {pair[1]}"
        if orig_a in a:
            label += f"   ·   {orig_a} column retains {orig_a}"
        parent = Path(cfg['host']['path']).stem
        if parent == "LiCoO2":
            parent = "LiCoO₂"
        header = f"{parent}   /   {rows[0]['model']}"
        if rows[0].get("cell_formula"):
            from ase.formula import Formula
            atoms = len(Formula(rows[0]["cell_formula"]))
            label = f"{atoms} atoms   ·   " + label
        opts = dict(opt, header=header, subtitle=label)
        if "La" in b and "Ba" in b and b.index("La")==b.index("Ba")+1:
            opts["split"] = b.index("La")
        out.append((f"ehull_{i:02d}", matrix(group,opts), opts))
    return out


def ink(rgb):
    c = np.asarray(rgb[:3])
    linear = np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
    return "white" if linear @ [.2126,.7152,.0722] < .18 else "#101419"


def render(z, opt, path, common_max):
    import matplotlib.pyplot as plt
    from matplotlib import colors
    ny,nx = z.shape
    title = opt.get("header")
    gridw, gridh = max(4.4, nx*.96), max(1.75, ny*(.39 if ny>8 else .61))
    top = 1.12 if title else .18
    w,h = gridw+2.35, gridh+top+.93
    fig = plt.figure(figsize=(w,h),facecolor="white")
    ax = fig.add_axes([1.08/w,.78/h,gridw/w,gridh/h])
    cb = fig.add_axes([(1.08+gridw+.14)/w,.78/h,.15/w,gridh/h])
    lo,hi = opt.get("vmin",0.),opt.get("vmax",common_max)
    if hi <= lo:
        raise ValueError("Invalid color range")
    norm = colors.Normalize(lo,hi)
    cmap = plt.get_cmap(opt.get("cmap","RdYlGn_r")).with_extremes(bad=opt.get("na_color","#d6dbe0"))
    mesh = ax.pcolormesh(np.ma.masked_invalid(z),edgecolors="#17212a",linewidth=.52,
                         cmap=cmap,norm=norm,shading="flat")
    ax.set(ylim=(ny,0),xlim=(0,nx))
    if opt.get("split"):
        ax.axhline(opt["split"],color="#090b0e",linewidth=1.9)
    for (i,j),v in np.ndenumerate(z):
        na = not np.isfinite(v)
        t = opt.get("na_label","N/A") if na else format(v,opt["number_format"])
        if not na and title:
            if v == 0:
                t = "0"
            elif float(t) == 0:
                t = "<0.1" if opt["number_format"]==".1f" else "<1"
        ax.text(j+.5,i+.5,t,ha="center",va="center",fontsize=10.2,
                color=ink(cmap(norm(v))),fontweight="normal")
    ax.set_xticks(np.arange(nx)+.5,[ion(v) for v in opt["x_order"]])
    ax.set_yticks(np.arange(ny)+.5,[ion(v) for v in opt["y_order"]])
    ax.tick_params(length=0,pad=7,labelsize=11)
    ax.set_xlabel(opt["x_label"],fontweight="bold",fontsize=12,labelpad=7)
    ax.set_ylabel(opt["y_label"],fontweight="bold",fontsize=12,labelpad=12,
                  rotation=90 if title else 0,va="center")
    if title:
        fig.text(1.08/w,1-.36/h,title,fontsize=16,fontweight="bold",ha="left",va="center")
        fig.text(1.08/w,1-.73/h,opt["subtitle"],fontsize=10,color="#354550",va="center")
    extend = {(False,False):"neither",(True,False):"min",(False,True):"max",(True,True):"both"}
    c = fig.colorbar(mesh,cax=cb,ticks=opt.get("ticks"),extend=extend[(np.any(z<lo),np.any(z>hi))])
    c.set_label(r"$E_{\mathrm{hull}}$ (meV/atom)",rotation=270,labelpad=17,fontsize=11)
    c.ax.tick_params(labelsize=9,length=3,width=.6)
    c.outline.set_linewidth(.55)
    for ext,dpi in ((".svg",300),(".png",300),("_preview.png",110)):
        fig.savefig(str(path)+ext,dpi=dpi,facecolor="white",bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def plot(csv_file, config, out):
    import matplotlib as mpl
    with Path(csv_file).open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    figs = panels(rows,tomllib.loads(Path(config).read_text()))
    vmax = max((float(v) for _,z,_ in figs for v in z.flat if np.isfinite(v)),default=0.)
    step = 10**max(0,math.floor(math.log10(max(vmax,1)))-1)
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    with mpl.rc_context({"svg.fonttype":"none","font.family":"DejaVu Sans"}):
        for name,z,options in figs:
            render(z, options, out/name,max(1,math.ceil(vmax / step)*step))
            print(out/(name+".png"), int(np.isfinite(z).sum()), "of", z.size)
