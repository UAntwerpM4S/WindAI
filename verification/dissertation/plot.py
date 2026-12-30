#!/usr/bin/env python3
"""Figures from the scores of score.py, saved in verification/dissertation/figures/.

    python verification/dissertation/plot.py

    rmse.png, mae.png   RMSE and MAE against lead time, every variable
    extremes.png        RMSE and bias against lead time over the 5 % strongest winds of each cell
    bias_<var>.png      bias maps, models x leads
    rmse_diff_<var>.png maps of the RMSE differences between models
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

try:                                    # coastlines if cartopy is installed
    import cartopy.crs as ccrs
except ImportError:
    ccrs = None

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
# colour = architecture, dashed = trained with MAE, dotted = attention window 1024
STYLE = {"GraphTransformer": ("#f47230", "s", "-"), "Transformer": ("#00b894", "^", "-"),
         "GraphTransformerMAE": ("#f47230", "s", "--"), "TransformerMAE": ("#00b894", "^", "--"),
         "Transformer1024": ("#00b894", "v", ":")}
PAIRS = [("Transformer", "GraphTransformer"), ("GraphTransformerMAE", "GraphTransformer"),
         ("TransformerMAE", "Transformer"), ("TransformerMAE", "GraphTransformerMAE"),
         ("Transformer1024", "Transformer"), ("Transformer1024", "GraphTransformer")]
UNIT = {"ws10": "m/s", "ws100": "m/s", "t2m": "K", "msl": "Pa", "z_500": "m²/s²", "t_850": "K", "q_700": "g/kg"}
SCALE = {"q_700": 1000}                 # kg/kg -> g/kg
WINDS = ["ws10", "ws100"]
MAP_LEADS = [3, 12, 24, 36]
DIVERGING = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#f0f0f0", "#f47230", "#8a3208"])

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#999999", "font.size": 9, "savefig.dpi": 200})


def lines(ax, table, var, score, title):
    for m, (color, marker, dash) in STYLE.items():
        t = table[(table.model == m) & (table.variable == var)].sort_values("lead_h")
        if t.empty:
            continue
        ax.plot(t.lead_h, t[score] * SCALE.get(var, 1), color=color, marker=marker, ls=dash, lw=1.6, ms=4.5, mec="white",
                mew=0.6, label=m)
    ax.set(title=title, xlabel="Lead time (h)", ylabel=f"{'Bias' if 'bias' in score else score[:4].upper()} ({UNIT[var]})",
           xticks=range(6, 37, 6))


def maps(fields, rows, cols, lat, lon, label, path):
    """fields[row][col] on the cells, one symmetric colour scale."""
    lim = np.nanpercentile(np.abs(np.array(fields)), 99)
    proj = {"projection": ccrs.PlateCarree()} if ccrs else {}
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(2.7 * len(cols) + 0.8, 2.75 * len(rows)),
                            subplot_kw=proj, squeeze=False, layout="constrained")
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            ax = axs[i, j]
            im = ax.scatter(lon, lat, c=fields[i][j], s=0.5, marker="s", lw=0, cmap=DIVERGING, vmin=-lim, vmax=lim,
                            rasterized=True)
            if ccrs:
                ax.coastlines(resolution="50m", lw=0.5, color="#333333")
            else:
                ax.set_aspect(1 / np.cos(np.radians(lat.mean())))
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            if i == 0:
                ax.set_title(col)
            if j == 0:
                ax.text(-0.04, 0.5, row, transform=ax.transAxes, rotation=90, ha="right", va="center")
    fig.colorbar(im, ax=axs, shrink=0.7, label=label, extend="both")
    fig.savefig(path)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    table = pd.read_csv(HERE / "scores/rmse.csv")
    score = {m: xr.open_dataset(HERE / f"scores/maps_{m}.nc") for m in STYLE if m in set(table.model)}
    first = next(iter(score.values()))
    lat, lon = first.latitude.values, (first.longitude.values + 180) % 360 - 180

    for name in ("rmse", "mae"):
        fig, axs = plt.subplots(2, 4, figsize=(12, 5.6), layout="constrained")
        for ax, var in zip(axs.flat, UNIT):
            lines(ax, table, var, name, var)
        axs.flat[-1].axis("off")
        axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
        fig.savefig(OUT / f"{name}.png")
        plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(7.5, 5.8), layout="constrained")
    for i, var in enumerate(WINDS):
        lines(axs[0, i], table, var, "rmse_extreme", f"{var}, strongest 5 %")
        lines(axs[1, i], table, var, "bias_extreme", f"{var}, strongest 5 %")
    axs[0, 0].legend(frameon=False)
    fig.savefig(OUT / "extremes.png")
    plt.close(fig)

    leads = [f"+{h} h" for h in MAP_LEADS]
    for var in WINDS:
        get = lambda m, s, h: score[m][s].sel(variable=var, lead=h).values
        maps([[get(m, "bias", h) for h in MAP_LEADS] for m in score], list(score), leads, lat, lon,
             f"{var} bias, forecast − CERRA ({UNIT[var]})", OUT / f"bias_{var}.png")
        pairs = [(a, b) for a, b in PAIRS if a in score and b in score]
        if pairs:
            maps([[get(a, "rmse", h) - get(b, "rmse", h) for h in MAP_LEADS] for a, b in pairs],
                 [f"{a}\n− {b}" for a, b in pairs], leads, lat, lon, f"{var} RMSE difference ({UNIT[var]})",
                 OUT / f"rmse_diff_{var}.png")
    print("saved " + ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
