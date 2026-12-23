#!/usr/bin/env python3
"""Is the farm-cell degradation a systematic OFFSET, or a genuinely worse field?

verify_scorecard.py accumulates squared errors only, so it cannot tell those apart -- and at the
15 BE farm cells they have completely different meanings. This splits the same error into

    RMSE^2 = bias^2 + CRMSE^2            bias = mean(forecast - truth), CRMSE = the centred part

WHY IT MATTERS. On the BE card, Wx25CF300_20 vs RegularWeather_20K, the winds CONVERGE with lead
(ws100 +7.9 % at 3 h -> +2.8 % at 36 h) while the mass fields DIVERGE (msl +8.6 % -> +59.0 %,
z1000 +8.0 % -> +43.9 %). Geostrophic balance ties the pressure GRADIENT to the wind, so a mass
error with structure across those cells would show up in the wind. It does not. The only shape
that fits is a near-uniform local OFFSET: it costs RMSE and produces no gradient, so it is
dynamically inert -- the cheapest distortion the optimiser could have found.

PREDICTION being tested: at 36 h the msl bias is ~1 hPa (sqrt(127^2 - 79.6^2) = 99 Pa) and the
CENTRED error is close to RegularWeather's. If instead CRMSE carries the gap, the field really is
disturbed and the offset story is wrong.

Same forecasts, same cells, same remapping as verify_scorecard -- the loaders are imported from
verify_weather exactly as that script imports them, so the sample is identical by construction.
Neither verify_scorecard nor verify_power is modified. PNG + printed numbers, no CSV.
"""

from __future__ import annotations

import multiprocessing as mp
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import netCDF4 as nc4
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from verify_weather import TRUTH_ZARR, forecast_cell_map, parse_init, select_cells, to_180

# ============================== SETTINGS ==============================
RUN       = ("Wx25CF300_20K",  Path("/mnt/weatherloss/WindPower/inference/WPDistr/Wx25CF300_20K"))
REFERENCE = ("RegularWeather", Path("/mnt/weatherloss/WindPower/inference/WPDistr/RegularWeather_20K"))

DOMAIN   = "BE"              # "BE" (15 farm cells) | "BE+UK" (172) | "all" -- the point is "BE"

PL_VARS  = ["u", "v", "z", "t", "q"]
LEVELS   = [500, 700, 850, 950, 1000]
SFC_VARS = ["t2m", "msl", "ws10", "ws100"]
# printed in full and drawn; the ones where the offset hypothesis lives
FOCUS    = ["msl", "z_1000", "z_850", "q_1000", "t2m", "ws100", "ws10", "u_1000"]
SHOW_LEADS = [3, 12, 24, 36]     # leads printed in the table; all are computed

INIT_START = pd.Timestamp("2024-08-01 00:00:00", tz="UTC")
INIT_END   = pd.Timestamp("2025-07-31 21:00:00", tz="UTC")
LEAD_HOURS = list(range(3, 37, 3))

BLOCK_INITS = 100
TMP_DIR   = None
N_WORKERS = 8
OUT_DIR   = Path("DistrFigures")
# ======================================================================

_W = {}


def _init_worker(fc_by_run, varnames, leads):
    _W.update(fc=fc_by_run, varnames=varnames, leads=leads)


def _score_file(args):
    """One forecast file -> (V,L) sum of squared errors, (V,L) SIGNED sum, (V,L) counts.

    The signed sum is the only addition over verify_scorecard's worker; everything else is
    line-for-line the same so the two scripts cannot silently disagree on the sample.
    """
    path, init_iso, label, tpath, t_index = args
    V, L = len(_W["varnames"]), len(_W["leads"])
    sse, se, n = np.zeros((V, L)), np.zeros((V, L)), np.zeros((V, L))
    init = pd.Timestamp(init_iso)
    fc = _W["fc"][label]
    truth = np.load(tpath, mmap_mode="r")

    with h5py.File(path, "r") as f:
        tv = f["time"]
        raw = nc4.num2date(tv[:], tv.attrs["units"].decode(),
                           tv.attrs.get("calendar", b"standard").decode())
        fmap = {pd.Timestamp(str(t)).tz_localize("UTC").isoformat(): j for j, t in enumerate(raw)}
        rows = []
        for k, lh in enumerate(_W["leads"]):
            vt = (init + pd.Timedelta(hours=lh)).isoformat()
            if vt in fmap and vt in t_index:
                rows.append((k, fmap[vt], t_index[vt]))
        if not rows:
            return sse, se, n
        ks, fj, tj = (np.array(c) for c in zip(*rows))

        for v, name in enumerate(_W["varnames"]):
            y = f[name][:][fj][:, fc].astype(np.float64)
            x = truth[tj, v].astype(np.float64)
            d = y - x                                   # forecast minus truth
            ok = np.isfinite(d)
            sse[v, ks] += np.where(ok, d * d, 0.0).sum(1)
            se[v, ks] += np.where(ok, d, 0.0).sum(1)
            n[v, ks] += ok.sum(1)
    return sse, se, n


def draw(stats, varnames, title, out):
    """One panel per FOCUS variable: RMSE, |bias| and CRMSE against lead, both runs."""
    vi = {v: i for i, v in enumerate(varnames)}
    keep = [v for v in FOCUS if v in vi]
    ncol = 4
    nrow = int(np.ceil(len(keep) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow), squeeze=False)
    color = {RUN[0]: "tab:red", REFERENCE[0]: "black"}
    for ax, name in zip(axs.ravel(), keep):
        i = vi[name]
        for label in (REFERENCE[0], RUN[0]):
            s = stats[label]
            ax.plot(LEAD_HOURS, s["rmse"][i], "-", color=color[label], lw=1.8,
                    label=f"{label} RMSE")
            ax.plot(LEAD_HOURS, np.abs(s["bias"][i]), "--", color=color[label], lw=1.2,
                    label=f"{label} |bias|")
            ax.plot(LEAD_HOURS, s["crmse"][i], ":", color=color[label], lw=1.2,
                    label=f"{label} CRMSE")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("lead [h]", fontsize=8)
        ax.grid(ls=":", alpha=0.5)
        ax.tick_params(labelsize=8)
    for ax in axs.ravel()[len(keep):]:
        ax.axis("off")
    axs[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {out}")


def main():
    mp.set_start_method("spawn", force=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    varnames = [f"{p}_{lev}" for p in PL_VARS for lev in LEVELS] + SFC_VARS
    runs = (RUN, REFERENCE)

    fmaps = {}
    for label, d in runs:
        m = {parse_init(f): f for f in sorted(d.glob("forecast_*.nc"))
             if INIT_START <= parse_init(f) <= INIT_END}
        print(f"{label}: {len(m)} files")
        fmaps[label] = m
    inits = sorted(set(fmaps[RUN[0]]) & set(fmaps[REFERENCE[0]]))
    if not inits:
        raise SystemExit("no init times common to both runs")
    print(f"Common inits: {len(inits)}")

    cells = select_cells(DOMAIN)
    ds = xr.open_zarr(TRUTH_ZARR, consolidated=False)
    tvars = list(ds.attrs["variables"])
    gone = [v for v in varnames if v not in tvars]
    if gone:
        raise SystemExit(f"truth zarr lacks {gone}")
    tdates = pd.to_datetime(ds["dates"].values).tz_localize("UTC")
    d2i = {d: i for i, d in enumerate(tdates)}
    vidx = [tvars.index(v) for v in varnames]
    lat = np.asarray(ds["latitudes"]).ravel()[cells]
    lon = to_180(np.asarray(ds["longitudes"]).ravel())[cells]
    fc_by_run = {label: forecast_cell_map(fmaps[label][inits[0]], lat, lon) for label, _ in runs}
    print(f"Domain: {DOMAIN} | {cells.size} cells | {len(varnames)} variables")

    blocks = [inits[i:i + BLOCK_INITS] for i in range(0, len(inits), BLOCK_INITS)]
    tmp = Path(tempfile.mkdtemp(prefix="biasvar_", dir=TMP_DIR))
    V, L = len(varnames), len(LEAD_HOURS)
    acc = {lab: {k: np.zeros((V, L)) for k in ("sse", "se", "n")} for lab, _ in runs}

    t0 = time.time()
    with Pool(N_WORKERS, initializer=_init_worker,
              initargs=(fc_by_run, varnames, LEAD_HOURS)) as pool:
        for b, blk in enumerate(blocks):
            vtimes = sorted({i + pd.Timedelta(hours=lh) for i in blk for lh in LEAD_HOURS}
                            & set(d2i))
            da = ds["data"].isel(time=[d2i[t] for t in vtimes], variable=vidx, ensemble=0)
            if DOMAIN != "all":
                da = da.isel({da.dims[-1]: cells})
            tpath = tmp / f"truth_block{b:03d}.npy"
            mm = np.lib.format.open_memmap(tpath, mode="w+", dtype=np.float32,
                                           shape=(len(vtimes), V, cells.size))
            mm[:] = da.values
            mm.flush()
            del mm
            t_index = {t.isoformat(): r for r, t in enumerate(vtimes)}
            for label, _ in runs:
                tasks = [(str(fmaps[label][i]), i.isoformat(), label, str(tpath), t_index)
                         for i in blk]
                for s, sg, m in pool.imap_unordered(_score_file, tasks, chunksize=2):
                    acc[label]["sse"] += s
                    acc[label]["se"] += sg
                    acc[label]["n"] += m
            tpath.unlink()
            done = sum(len(x) for x in blocks[:b + 1])
            el = time.time() - t0
            print(f"  block {b + 1}/{len(blocks)}: {done}/{len(inits)} | {el / 60:.1f} min, "
                  f"~{el / done * (len(inits) - done) / 60:.0f} min left", flush=True)
    ds.close()
    tmp.rmdir()

    stats = {}
    for label, _ in runs:
        a = acc[label]
        rmse = np.sqrt(a["sse"] / a["n"])
        bias = a["se"] / a["n"]
        stats[label] = {"rmse": rmse, "bias": bias,
                        "crmse": np.sqrt(np.maximum(rmse ** 2 - bias ** 2, 0.0))}
    same = np.array_equal(acc[RUN[0]]["n"], acc[REFERENCE[0]]["n"])
    print(f"\nIdentical sample in both runs (every variable x lead): {same}")

    vi = {v: i for i, v in enumerate(varnames)}
    ki = [LEAD_HOURS.index(h) for h in SHOW_LEADS if h in LEAD_HOURS]
    r, q = RUN[0], REFERENCE[0]

    print("\n" + "=" * 110)
    print(f"BIAS / CRMSE DECOMPOSITION at {DOMAIN} cells.  RMSE^2 = bias^2 + CRMSE^2")
    print(f"bias = mean(forecast - truth), so a positive bias means the forecast is too high.")
    print("=" * 110)
    hdr = "".join(f"{str(h) + 'h':>26s}" for h in SHOW_LEADS)
    print(f"{'variable':10s} {'run':16s}" + hdr)
    for name in [v for v in FOCUS if v in vi]:
        i = vi[name]
        for label in (q, r):
            s = stats[label]
            cells_ = "".join(f"  {s['rmse'][i,k]:7.3g}/{s['bias'][i,k]:+7.3g}/{s['crmse'][i,k]:7.3g}"
                             for k in ki)
            print(f"{name if label == q else '':10s} {label:16s}" + cells_)
        # how much of the EXTRA squared error is the offset?
        ex = stats[r]["rmse"][i] ** 2 - stats[q]["rmse"][i] ** 2
        db = stats[r]["bias"][i] ** 2 - stats[q]["bias"][i] ** 2
        frac = np.where(ex > 0, 100.0 * db / np.where(ex == 0, np.nan, ex), np.nan)
        print(f"{'':10s} {'-> bias share':16s}"
              + "".join(f"{frac[k]:25.0f}%" for k in ki))
    print("\n  each cell is  RMSE / bias / CRMSE  in the variable's own units.")
    print("  'bias share' = the fraction of the EXTRA squared error that the offset explains.")
    print("  ~100 % means a dynamically inert local offset; ~0 % means the field is really worse.")

    draw(stats, varnames,
         f"{r} vs {q} — {DOMAIN} cells, {len(inits)} inits: is the extra error an offset?",
         OUT_DIR / f"biasvar_{r}_vs_{q}_{DOMAIN}.png")


if __name__ == "__main__":
    main()
