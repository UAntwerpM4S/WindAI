#!/usr/bin/env python3
"""Is the farm-cell wind bias LOCAL, or does the whole domain run slow?

verify_biasvar.py found that at the 15 BE farm cells the direct head's ws100 has the SAME centred
error as the weather model (CRMSE 1.66 vs 1.68 at 36 h) and an extra -0.14 m/s low bias. Two
readings, with opposite consequences:

  LOCAL   the model learned a downward adjustment where it is trained on measured power -- what a
          model learning wake-reduced EFFECTIVE wind must look like, since CERRA at 5.5 km cannot
          resolve wakes and overstates what the turbines see. Then the "+2.8 % farm ws100" on the
          scorecard is evidence, not damage.
  GLOBAL  the model is simply a slower wind model everywhere, and the farm number is unremarkable.

This settles it by scoring bias in one pass over every cell, binned by DISTANCE FROM THE FARMS:

    BE farm cells -> BE+UK farm cells -> a near ring -> a far ring -> everything else

If the bias is a step at the farm cells and ~flat outside, it is local and learned. If it decays
smoothly with distance it is the processor's 8-layer receptive field leaking (~110 km/step), and
if it is flat everywhere the wake story is wrong.

Same loaders as verify_scorecard/verify_biasvar, so the cells, remapping and sample are identical
by construction. Neither verify_scorecard nor verify_power is modified. PNG + printed numbers.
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
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from verify_weather import TRUTH_ZARR, forecast_cell_map, parse_init, select_cells, to_180

# ============================== SETTINGS ==============================
RUN       = ("Wx25CF300_20K",  Path("/mnt/weatherloss/WindPower/inference/WPDistr/Wx25CF300_20K"))
REFERENCE = ("RegularWeather", Path("/mnt/weatherloss/WindPower/inference/WPDistr/RegularWeather_20K"))

# few variables on purpose: the whole domain is 72 668 cells, and the wind is the question.
VARS  = ["ws100", "ws10", "u_1000", "v_1000", "msl", "t2m"]
RINGS = [25.0, 75.0, 200.0]   # km from the nearest BE farm cell; bins are (0,25], (25,75], (75,200], >200

INIT_START = pd.Timestamp("2024-08-01 00:00:00", tz="UTC")
INIT_END   = pd.Timestamp("2025-07-31 21:00:00", tz="UTC")
LEAD_HOURS = list(range(3, 37, 3))
SHOW_LEADS = [3, 12, 24, 36]

BLOCK_INITS = 100
TMP_DIR   = None
N_WORKERS = 8
OUT_DIR   = Path("DistrFigures")
# ======================================================================

_W = {}


def _init_worker(fc_by_run, varnames, leads, onehot):
    _W.update(fc=fc_by_run, varnames=varnames, leads=leads, oh=onehot)


def _score_file(args):
    """One forecast file -> (V,L,G) squared-error sum, signed sum and count, by cell GROUP."""
    path, init_iso, label, tpath, t_index = args
    oh = _W["oh"]                                   # (C, G) 0/1 group membership
    V, L, G = len(_W["varnames"]), len(_W["leads"]), oh.shape[1]
    sse, se, n = (np.zeros((V, L, G)) for _ in range(3))
    init = pd.Timestamp(init_iso)
    fc = _W["fc"][label]
    truth = np.load(tpath, mmap_mode="r")

    with h5py.File(path, "r") as f:
        tv = f["time"]
        raw = nc4.num2date(tv[:], tv.attrs["units"].decode(),
                           tv.attrs.get("calendar", b"standard").decode())
        fmap = {pd.Timestamp(str(t)).tz_localize("UTC").isoformat(): j for j, t in enumerate(raw)}
        rows = [(k, fmap[vt], t_index[vt]) for k, lh in enumerate(_W["leads"])
                for vt in [(init + pd.Timedelta(hours=lh)).isoformat()]
                if vt in fmap and vt in t_index]
        if not rows:
            return sse, se, n
        ks, fj, tj = (np.array(c) for c in zip(*rows))

        for v, name in enumerate(_W["varnames"]):
            y = f[name][:][fj][:, fc].astype(np.float64)
            x = truth[tj, v].astype(np.float64)
            d = y - x
            ok = np.isfinite(d)
            dz = np.where(ok, d, 0.0)
            sse[v, ks] += (dz * dz) @ oh          # (rows, G)
            se[v, ks] += dz @ oh
            n[v, ks] += ok.astype(np.float64) @ oh
    return sse, se, n


def main():
    mp.set_start_method("spawn", force=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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

    # ---- every cell, then grouped by distance from the BE farm cells ----
    cells = select_cells("all")
    be = select_cells("BE")
    uk = select_cells("BE+UK")
    ds = xr.open_zarr(TRUTH_ZARR, consolidated=False)
    tvars = list(ds.attrs["variables"])
    gone = [v for v in VARS if v not in tvars]
    if gone:
        raise SystemExit(f"truth zarr lacks {gone}")
    tdates = pd.to_datetime(ds["dates"].values).tz_localize("UTC")
    d2i = {d: i for i, d in enumerate(tdates)}
    vidx = [tvars.index(v) for v in VARS]
    lat = np.asarray(ds["latitudes"]).ravel()
    lon = to_180(np.asarray(ds["longitudes"]).ravel())

    ck = np.cos(np.radians(float(lat[be].mean())))
    dist, _ = cKDTree(np.c_[lon[be] * ck, lat[be]]).query(np.c_[lon * ck, lat], k=1)
    dist_km = dist * 111.195                       # degrees -> km, cos-lat already applied to lon

    grp = np.full(cells.size, len(RINGS) + 1, dtype=int)   # default: the far field
    for gi, edge in reversed(list(enumerate(RINGS))):
        grp[dist_km <= edge] = gi + 1
    # UK farm cells are TRAINED, so they belong in no ring: London Array is ~100 km from the
    # BOZ and would otherwise contaminate the 75-200 km bin with cells that carry a power
    # target and therefore show the very adjustment this test is trying to isolate.
    grp[uk] = -1
    grp[be] = 0                                     # the 15 BE cells win over everything
    names = (["BE farms (15)"]
             + [f"<={RINGS[0]:.0f} km"]
             + [f"{RINGS[i-1]:.0f}-{RINGS[i]:.0f} km" for i in range(1, len(RINGS))]
             + [f">{RINGS[-1]:.0f} km"])
    G = len(names)
    keep = grp >= 0
    onehot = np.zeros((cells.size, G))
    onehot[np.arange(cells.size)[keep], grp[keep]] = 1.0
    print("\ncell groups (distance from the nearest BE farm cell):")
    for g, nm in enumerate(names):
        print(f"  {g}  {nm:24s} {int(onehot[:, g].sum()):7d} cells")
    print(f"     {'UK farm cells (dropped)':24s} {int((~keep).sum()):7d} cells")

    fc_by_run = {label: forecast_cell_map(fmaps[label][inits[0]], lat, lon) for label, _ in runs}

    blocks = [inits[i:i + BLOCK_INITS] for i in range(0, len(inits), BLOCK_INITS)]
    tmp = Path(tempfile.mkdtemp(prefix="biasring_", dir=TMP_DIR))
    V, L = len(VARS), len(LEAD_HOURS)
    acc = {lab: {k: np.zeros((V, L, G)) for k in ("sse", "se", "n")} for lab, _ in runs}

    t0 = time.time()
    with Pool(N_WORKERS, initializer=_init_worker,
              initargs=(fc_by_run, VARS, LEAD_HOURS, onehot)) as pool:
        for b, blk in enumerate(blocks):
            vtimes = sorted({i + pd.Timedelta(hours=lh) for i in blk for lh in LEAD_HOURS}
                            & set(d2i))
            da = ds["data"].isel(time=[d2i[t] for t in vtimes], variable=vidx, ensemble=0)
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
            print(f"  block {b + 1}/{len(blocks)}: {done}/{len(inits)} | {el/60:.1f} min, "
                  f"~{el/done*(len(inits)-done)/60:.0f} min left", flush=True)
    ds.close()
    tmp.rmdir()

    stats = {}
    for label, _ in runs:
        a = acc[label]
        rmse = np.sqrt(a["sse"] / a["n"])
        bias = a["se"] / a["n"]
        stats[label] = {"rmse": rmse, "bias": bias,
                        "crmse": np.sqrt(np.maximum(rmse ** 2 - bias ** 2, 0.0))}
    print(f"\nIdentical sample in both runs: "
          f"{np.array_equal(acc[RUN[0]]['n'], acc[REFERENCE[0]]['n'])}")

    r, q = RUN[0], REFERENCE[0]
    ki = [LEAD_HOURS.index(h) for h in SHOW_LEADS if h in LEAD_HOURS]
    for v, name in enumerate(VARS):
        print("\n" + "=" * 104)
        print(f"{name}  BIAS (forecast - truth), by distance from the BE farm cells")
        print("=" * 104)
        print(f"{'group':24s} {'cells':>7s} {'run':16s}" + "".join(f"{str(h)+'h':>11s}" for h in SHOW_LEADS))
        for g, nm in enumerate(names):
            for label in (q, r):
                print(f"{nm if label == q else '':24s} {int(onehot[:,g].sum()) if label == q else '':>7} "
                      f"{label:16s}" + "".join(f"{stats[label]['bias'][v,k,g]:11.4f}" for k in ki))
            dl = stats[r]["bias"][v, :, g] - stats[q]["bias"][v, :, g]
            print(f"{'':24s} {'':>7} {'-> difference':16s}" + "".join(f"{dl[k]:11.4f}" for k in ki))

    # ---- figure: bias difference against distance group, per lead ----
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), squeeze=False)
    for ax, (v, name) in zip(axs.ravel(), enumerate(VARS)):
        for k, h in zip(ki, SHOW_LEADS):
            ax.plot(range(G), stats[r]["bias"][v, k, :] - stats[q]["bias"][v, k, :],
                    marker="o", label=f"+{h}h")
        ax.axhline(0, color="0.5", lw=1)
        ax.set_xticks(range(G))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
        ax.set_title(name, fontsize=10)
        ax.set_ylabel(f"bias({r}) - bias({q})", fontsize=8)
        ax.grid(ls=":", alpha=0.5)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"{r} minus {q}: is the bias a step at the farms, or domain-wide?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT_DIR / f"biasring_{r}_vs_{q}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
