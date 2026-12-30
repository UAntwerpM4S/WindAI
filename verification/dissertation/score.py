#!/usr/bin/env python3
"""Scores of the trained models against CERRA over the test year.

    python verification/dissertation/score.py

Reads inference/dissertation/<model>/forecast_*.nc and uses only the inits they all have;
a model without any forecast is left out. Writes to
verification/dissertation/scores/:

    maps_<model>.nc   bias, RMSE and MAE per variable, lead and cell; the same over the extremes
    init_mse.nc       domain-mean squared error per model, init, variable and lead
    rmse.csv          the domain numbers per model, variable and lead

RMSE      root of the squared error averaged over all inits and cells
MAE       mean absolute error; the score the MAE models are trained for, as RMSE is for the others
bias      forecast - CERRA
extremes  only where CERRA is at or above that cell's own 95th percentile over the test year

Also prints how the models differ in RMSE, with a 95 % interval from a block bootstrap over 5-day
blocks. The interval covers the choice of test days, NOT the randomness of training.
"""

from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from anemoi.datasets import open_dataset

MODELS = ["GraphTransformer", "Transformer", "GraphTransformerMAE", "TransformerMAE", "Transformer1024"]
PAIRS = [("Transformer", "GraphTransformer"), ("GraphTransformerMAE", "GraphTransformer"),
         ("TransformerMAE", "Transformer"), ("TransformerMAE", "GraphTransformerMAE"),
         ("Transformer1024", "Transformer"), ("Transformer1024", "GraphTransformer")]
VARS = ["ws10", "ws100", "t2m", "msl", "z_500", "t_850", "q_700"]
LEADS = list(range(3, 37, 3))
PERCENTILE = 95
CERRA = "/mnt/weatherloss/WindPower/data/WindAI/Anemoidatasets/New_Cerra_A_large.zarr"
N_WORKERS = 8
BLOCK_DAYS, N_BOOT = 5, 2000

HERE = Path(__file__).resolve().parent
FORECASTS = HERE.parents[1] / "inference/dissertation"
OUT = HERE / "scores"
STATS = ("err", "sq", "abs", "err_ext", "sq_ext", "n_ext")


def read_truth(times):
    """CERRA at these times, (time, variable, cell)."""
    ds = open_dataset(CERRA)
    index = {pd.Timestamp(d): i for i, d in enumerate(ds.dates)}
    cols = [ds.name_to_index[v] for v in VARS]
    out = np.stack([ds[index[t]][cols, 0] for t in times]).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError(f"missing CERRA values between {times[0]} and {times[-1]}")
    return out


def valid_times(inits):
    return sorted({t + pd.Timedelta(hours=h) for t in inits for h in LEADS})


def thresholds(inits, pool):
    """Per variable and cell, the PERCENTILE of CERRA over all valid times."""
    times = valid_times(inits)
    truth = np.concatenate(pool.map(read_truth, [times[i:i + 50] for i in range(0, len(times), 50)]))
    return np.stack([np.percentile(truth[:, v], PERCENTILE, axis=0) for v in range(len(VARS))])


def score_block(args):
    """Sums over a run of consecutive inits of one model."""
    model, inits, thr = args
    times = valid_times(inits)
    truth, pos = read_truth(times), {t: i for i, t in enumerate(times)}
    sums = {s: np.zeros((len(VARS), len(LEADS), truth.shape[-1])) for s in STATS}
    mse = np.zeros((len(inits), len(VARS), len(LEADS)))
    for i, init in enumerate(inits):
        path = FORECASTS / model / f"forecast_{init:%Y%m%d%H%M%S}.nc"
        want = [init + pd.Timedelta(hours=h) for h in LEADS]
        with xr.open_dataset(path) as f:
            if list(pd.to_datetime(f.time.values)) != want:
                raise ValueError(f"{path}: unexpected lead times")
            fc = np.stack([f[v].values for v in VARS])                         # (variable, lead, cell)
        obs = truth[[pos[t] for t in want]].transpose(1, 0, 2)
        err = fc.astype(np.float64) - obs
        if not np.isfinite(err).all():
            raise ValueError(f"{path}: missing or infinite values")
        ext = obs >= thr[:, None]
        sums["err"] += err
        sums["sq"] += err ** 2
        sums["abs"] += np.abs(err)
        sums["err_ext"] += err * ext
        sums["sq_ext"] += err ** 2 * ext
        sums["n_ext"] += ext
        mse[i] = (err ** 2).mean(-1)
    return sums, mse


def compare(mse, inits):
    """RMSE difference in % between each pair of models, with a block-bootstrap interval."""
    block = (np.asarray(inits, "datetime64[D]") - np.datetime64(inits[0], "D")).astype(int) // BLOCK_DAYS
    n = np.bincount(block)
    keep = np.flatnonzero(n)
    pick = np.random.default_rng(0).choice(keep, (N_BOOT, keep.size))
    boot = {}
    for m in mse:
        s = np.stack([mse[m][block == b].sum(0) for b in range(n.size)])       # (block, variable, lead)
        boot[m] = np.sqrt(s[pick].sum(1) / n[pick].sum(1)[:, None, None])
    print(f"\nRMSE difference in % (95 % interval), {keep.size} blocks of {BLOCK_DAYS} days; * = interval excludes 0")
    for a, b in PAIRS:
        if a not in mse or b not in mse:
            continue
        diff = 100 * (np.sqrt(mse[a].mean(0)) / np.sqrt(mse[b].mean(0)) - 1)
        lo, hi = np.percentile(100 * (boot[a] / boot[b] - 1), [2.5, 97.5], axis=0)
        print(f"\n{a} vs {b}   (negative = {a} better)")
        for v, name in enumerate(VARS):
            print(f"  {name:6s}" + "".join(
                f"  +{h}h {diff[v, k]:+6.2f} [{lo[v, k]:+6.2f}, {hi[v, k]:+6.2f}]{'*' if lo[v, k] * hi[v, k] > 0 else ' '}"
                for k, h in enumerate(LEADS) if h in (12, 24, 36)))


def main():
    found = {m: {pd.to_datetime(p.stem[9:], format="%Y%m%d%H%M%S") for p in (FORECASTS / m).glob("forecast_*.nc")}
             for m in MODELS}
    found = {m: s for m, s in found.items() if s}
    if not found:
        raise SystemExit("no forecasts found")
    inits = sorted(set.intersection(*found.values()))
    print("forecasts: " + ", ".join(f"{m} {len(s)}" for m, s in found.items()) + f"; {len(inits)} in common")
    if not inits:
        raise SystemExit("no init is common to all models")
    OUT.mkdir(exist_ok=True)

    truth = open_dataset(CERRA)
    lat, lon = np.asarray(truth.latitudes), np.asarray(truth.longitudes)
    for m in found:
        with xr.open_dataset(FORECASTS / m / f"forecast_{inits[0]:%Y%m%d%H%M%S}.nc") as f:
            dlon = (f.longitude.values - lon + 180) % 360 - 180 if f.longitude.size == lon.size else np.inf
            if np.max(np.abs(dlon)) > 1e-3 or np.abs(f.latitude.values - lat).max() > 1e-3:
                raise SystemExit(f"{m}: forecast cells are not the CERRA cells in the same order")

    init_mse, rows = {}, []
    with get_context("spawn").Pool(N_WORKERS) as pool:
        thr = thresholds(inits, pool)
        print("95th percentiles done", flush=True)
        blocks = [inits[i:i + 40] for i in range(0, len(inits), 40)]
        for m in found:
            total, parts = None, []
            for sums, mse in pool.imap(score_block, [(m, b, thr) for b in blocks]):
                total = sums if total is None else {s: total[s] + sums[s] for s in STATS}
                parts.append(mse)
            init_mse[m] = np.concatenate(parts)
            n, n_ext = len(inits), total["n_ext"]
            with np.errstate(invalid="ignore", divide="ignore"):
                maps = {"bias": total["err"] / n, "rmse": np.sqrt(total["sq"] / n), "mae": total["abs"] / n,
                        "bias_extreme": total["err_ext"] / n_ext, "rmse_extreme": np.sqrt(total["sq_ext"] / n_ext)}
            xr.Dataset({k: (("variable", "lead", "cell"), a.astype(np.float32)) for k, a in maps.items()},
                       coords={"variable": VARS, "lead": LEADS, "latitude": ("cell", lat), "longitude": ("cell", lon)},
                       attrs={"model": m, "n_inits": n, "percentile": PERCENTILE}).to_netcdf(OUT / f"maps_{m}.nc")
            for v, name in enumerate(VARS):
                for k, h in enumerate(LEADS):
                    ne = n_ext[v, k].sum()
                    rows.append({"model": m, "variable": name, "lead_h": h,
                                 "rmse": np.sqrt(total["sq"][v, k].mean() / n),
                                 "mae": total["abs"][v, k].mean() / n, "bias": total["err"][v, k].mean() / n,
                                 "rmse_extreme": np.sqrt(total["sq_ext"][v, k].sum() / ne),
                                 "bias_extreme": total["err_ext"][v, k].sum() / ne})
            print(f"{m} scored", flush=True)

    xr.Dataset({"mse": (("model", "init", "variable", "lead"), np.stack(list(init_mse.values())))},
               coords={"model": list(init_mse), "init": np.asarray(inits, "datetime64[ns]"), "variable": VARS, "lead": LEADS}
               ).to_netcdf(OUT / "init_mse.nc")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "rmse.csv", index=False, float_format="%.6g")
    for score in ("rmse", "mae", "rmse_extreme", "bias"):
        print(f"\n{score}, whole domain")
        t = table[table.lead_h.isin([3, 12, 24, 36])].pivot(index=["variable", "lead_h"], columns="model", values=score)
        print(t.reindex(VARS, level=0).to_string(float_format=lambda x: f"{x:.4g}"))
    compare(init_mse, inits)


if __name__ == "__main__":
    main()
