#!/usr/bin/env python3
"""36 h forecasts for the test year with one of the fine-tuned models.

    python inference/dissertation/forecast.py GraphTransformer 1   # one forecast, as a test
    python inference/dissertation/forecast.py GraphTransformer     # all of them

Writes inference/dissertation/<model>/forecast_<init>.nc: the 12 leads +3 .. +36 h on the CERRA
cells, VARIABLES only. Existing files are skipped, so it can be stopped and restarted. A forecast is
written under another name and renamed when complete, so every forecast_*.nc is a whole forecast.
"""

import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import xarray as xr
import yaml

MODELS = ("GraphTransformer", "Transformer", "GraphTransformerMAE", "TransformerMAE",
          "Transformer1024")
VARIABLES = ["ws10", "ws100", "t2m", "msl", "z_500", "t_850", "q_700",   # scored
             "wdir10_cos", "wdir10_sin", "wdir100_cos", "wdir100_sin"]   # input of a power model, not scored
LEAD_TIME = 36
# CERRA ends at 2025-07-31 21h, so after 2025-07-30 09h not every lead can be scored
INITS = pd.date_range("2024-08-01 00:00", "2025-07-30 09:00", freq="3h")

N_GPUS = 2
WORKERS_PER_GPU = 3
N_CORES = 24

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def prepare(model):
    """Copy of the final fine-tuned checkpoint, ready for inference, and its training dataset.

    anemoi-inference fails on a fresh checkpoint (KeyError: 'latitudes') unless
    dataset.variables_metadata is empty. It is cleared in the copy; the trained file is not touched.
    """
    from anemoi.utils.checkpoints import load_metadata, replace_metadata

    found = list((ROOT / "training/dissertation" / model / "finetune/checkpoint").glob(
        "*/inference-anemoi-by_epoch-*step_007500.ckpt"))
    if len(found) != 1:
        raise SystemExit(f"{model}: expected one final fine-tuned checkpoint, found {[str(f) for f in found]}")
    (HERE / model).mkdir(exist_ok=True)
    ckpt = HERE / model / f"{found[0].parent.name}.ckpt"        # named after the training run
    if not ckpt.exists():
        part = ckpt.with_suffix(".part")
        part.write_bytes(found[0].read_bytes())
        meta, arrays = load_metadata(part, supporting_arrays=True)
        meta["dataset"]["variables_metadata"] = {}
        replace_metadata(part, meta, arrays)
        part.rename(ckpt)
    meta, arrays = load_metadata(ckpt, supporting_arrays=True)
    if "output_mask" not in arrays:
        raise SystemExit(f"{ckpt}: no output_mask, so the ERA5 boundary would not be refreshed")
    return ckpt, meta["config"]["dataloader"]["training"]["dataset"]


def config(ckpt, dataset, init, out):
    return {
        "checkpoint": str(ckpt),
        "date": f"{init:%Y-%m-%dT%H:%M:%S}",
        "lead_time": LEAD_TIME,
        "device": "cuda",
        "write_initial_state": False,
        "input": {"dataset": {"dataset": dataset}},
        # the variable filter belongs to the netcdf writer: extract_lam ignores its own
        "output": {"extract_lam": {"output": {"netcdf": {"path": str(out), "variables": VARIABLES}}}},
    }


def one_forecast(ckpt, dataset, init, out, gpu):
    part = out.with_name(f"part_{out.name}")
    cfg = part.with_suffix(".yaml")
    cfg.write_text(yaml.safe_dump(config(ckpt, dataset, init, part), sort_keys=False))
    threads = str(max(1, N_CORES // (N_GPUS * WORKERS_PER_GPU)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    p = subprocess.run(["anemoi-inference", "run", str(cfg)], env=env, capture_output=True, text=True)
    cfg.unlink()
    if p.returncode or not part.exists():
        part.unlink(missing_ok=True)
        return p.stderr or "no output file"
    with xr.open_dataset(part) as f:
        leads = ((pd.to_datetime(f.time.values) - init) / pd.Timedelta("1h")).tolist()
        names = set(f.data_vars)
    if leads != list(range(3, LEAD_TIME + 1, 3)) or not names.issuperset(VARIABLES):
        part.unlink()
        return f"unexpected content: leads {leads}, variables {sorted(names)}"
    part.rename(out)
    return None


def main():
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in MODELS:
        raise SystemExit(f"usage: forecast.py {{{','.join(MODELS)}}} [number of forecasts]")
    model = sys.argv[1]
    ckpt, dataset = prepare(model)
    inits = INITS[:int(sys.argv[2])] if len(sys.argv) == 3 else INITS
    todo = [(t, HERE / model / f"forecast_{t:%Y%m%d%H%M%S}.nc") for t in inits]
    todo = [(t, out) for t, out in todo if not out.exists()]
    print(f"{model}: {len(inits) - len(todo)} of {len(inits)} forecasts present", flush=True)
    if not todo:
        return

    # the first one alone, so a wrong setup stops here and not after thousands of failures
    err = one_forecast(ckpt, dataset, *todo[0], gpu=0)
    if err:
        raise SystemExit(f"first forecast failed:\n{err}")
    print(f"first forecast fine: {todo[0][1].stat().st_size / 1e6:.0f} MB", flush=True)

    todo, lock, done = todo[1:], threading.Lock(), [0]

    def job(item):
        i, (init, out) = item
        err = one_forecast(ckpt, dataset, init, out, gpu=i % N_GPUS)
        with lock:
            done[0] += 1
            if err:
                print(f"[{done[0]}/{len(todo)}] FAILED {init}\n{err[-1500:]}", flush=True)
            elif done[0] % 25 == 0 or done[0] == len(todo):
                print(f"[{done[0]}/{len(todo)}] {init}", flush=True)
        return err is not None

    with ThreadPoolExecutor(N_GPUS * WORKERS_PER_GPU) as pool:
        failed = sum(pool.map(job, enumerate(todo)))
    print(f"{failed} failed; run again to retry them" if failed else "all forecasts present")


if __name__ == "__main__":
    main()
