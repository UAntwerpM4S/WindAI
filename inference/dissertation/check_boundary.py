#!/usr/bin/env python3
"""Is the ERA5 boundary refreshed at every step of a real forecast?

    python inference/dissertation/check_boundary.py GraphTransformer

Runs one 36 h forecast through anemoi-inference itself and compares what the model receives at each
step with the dataset at that time. Boundary cells must equal ERA5 exactly; the CERRA cells must
differ from CERRA after the first step, because there the model gets its own forecast back.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from anemoi.datasets import open_dataset
from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.runners import create_runner

from forecast import LEAD_TIME, MODELS, config, prepare

INIT = pd.Timestamp("2025-01-01 00:00")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in MODELS:
        raise SystemExit(f"usage: check_boundary.py {{{','.join(MODELS)}}}")
    ckpt, dataset = prepare(sys.argv[1])
    truth = open_dataset(dataset)
    dates = {pd.Timestamp(d): i for i, d in enumerate(truth.dates)}

    with tempfile.TemporaryDirectory() as tmp:
        runner = create_runner(RunConfiguration.load(config(ckpt, dataset, INIT, Path(tmp) / "f.nc"), []))
        cp = runner.checkpoint
        inner = cp.load_supporting_array("output_mask").astype(bool)
        grid = cp.load_supporting_array("grid_indices")
        prognostic = set(np.asarray(cp.prognostic_input_mask).tolist())
        names, col = zip(*[(v, i) for v, i in cp.variable_to_input_tensor_index.items() if i in prognostic])
        var = [truth.name_to_index[v] for v in names]
        print(f"{sys.argv[1]}: {(~inner).sum()} boundary cells, {inner.sum()} CERRA cells, {len(names)} variables")

        rows, predict = [], runner.predict_step

        def spy(model, x, **kw):
            t = INIT + pd.Timedelta(hours=3 * len(rows))
            got = x[0, -1].float().cpu().numpy()[:, list(col)]                 # (cell, variable)
            want = truth[dates[t]][var, 0][:, grid].T
            differs = got != want.astype(got.dtype)
            rows.append((differs[~inner].mean(), differs[inner].mean()))
            print(f"input at +{3 * (len(rows) - 1):2d} h: differs from the data in "
                  f"{100 * rows[-1][0]:6.2f} % of boundary values, {100 * rows[-1][1]:6.2f} % of CERRA values", flush=True)
            return predict(model, x, **kw)

        runner.predict_step = spy
        runner.execute()

    ok = (len(rows) == LEAD_TIME // 3 and rows[0] == (0, 0)
          and all(b == 0 and i > 0.9 for b, i in rows[1:]))
    print("OK: the boundary is ERA5 at every step" if ok else "NOT OK: see the percentages above")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
