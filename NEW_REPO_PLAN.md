# HyghWind — Hybrid GrapH based Wind power forecasting

## Clean repo: what is actually needed

Inventory for a self-contained repo that trains the WPDistr hybrid, the RegularWeather control and
the Wx25CF300 winner from raw CERRA/ERA5 downward. Written 2026-10-07 by reading the current repo,
not from memory. **No code written yet — this is the plan.**

Rule applied throughout: *keep what is on the critical path to one of the three models, or what
validates it. Everything else goes.*

---

## 1. The chain as it actually runs today

Four branches that meet twice. Drawn in build order.

```
  CERRA                          ERA5                         POWER
  ─────                          ────                         ─────
  Cerra_full.py (CDS)            downloadERA5.py (CDS)        Entsoe.py (BE, ENTSO-E B18)
        │ raw GRIB                     │ raw GRIB             ??? (UK, Elexon)  ← NO SCRIPT EXISTS
        ▼                              ▼                            │ raw half-hourly CSVs
  makezarr_CERRA.py              makezarr_ERA.py                     ▼
   crop 46–60N/−11–10E            crop 40–66N/−17–16E          aggregate_uk_wind.py
        │                              │                       3h means, ALLOWED_YEARS mask,
        ▼ cerra_EGULarge_xy.zarr       ▼ era5_EGU_large2.zarr   −3h shift
  Cerra_EGU.yaml                 Era5_EGU.yaml                       │
        │ anemoi-datasets create       │                      BE_UK_..._3H_meanMW_shifted.csv
        ▼                              ▼                             │
  New_Cerra_A_large.zarr         era5_A_large.zarr                    │
        │         ╲                   ╱  │                           │
        │          ╲                 ╱   │                           │
        │           ╲               ╱    │                     OSM geojsons
        │            ▼             ▼     │                           │
        │          build_power.py  ◄─────┼───────── turbines.csv ◄───┤ extract_uk_turbines.py
        │           (needs both grids)   │          farms.csv   ◄────┤ farm_metadata.py
        │                 │              │          power_obs.csv ◄──┘ build_power_obs.py
        │                 ▼              │
        │   power_cerra_src.zarr   power_era5_src.zarr
        │                 │              │
        │        power_cerra_build.yaml  power_era5_build.yaml
        │                 ▼              ▼
        │       poweronly_cerra.zarr  poweronly_era5.zarr
        │                 │              │
        └────► power_cerra_join.yaml ◄───┘  (drops the stale power vars, adds the fresh ones)
                          ▼
             power_cerra_A.zarr  +  power_era5_A.zarr        ← what training reads
                          │
                   graph (cutout of the two)  ──► WPDistrgraph.pt
                          │
            pretrain_150k.yaml ──► finetune_25k*.yaml ──► checkpoint
                          │
                 Inference_loop.py ──► forecast_*.nc
                          │
                  verify_* ──► numbers and figures
```

**Two cross-branch dependencies that constrain build order:**

1. `build_power.py` needs the **CERRA and ERA5 grids**, so the weather branches must reach their
   `*_A_large.zarr` stage before the power target can be gridded.
2. `makezarr_CERRA.py` / `makezarr_ERA.py` currently read `POWER_CSV` and `META_CSV` to bake power
   into the *weather* zarr — a dependency that **should be cut** (§5.3).

---

## 2. Files to carry over

### 2.1 Acquisition — `download/`

| from | keep as | notes |
|---|---|---|
| `data/Downloads/Cerra_full.py` | `cerra.py` | CDS API. `DO_CROP=False`, so the lat/lon block in it is dead code — delete it, the crop happens in stage 2. |
| `data/NorthSea/ERA5/downloadERA5.py` | `era5.py` | CDS API. |
| `data/NorthSea/Power/Entsoe.py` | `entsoe_be.py` | `psr_type=B18`, zone BE. **Produces the 3-hourly means itself** (`df_all.resample("3h").mean()`), one file per year in `entsoe_offshore/`; the combined `BE_offshore_per_unit_3H_...csv` is those concatenated. Needs `token.txt` (gitignored, correctly). |
| UK half-hourly CSVs + `README.md` | **carry all 31** | A **published Dryad dataset**, CC0, not a private share — see §2.2.1. Copy the whole set; let the code do the excluding. |

### 2.2.1 The UK power data is a citable dataset

`Power/UK/README.md` identifies it:

> Nøst, Ole Anders (2025). *Offshore wind power production in the North Sea.* Dryad, **CC0**.
> <https://doi.org/10.5061/dryad.w6m905qzk> (version 9)
>
> "half-hourly power production of 31 wind farms in the North Sea for the years 2020 to 2024 …
> downloaded from the Elexon BMRS data marked **Actual Generation Output Per Generation Unit
> (B1610)**"
>
> Per file: "Time, marks the **end** of the half hour over which power production is accumulated"
> and "Power production in **MWh accumulated over one half hour**."

Three consequences:

1. **Copy all 31 files, not just the ones used.** The local `Research/Energy/Power/UK/` already has
   the complete set, including Beatrice, Hywind Scotland, Kincardine, Moray East, Seagreen and
   Sheringham Shoal. Carrying the whole dataset makes the exclusion visible **in code** instead of in
   which files happen to exist — which is exactly the conflation that made the selection logic hard to
   reconstruct. (Skip `.~lock.*` files.)
2. **Cite the dataset, not only the paper.** It has its own DOI and is independent of
   `10.1371/journal.pone.0321528`.
3. **The Elexon attribution is a licence condition** and must appear in the repo and the paper:
   *"Contains BMRS data © Elexon Limited copyright and database right."*

```bibtex
@misc{Nost2025data,
  author    = {N{\o}st, Ole Anders},
  title     = {Offshore wind power production in the {North Sea}},
  publisher = {Dryad},
  year      = {2025},
  doi       = {10.5061/dryad.w6m905qzk}
}
```

The units confirm the aggregation: half-hourly MWh stamped at the window **end**, so six of them sum
to a 3-hour total whose natural label is already the window's end — which is the convention §5.8 adopts.

### 2.2 Power metadata — `power/`

| from | keep | notes |
|---|---|---|
| `data/NorthSea/Power/UKWindfarms.geojson` | yes (9.5 MB) | **re-export unbounded** — currently clipped at 56.5°N |
| `data/NorthSea/Power/UKPolygoncoordinates.geojson` | yes (9.7 MB) | same clip; no Scottish polygon either |
| — | **`overpass_query.txt` — MUST BE WRITTEN** | the query was never saved; only its output. This is why the clip happened. |
| `data/BOZ_Turbines/coordinates/*.csv` | yes | **currently gitignored and untracked — see §5.1** |
| `data/Wpower/turbine_specs.csv` | yes | rotor diameters, cut-in/out, rated |
| `data/WPDistr/extract_uk_turbines.py` | yes, edited | reinstate Burbo via the 650 m spacing split; drop the stale docstring claim |
| `data/WPDistr/farm_metadata.py` | yes | the source of truth for all corrections. Port the `EXCLUDED` dict carefully. |
| `data/NorthSea/Power/aggregate_uk_wind.py` | yes, edited | add Aberdeen's `ALLOWED_YEARS`; delete the 6 dead entries; make a missing key raise |
| `data/WPDistr/build_power_obs.py` | yes | |
| `data/WPDistr/build_power.py` | yes | the capacity-weighted projection onto CERRA/ERA5 cells |
| `data/WPDistr/check_cerra_domain.py` | yes | farms-inside check + the neutral loss weight |
| `data/WPDistr/check_domains.py` | yes | inner/outer extents and the forecast grid test (written this session) |
| **outputs** `turbines.csv`, `farms.csv`, `power_obs.csv` | **track them** | ~2 MB total; currently untracked |

### 2.3 Weather zarrs — `zarr/`

| from | keep as | edit |
|---|---|---|
| `data/EGU26/makezarr_CERRA.py` | `make_cerra_zarr.py` | **strip the power/turbine block** and the two CSV inputs |
| `data/EGU26/makezarr_ERA.py` | `make_era5_zarr.py` | same |

### 2.4 Anemoi datasets — `datasets/`

| from | keep as | edit |
|---|---|---|
| `data/EGU26/Anemoidatasets/Cerra_EGU.yaml` | `cerra.yaml` | **delete sections 5a/5b** (`capacity`, `turbinemask`, `turbinecount`, `power`) — the join replaces them anyway |
| `data/EGU26/Anemoidatasets/Era5_EGU.yaml` | `era5.yaml` | same |
| `data/WPDistr/recipes/power_cerra_build.yaml` | keep | |
| `data/WPDistr/recipes/power_era5_build.yaml` | keep | |
| `data/WPDistr/recipes/power_cerra_join.yaml` | keep | the `drop:` list shortens once 5a/5b are gone |
| `data/WPDistr/recipes/power_era5_join.yaml` | keep | |

### 2.5 Graph — `graph/`

| from | keep as | notes |
|---|---|---|
| lines 418–515 of `finetune_25k_power.yaml` | **`graph.yaml`, standalone** | currently the graph exists only as a side effect of a training run with `overwrite: true`. Make it an explicit `anemoi-graphs create` step. |
| `graphs/plot_graph.py` + `plot.yaml` | yes | the node/edge figure for the paper |

### 2.6 Training — `training/`

| from | keep | why |
|---|---|---|
| `training/cf_head.py` | **essential** | `cf_head.CFHeadGraphTransformerBackwardMapper`, named in every power config |
| `training/combined_loss.py` | **essential** | `combined_loss.ScalerAwareCombinedLoss`; without it the run dies on batch 1 |
| `training/rollout_tasks.py` | **essential** | `BackwardWindowForecaster`, used by **both** Wx25CF300 stages |
| `training/check_validation.py` | yes | tells you what `config_validation: true` would silently drop |
| `training/WPDistr/Wx25CF300/{pretrain_150k,finetune_25k_power}.yaml` | yes | |
| `training/WPDistr/Wx25CF300/README.md` | **yes** | the only written run recipe; includes the first-minutes sanity checks |
| `training/WPDistr/RegularWeather/{pretrain_150k,finetune_25k}.yaml` | yes | |
| `training/WPDistr/MODELS.md` | port selectively | 385 lines, much of it about sweeps that won't exist. Keep the mechanism sections and the gotchas. |

### 2.7 Inference — `inference/`

| from | keep | notes |
|---|---|---|
| `inference/Inference_loop.py` | yes | the per-init driver |
| `inference/Inference_thin.py` | yes | N-per-day subsampling with a fixed seed, for cheap sweeps |
| `inference/temp_config.yaml` | yes, as a template | |
| `inference/check_graph_matches_model.py` | yes | catches a graph/checkpoint mismatch before a 3-day inference run |
| `inference/check_grid_indices.py` | yes | |

### 2.8 Verification — `verification/`

Dependency roots are `verify_weather.py` (exports `TRUTH_ZARR`, `select_cells`, `forecast_cell_map`,
`parse_init`, `to_180`) and `verify_power.py` + `farm_curves.py`.

| file | keep | why |
|---|---|---|
| `verify_weather.py` | **root** | imported by biasring, biasvar, biaswake, scorecard |
| `verify_power.py` | **root** | imported by days, head_independence |
| `farm_curves.py` | **root** | the measured power curves |
| `verify_scorecard.py` | yes | the domain/farm weather scorecards |
| `verify_biasring.py` | yes | the locality result |
| `verify_biasvar.py` | yes | bias/CRMSE decomposition |
| `verify_biaswake.py` | yes, edited | **must switch to nn_D, not turbine count** (§5.6) |
| `verify_days.py` | yes | case-level / ramp strata |
| `rank_checkpoints.py` | yes | checkpoint selection; carries the second copy of the backward-window switch |
| `verify_implied_curve.py`, `verify_error_nature.py`, `verify_head_independence.py`, `verify_regime_frequency.py`, `verify_availability.py` | decide | diagnostics from questions now answered; port only if a paper figure needs them |
| `plt_farm.py`, `plot_farm_curve.py` | probably drop | superseded |

### 2.9 Environment — `environment/`

**Do not carry `remote-freeze.txt` or `local-freeze.txt`.** See §5.2 — they describe a different
environment from the one that trained these models.

**The real pin, captured 2026-10-07** from `/mnt/weatherloss/WindPower/conda_envs/anemoi_old`.
Ship both files: `anemoi_old.yml` (conda + pip) and `anemoi_old-pip.txt`.

| | version | why it matters |
|---|---|---|
| python | **3.12.13** | conda layer |
| anemoi-training / models / graphs | **0.8.1 / 0.11.2 / 0.8.1** | `cf_head.py` and `rollout_tasks.py` subclass internals that moved after these |
| anemoi-datasets / inference | 0.5.34 / 0.8.3 | |
| anemoi-transform / utils | 0.1.25 / 0.5.0 | |
| torch / lightning | **2.9.1 / 2.6.0** | |
| **numpy** | **1.26.4** | numpy 1.x, not 2.x — a naive rebuild gets 2.x and breaks the stack |
| **zarr** | **2.18.4** | **zarr 2, not 3**. zarr 3 is incompatible with anemoi-datasets 0.5.x |
| numcodecs | 0.15.1 | must stay <0.16 for zarr 2 |
| **flash_attn** | **2.8.3** | source build; needs nvcc and a matching torch — the hardest package to reproduce |
| CUDA / gcc (conda) | 12.8 / 13.4.0 | present *because* flash_attn needs to compile |
| hydra-core / omegaconf / pydantic | 1.3.2 / 2.3.0 / 2.13.4 | config stack |
| eccodes / cfgrib | 2.47.0 / 0.9.15.1 | GRIB reading, only for `zarr/` |

**Rebuild notes:**

1. Use **`anemoi_old.yml`**, not the pip list alone. The conda layer carries CUDA 12.8 and gcc 13.4,
   which exist in that env precisely so `flash_attn` can build.
2. The export has an **empty `name:`** (it came from `-p`). Either fill it in or create with
   `mamba env create -p /mnt/weatherloss/HyghWind/env -f anemoi_old.yml`.
3. **Install torch before flash_attn**, then `pip install flash_attn==2.8.3 --no-build-isolation`.
   Build isolation re-resolves torch and the wheel then mismatches at import.
4. The env has **both cu12 and cu13 NVIDIA stacks** installed (`nvidia-cublas==13.1.1.3` *and*
   `nvidia-cublas-cu12==12.8.4.1`). torch 2.9.1 uses cu12; the cu13 set appears orphaned. A clean
   rebuild that drops cu13 is likely *better*, but verify before assuming.
5. `setuptools` disagrees between the conda layer (82.0.1) and the pip layer (81.0.0). Harmless;
   let conda win.

**Acceptance test for the new env** — these three must all succeed, because they are what the custom
modules touch:

```python
import anemoi.training, anemoi.models, torch, zarr, numpy
assert anemoi.training.__version__.startswith("0.8.1")
assert zarr.__version__.startswith("2."); assert numpy.__version__.startswith("1.")
from anemoi.models.models.encoder_processor_decoder import AnemoiModelEncProcDec   # cf_head's base
from anemoi.training.train.tasks import GraphForecaster                            # rollout_tasks' base
import flash_attn
```

---

## 3. Copy, do not regenerate

Everything below is slow or impossible to re-acquire. All of it is on `/mnt/weatherloss/`.

| what | where | why copy |
|---|---|---|
| raw CERRA GRIB | `data/cerra_boz/raw_grib` | days of CDS queue |
| raw ERA5 GRIB | `data/NorthSea/ERA5/raw_grib_large` | days of CDS queue |
| **UK half-hourly CSVs** | `data/NorthSea/Power/UK/*.csv` (25 farms) | **received from Nøst; not reproducible from any script here.** If these are lost the UK half of the dataset is gone. |
| **ENTSO-E BE output** | `data/NorthSea/Power/BELGIUM/` | reproducible from `Entsoe.py`, but re-pulling costs the API token and hours — copy it anyway |

The UK set is the only copy and is **not reproducible from anything in this repo**; copy and track it,
along with `Power/UK/README.md`, which is the sole record of its provenance. The Belgian set is
reproducible but worth copying to avoid a day of API calls.

### 3.2 DECIDED: the weather branch is shortcut for this build

**Raw GRIB is not copied.** Nothing under `/mnt/weatherloss/WindPower/` is modified, so it can be read
in place if ever needed. `paths.yaml` carries `raw_cerra` / `raw_era5` pointing at the old tree.

**The existing weather zarrs are reused.** `New_Cerra_A_large.zarr` and `era5_A_large.zarr` are copied
(or referenced) into `/mnt/weatherloss/HyghWind/`, so `download/` and `zarr/` **do not run** for this
build. Only the power branch, the joins, the graph and the training are executed.

**The honest wrinkle.** Those zarrs were built by the *old* recipes, which bake in `power`, `capacity`,
`turbinecount`, `turbinemask` (§5.3). `power_cerra_join.yaml` already drops all four, so they are inert
— but it means the recipe shipped in `datasets/` (cleaned, §5.3) is **not** the one that produced the
zarr being used. Handle it explicitly:

- ship the **cleaned** recipe, because that is what an outside user rebuilding from GRIB should run
- make the join's `drop:` tolerant of the variables being absent, so it works either way
- say so in the README: *"the weather datasets distributed with this work were produced by an earlier
  revision of these recipes and additionally contain four unused power variables, which the join
  discards"*

### 3.3 This repo must work for someone outside the group

That rules out several shortcuts and adds obligations:

| requirement | consequence |
|---|---|
| no access to `/mnt/weatherloss/` | **every path in `paths.yaml`**, none hardcoded. This is the single biggest change from the current repo. |
| `download/` and `zarr/` must be runnable | keep and document them even though this build skips them — they are the only route in for an outsider |
| credentials | document the CDS account (CERRA + ERA5) and the ENTSO-E security token; never commit `token.txt` |
| UK power | the Dryad DOI is a genuine open entry point (CC0) — §2.2.1 |
| OSM | ship `overpass_query.txt` so the turbine export is reproducible, not just its output |
| licences | Elexon attribution is mandatory; Nøst's data is CC0; OSM is ODbL; pick and state HyghWind's own licence |
| environment | `environment/` must pin anemoi 0.8.1 et al., or none of the custom modules load |

Reproducing from nothing is then genuinely possible: a CDS account, an ENTSO-E token, the Dryad
download, an Overpass query, and GPU time.

### 3.1 Getting the three Scottish farms

The 25 files on the server are exactly the 25 UK columns in the combined CSV — Aberdeen is already
among them. Missing are the six Nøst analysed but did not pass on, or that were not taken:
Seagreen, Moray East, Sheringham Shoal, Kincardine (his own four exclusions) and **Beatrice and
Hywind Scotland**.

Beatrice and Hywind are *in* his analysis (S1 Table, CF 38.8 % and 50.8 %), so he has the series.
**Asking him is far cheaper than writing an Elexon client**, and it keeps the UK data provenance
single-sourced instead of half-Nøst, half-scraped. Aberdeen needs nothing — the file is already
there; it only lacks an `ALLOWED_YEARS` entry (§5.6).

---

## 4. Leave behind

| what | why |
|---|---|
| `data/EGU26/` synthetic-density work (`powertogridEGU.py`, `crop.yaml`, `poweronly.yaml`, `Fillpower.yaml`, `NewCerra_Power.yaml`, `Cerra_fullgrid_zarr.py`) | the 3CPIG/VirtualFarm paper, not this one |
| `training/CI/`, `training/EGU26/`, `training/WindAI/` | superseded lineages |
| `training/WPDistr/{Sweep,SweepFS2,SweepWeatherA,SweepWeatherB,SweepWeatherC}/` | the sweeps are finished; their conclusions live in MODELS.md |
| `training/WPDistr/{NoWeightPower,Optimize,VanillaCapacityGT,VeryHighCapacityGT,VHCapacityBackWin,WindHighCapacityGT}/` | superseded configs |
| `training/RUN_MixedRollout.md`, `FINETUNE_IDEAS.md` | historical |
| `data/BOZ_Turbines/*.ipynb`, `data/WPDistr/inspect.ipynb` | exploratory; port any surviving cell into a script |
| `data/Wpower/{score_farm_power,score_power_configs,check_forecast_vars}.py` | superseded by `verify_power.py` |
| `data/NorthSea/Power/build_metadata.py` | **the old table that was wrong** (389/2177 for BE; Burbo Ext 258 vs Nøst's 254). Keep it out so nothing reads it again. |
| `data/NorthSea/Cerra/{crop,lowerresolution}.ipynb`, `build_cerra_inner.py`, `process_cerra_grib.py` | earlier, smaller-domain attempts |
| `AnemoiOLD/` | a vendored site-packages tree; replace with a proper env spec |
| `Manuscript/` | belongs with the paper, not the pipeline |

---

## 5. Defects to fix in the rebuild

### 5.1 The power metadata is not under version control — the biggest risk

```
data/Wpower/turbines.csv        ** NOT TRACKED **
data/Wpower/farms.csv           ** NOT TRACKED **
data/Wpower/power_obs.csv       ** NOT TRACKED **
data/Wpower/turbine_specs.csv   ** NOT TRACKED **
data/BOZ_Turbines/coordinates/  ** 0 of 24 files tracked **
```

`.gitignore` has a blanket `*.csv` plus an explicit `data/BOZ_Turbines/coordinates`. So the Belgian
turbine coordinates — carrying the hand-fixed Haliade reassignment and the C-Power split — exist only
on the server and on this laptop. **Track all of them in the new repo**; they total ~2 MB.

### 5.2 The environment files describe the wrong environment

| | `remote-freeze.txt` says | `AnemoiOLD/` (what the code targets) |
|---|---|---|
| anemoi-training | 0.13.0 | **0.8.1** |
| anemoi-models | 0.15.1 | **0.11.2** |
| anemoi-graphs | 0.9.4 | **0.8.1** |
| anemoi-datasets | 0.5.36 | **0.5.34** |
| anemoi-inference | 0.11.0 | **0.8.3** |

`cf_head.py`, `combined_loss.py` and `rollout_tasks.py` are all written against 0.8.1 internals and
reference specific line numbers in it. They will not run on 0.13.0. **Export the real environment**
from the server's `anemoi_old` conda env and ship that; delete both freeze files.

### 5.3 The weather zarr carries stale power variables

`Cerra_EGU.yaml` §5a/5b bake `capacity`, `turbinemask`, `turbinecount`, `power` into
`New_Cerra_A_large.zarr` — and `power_cerra_join.yaml` then **drops all four** and joins the fresh
ones. Pure legacy. Removing it also removes `makezarr_CERRA.py`'s dependency on the power CSVs,
which is what currently couples the weather build to the power metadata.

### 5.4 Two names for the same thing

`turbinemask` (old, in `New_Cerra_A_large`) vs `turbmask` (current, in `poweronly_cerra`). The join
drops one and adds the other. Pick `turbmask` and use it everywhere.

### 5.5 The graph is a side effect

Both configs set `graph.overwrite: false` and share `WPDistrgraph.pt`, which must therefore have been
produced by some earlier run with `overwrite: true`. Make it an explicit build step with its own
config, so the graph is reproducible without running a training job.

### 5.6 Known-wrong code to fix on the way over

| file | problem |
|---|---|
| `aggregate_uk_wind.py` | Aberdeen has no `ALLOWED_YEARS` entry, and `.get()` returns `None` ⇒ **no masking at all**. Harmless today only because Aberdeen is dropped later; a live trap once Scotland comes back. Plus 6 dead entries. |
| `extract_uk_turbines.py` | docstring claims "20 of 21 polygon-matched farms reproduce the count exactly"; truth is **17 of 19**. `FARMS` dict carries pre-correction capacities (Race Bank 580 vs 573, Robin Rigg 180 vs 174). |
| `coordinates/uk_farm_summary.csv` | same stale capacities; `farms.csv` is right because `farm_metadata.py` runs downstream |
| `verify_power.py` + `rank_checkpoints.py` | `BACKWARD_WINDOW_RUNS` is a hand-edited string list, duplicated in two files. A run missing from it reads ~8–9 % instead of ~5–6 %. **Record the convention per run and read it.** |
| `verify_biaswake.py` | correlates against turbine **count**, which is uncorrelated with `nn_D` (rho = −0.09). Switch to per-cell mean spacing in rotor diameters. |
| `data/WPDistr/*.py` | expect their CSVs as siblings (`Path(__file__).parent`) but the CSVs live in `data/Wpower/`. Put scripts and data in one directory. |

### 5.7 Scope changes already decided

- **Burbo back in** — 344 MW, 57 turbines, 7 cells. Split by nearest-neighbour spacing at 650 m
  (⇒ exactly 25/32), not by position. Costs nothing: coordinates, both Elexon columns and both
  `ALLOWED_YEARS` entries already exist.
- **Scotland back in** — Beatrice (588 MW), Aberdeen (~97 MW), Hywind Scotland (30 MW, floating).
  Needs the unbounded Overpass re-export, plus the Beatrice and Hywind series from Nøst.
  Aberdeen's series is already on the server.
- Exclusions then reduce to **Seagreen, Moray East, Sheringham Shoal, Kincardine** — all four Nøst's
  own published exclusions. No export artefacts, no judgement calls.

---

## 5.8 DECIDED: power is labelled by the window's END

The value at `t` becomes the mean over `[t-3h, t)`. Model valid time then equals observation label,
the stock `GraphForecaster` is correct, and nobody reasons about an offset again. The training pairs
are provably identical to today's (end-label + stock forecaster == start-label + backward window), so
this is a relabelling, not a change of experiment.

**Everything it touches:**

| file | change |
|---|---|
| `aggregate_uk_wind.py:133` | `shifted = end_ts - THREE_HOURS` ⇒ label by `end_ts`. One line. |
| `Entsoe.py` | `df_all.resample("3h").mean()` labels bins by their **left** edge, so Belgium is forward-labelled too. Fix at source: `resample("3h", label="right")` ⇒ bins `[t, t+3h)` labelled `t+3h`. One keyword. |
| `aggregate_uk_wind.py` `read_belgium()` | if the Belgian file is **not** regenerated, shift its index **+3h** here instead. Doing one side and not the other breaks BE/UK alignment. |
| output filenames | `*_shifted.csv` stops being true — rename |
| `rollout_tasks.py` | `BackwardWindowForecaster` no longer needed. Keep the file only if `EarlyStepForecaster` is still wanted. |
| `Wx25CF300/{pretrain_150k,finetune_25k_power}.yaml` | `model_task: anemoi.training.train.tasks.GraphForecaster` (both stages currently use the backward task) |
| `verify_power.py` | delete `BACKWARD_WINDOW_RUNS` **and** flip the instantaneous-curve average from `0.5*(p[vt] + p[next])` to `0.5*(p[prev] + p[vt])` — the window now ends at `vt` |
| `rank_checkpoints.py` | delete the `BACKWARD_WINDOW = True` switch |
| `MODELS.md` gotcha list | the "graded one step off, reads 8-9 % instead of 5-6 %" trap disappears with the switch |

**Two consequences worth planning for:**

1. **Lead +36h comes back.** It is dropped today ("no window available") only because a backward-window
   run needs the step after it. With the end label, the model's +36h output *is* the `[33h, 36h)` window.
   That gives **12 scored leads instead of 11** — so set `rollout.max` to 12 to keep the rollout loss and
   the reported metric the same functional.
2. **One step is lost at the start** of the power series: the window labelled `00:00` on day one needs
   raw data from the previous evening. Trivial, but expect `power_obs.csv` to begin at `03:00`.

**Acceptance test:** the longitude-lag regression must still give a BE-UK intercept near 0, not near
+-1.0. That is precisely the check that catches shifting one side and not the other.

### 5.9 The 20k checkpoint: stop early, do not reshape the schedule

The shipped model is **epoch 20 (step 20,000) of a run whose cosine was built for 25,000 steps**:

```yaml
max_steps: 25000
lr: {warmup: 1000, rate: 0.00003, iterations: 25000, min: 3.0e-07}
```

To train only 20k and still get that model:

- set `max_steps: 20000`
- **leave `lr.iterations: 25000` alone**

Changing both lets the cosine complete over 20k, which is a different LR trajectory and therefore a
different model. `limit_batches.training: 1000` makes 1 epoch = 1000 steps, so 20 epochs = step 20,000,
and `every_n_epochs` saves every epoch with `num_models_saved: -1` (nothing deleted).

## 6. Carry the validations as executable tests

Currently these live as prose in READMEs. Each catches a whole class of silent error; in the new repo
they should fail a build, not sit in a paragraph.

| test | threshold | what it catches |
|---|---|---|
| Nøst CF reproduction | within **0.09 pp** on every retained UK farm | a factor-of-two unit error, a wrong nameplate, a broken availability window — all at once |
| Longitude-lag regression | BE–UK intercept near 0, not ±1.0 | a one-step time misalignment, the error that reads as plausible-but-halved |
| Belgian capacity check | obs peak at **0.97–0.99** of nameplate | wrong Belgian capacities |
| Belgian derating check | every farm-year peaks ≥0.91 of nameplate | sustained derating on the evaluation target |
| OSM turbine counts | 17 of 19 exact, Gwynt y Môr −2, Robin Rigg −1 | a wrong polygon or a double-counted umbrella |
| Domain check | inner 46–60N/−11–10E, 72,668 cells; outer 40–66N/−17–16E | a silently different grid |

---

## 7. Proposed layout

```
HyghWind/
├── README.md                  the chain, end to end, with runnable commands
├── environment/               conda export from the server's anemoi_old (training 0.8.1)
├── paths.yaml                 every absolute path in ONE place
├── download/      cerra.py  era5.py  entsoe_be.py  elexon_uk.py(NEW)
├── power/                  geojsons + overpass_query.txt(NEW) + boz_coordinates/
│                              extract_uk_turbines.py  farm_metadata.py
│                              aggregate_power.py  build_power_obs.py  build_power.py
│                              turbines.csv  farms.csv  power_obs.csv   ← tracked
├── zarr/                   make_cerra_zarr.py  make_era5_zarr.py   (power stripped)
├── datasets/               cerra.yaml  era5.yaml  power_*_build.yaml  power_*_join.yaml
├── graph/                  graph.yaml  plot_graph.py
├── training/
│   ├── lib/                   cf_head.py  combined_loss.py  rollout_tasks.py
│   ├── Wx25CF300/             pretrain_150k.yaml  finetune_25k_power.yaml  README.md
│   ├── RegularWeather/        pretrain_150k.yaml  finetune_25k.yaml
│   └── check_validation.py
├── inference/              inference_loop.py  inference_thin.py  template.yaml  check_*.py
├── verification/           verify_weather.py  verify_power.py  farm_curves.py
│                              verify_scorecard.py  verify_biasring.py  verify_biasvar.py
│                              verify_biaswake.py  verify_days.py  rank_checkpoints.py
└── tests/                     the six checks in §6
```

---

## 8. Decisions

**Answered 2026-10-07**

1. **Models** — one power lineage, not two. `Wx25CF300` (pretrain 150k + finetune) plus
   `RegularWeather`. The "winner" is the same finetune stopped at 20k; see §5.9 for how.
2. **Transformer benchmark** — comes in, but **later**. Leave a slot in the layout; do not vendor it
   in the first pass.
3. **Belgian power provenance** — reproducible from `Entsoe.py`, which does its own 3-hourly resample.
   No gap. (My earlier "external input" claim was wrong.)
4. **Scotland** — not blocked. All 31 Dryad files are already local at `Research/Energy/Power/UK/`;
   only `Beatrice.csv` and `HywindScotland.csv` are missing from the remote (Aberdeen is already
   there). Copy the **whole** set to the remote — see §2.2.1.
5. **Time convention** — end-labelled, stock forecaster, no backward window. §5.8.

**Still open**

| | needed |
|---|---|
| ~~Repo name~~ | **HyghWind** — Hybrid GrapH based Wind power forecasting |
| ~~Locations~~ | local `~/PhD/Research/Energy/HyghWind`, remote `/mnt/weatherloss/HyghWind` |
| ~~Server data root~~ | `/mnt/weatherloss/HyghWind/` — nothing under `/mnt/weatherloss/WindPower/` is touched, only read |
| ~~Training windows~~ | unchanged: pretrain 2015-01-01→2024-01-31, finetune 2020-01-01→2024-01-31, test 2024-08-01→2025-07-31 |
| Raw GRIB: copy or reference? | see §3.2 |
| The environment | rebuilt to match the old one; still need the export to pin it: |
| | `mamba env export -p /mnt/weatherloss/WindPower/conda_envs/anemoi_old --no-builds > anemoi_old.yml` plus `mamba run -p .../anemoi_old pip list --format=freeze > anemoi_old-pip.txt` |
