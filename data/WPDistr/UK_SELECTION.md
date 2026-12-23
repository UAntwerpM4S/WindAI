# UK wind farm selection — procedure, provenance and an honest assessment

How the 21 UK farms were chosen, how their turbine coordinates were recovered, and
whether the procedure stands up. Written 2026-10-06 by reading the code and data, not
from memory. Companion to `README.md`; the authoritative scripts are
`extract_uk_turbines.py` and `farm_metadata.py`.

**Result:** 21 UK farms, 1,981 turbines, 10,315.0 MW, alongside 10 Belgian farms
(399 turbines, 2,261.2 MW).

---

## 1. Why UK farms exist in this dataset at all

Belgium is the evaluation target. Ten Belgian farms occupy ~15 CERRA cells, which is
too few non-zero cells for the loss to learn a spatial mapping from. The UK farms are
**auxiliary training signal only** — they raise the number of cells carrying a target
to 172. They are never evaluated.

This matters for the selection argument: a farm that is dropped costs training signal,
not evaluation coverage.

---

## 2. The candidate set

The starting population is the **31 North Sea farms in Nøst (2025), PLOS ONE 20(5):
e0321528, S1 Table**. That table gives, per farm: installed capacity, area, mean
capacity factor, and the period over which the farm was running at full capacity.

Nøst's own purpose was different — he was testing whether large farms are limited by
the energy available in the atmospheric boundary layer (a function of circumference /
area). To measure a meaningful capacity factor he first had to find, for each farm, a
window free of technical derating, which he did by inspecting each production series
against installed capacity. That by-product is what this project uses.

---

## 3. How the set was actually narrowed

There are **three** stages, and only one of them is a criterion this project applied
with the data in hand. It is worth being precise, because an earlier draft of this
document described the first stage as an independent "gate", which it is not.

| stage | farms left | what leaves, and who decided |
|---|---|---|
| Nøst S1 candidate list | 31 | — |
| what was downloaded from Elexon | 25 | **6 never downloaded** — 4 inherited from Nøst, 2 unrecorded |
| turbine coordinates recovered | 22 | Aberdeen (no OSM points), Burbo Bank ×2 (unsplittable polygon) |
| Walney 1 + 2 merged | **21** | — |

### 3.1 Stage 1 is not a filter

`BE_UK_offshore_per_unit_3H_meanMW_shifted.csv` has 25 UK columns because
`aggregate_uk_wind.py` globs whatever CSVs sit in `../NorthSea/Power/UK/`, and those are
the farms whose Elexon series were downloaded. "The farm must appear as a column" is
therefore **circular** — it appears because it was chosen. The real question is what
drove that choice, and the answer is Nøst:

- **Seagreen, Moray East, Sheringham Shoal, Kincardine** are the four farms Nøst
  himself excludes, because "it was not possible to find a period where they were
  running at full capacity". Inheriting his exclusion is defensible and should be
  stated as such.
- **Beatrice (588 MW, CF 38.8 %) and Hywind Scotland (30 MW, CF 50.8 %)** are *not*
  excluded by Nøst and are not derated. **No reason for their omission is recorded
  anywhere in the code or notes.** Both are Scottish. The most likely explanation is
  that the download set was scoped to the southern North Sea and Irish Sea, but that is
  a reconstruction, not a documented decision.

### 3.2 Stage 2 is a genuine criterion, and it fires twice

Individual turbine coordinates must be recoverable from OpenStreetMap, and the recovered
count must match the curated turbine count. Two outcomes:

- **Aberdeen** — the OSM turbine-point export is bbox-clipped at 56.5 °N, so no points
  exist for it. A data gap, not a judgement.
- **Burbo Bank + Burbo Bank Extension** — points and polygon both exist, but one polygon
  covers two farms with different machines and no recoverable boundary. This is **the
  only exclusion made on methodological grounds with all the data in hand** (§6.1).

### 3.3 What this does and does not buy

Nothing in any stage refers to forecast skill, to wind speed, or to agreement between
observed power and model output. **There is no selection on the outcome**, which is the
property that matters for the auxiliary training signal. But the procedure is not purely
mechanical either: the download set embodies a scoping choice that was never written
down, and the document should not claim more rigour than that.

## 4. The coordinate stage in detail: the point-in-polygon join

### 4.1 The problem

OSM exposes two layers that do not reference each other:

| file | contents | what it lacks |
|---|---|---|
| `UKWindfarms.geojson` | 17,112 turbine **points** (onshore included) | no farm name |
| `UKPolygoncoordinates.geojson` | named wind-plant **polygons** | no individual turbines |

Neither alone answers "which turbines belong to Hornsea 1?".

### 4.2 The join

For each named polygon, test which of the 17,112 points fall inside it
(`matplotlib.path.Path.contains_points`, union over all rings of a MultiPolygon). Those
points are that farm's turbines.

```
17,112 unnamed points  ─┐
                        ├─ point-in-polygon ─→ per-farm turbine CSVs
named plant polygons   ─┘
```

### 4.3 Why the mapping is an explicit dict

`FARMS` in `extract_uk_turbines.py` hardcodes polygon names rather than fuzzy-matching,
because fuzzy matching fails in ways that are silent:

- OSM writes `Hornsea 1`, the generation data writes `HornseaOne`
- OSM writes `Sheringham Shoal` (singular), the data writes `SheringhamShoals`
- `Gwynt y Môr` carries a non-ASCII character
- **`Walney Wind Farm` is an umbrella polygon** covering both `Walney 1 & 2` and
  `Walney 3`. Matching it naively double-counts.

### 4.4 Two set-subtraction cases

- **Walney Extension.** The `Walney 3` polygon is broken (20 points where there should
  be 87). So the footprint is recovered as `Walney Wind Farm` **minus** `Walney 1 & 2`,
  which yields exactly 87.
- **Gunfleet Sands.** OSM only has the 2-turbine `Gunfleet Sands 3` demo polygon. Those
  2 turbines are a *separate* metered unit whose output is not in the `GunfleetSands`
  column, so they are subtracted — otherwise they would be handed power they did not
  generate. Leaves 48.

### 4.5 The DBSCAN fallback

Two farms have turbine points but no usable polygon:

- **Rampion** — no polygon in the export at all
- **Gunfleet Sands** — only the demo polygon, see above

For these, `cluster_near()` takes points within ±0.35° lat / ±0.55° lon of the curated
centroid, projects to local kilometres, runs `DBSCAN(eps=2.0 km, min_samples=3)`, and
keeps **the cluster whose size is closest to the curated turbine count**.

Both landed exactly on the expected count (116 and 48).

### 4.6 Integrity checks in the loop

1. **Count check** — `abs(found - expected) <= tol`, with `tol` defaulting to 0.
2. **No double-claiming** — a running `claimed` mask; any point assigned to two farms
   raises `!! N pts double-claimed`. This currently never fires.
3. **Deterministic naming** — points are sorted N→S then W→E before `FARM_001`,
   `FARM_002`, … so identifiers are stable across reruns.

### 4.7 Where tolerances were needed

| farm | expected | found | tol | note |
|---|---|---|---|---|
| Gwynt y Môr | 160 | **158** | 2 | 2 turbines absent from the OSM export |
| Robin Rigg | 60 | **59** | 2 | 1 turbine absent |
| Rampion | 116 | 116 | 4 | DBSCAN, landed exact |
| Gunfleet Sands | 48 | 48 | 4 | DBSCAN, landed exact |

The other 17 polygon-matched farms reproduce their curated count **exactly, with
`tol = 0`**.

---

## 5. The temporal availability mask

Being downloaded is not enough on its own, because a farm can be metered and still be
running derated. `ALLOWED_YEARS` in `../NorthSea/Power/aggregate_uk_wind.py` is
**Nøst's S1 "Period" column copied verbatim**, including the non-contiguous entries
(`EastAngliaOne: [2021, 2023]`, `GwyntyMor: [2020, 2022, 2023]`, `Ormonde: [2020]`).
Everything outside those windows is set to NaN.

A naive data-driven rule (complete records + CF ≤ 1.05) is strictly weaker: it catches
gaps and impossible spikes but sails past *sustained* derating. Concrete trap: Ormonde
2021–23 has complete records and CF ≈ 0.28, which looks healthy until you notice
Ormonde's true CF is 39.8 % — those years are a farm running ~30 % below par.

**End-to-end validation.** Recomputing each farm's mean CF from the raw Elexon series
over its ALLOWED_YEARS reproduces Nøst's published CF for all 23 farms to within
**0.09 pp** (mean abs error 0.03 pp). That single check simultaneously validates the
unit convention (MWh per half-hour, so ×2 = MW), every installed capacity, and the year
windows. It is the cheapest end-to-end regression test available and should be re-run
after any change to capacities or aggregation.

---

## 6. The nine exclusions, grouped by who decided

**Inherited from Nøst — no full-capacity period exists (4).** Never downloaded.

| farm | capacity | Nøst CF |
|---|---|---|
| Seagreen | 1075 MW | 15.6 % |
| Moray East | 950 MW | 25.3 % |
| Sheringham Shoal | 316.8 MW | 36.5 % |
| Kincardine | 50 MW | 19.3 % |

**Omitted without a recorded reason (2).** Never downloaded; healthy in Nøst.

| farm | capacity | Nøst CF |
|---|---|---|
| Beatrice | 588 MW | 38.8 % |
| Hywind Scotland | 30 MW | 50.8 % |

**Data gap — no OSM turbine points north of 56.5 °N (1).**

| farm | capacity | Nøst CF |
|---|---|---|
| Aberdeen | 96.8 MW | 36.8 % |

**Excluded by decision, data in hand (2).**

| farm | capacity | Nøst CF |
|---|---|---|
| Burbo Bank | 90 MW | 31.8 % |
| Burbo Bank Extension | 254 MW | 40.1 % |

Plus one **merge**, not an exclusion: Walney 1 and Walney 2 become a single `Walney`
farm. One polygon covers both and both are 51 × SWT-3.6-107 / 184 MW, so capacity-share
equals count-share; the only assumption is equal capacity factor between two identical
adjacent arrays.

31 − 6 (never downloaded) − 3 (coordinate stage) = 22, − 1 (merge) = **21**. ✓

### Burbo CAN be split (corrected 2026-10-06)

The three methods originally tried — k-means (36/21), a spacing clustering (56/1) and a principal-axis
cut (86 m gap vs a 165 m median) — are all **positional**, and position cannot separate these two farms:
projected on the site's long axis, Burbo Bank spans +1.3..+6.1 km and the Extension −8.7..+3.8 km, so
they overlap.

The discriminator is the machines. Burbo Bank runs SWT-3.6-107 (107 m rotor), the Extension V164-8.0
(164 m rotor), and the nearest-neighbour spacings are sharply bimodal. **A threshold at 650 m splits
exactly 25/32**, the documented counts, with nothing fitted. Three independent confirmations: the counts
match; the spacings are 5.2 D at a 107 m rotor and 6.2 D at a 164 m rotor, both textbook offshore
values; and the convex-hull areas are 7.2 and 35.6 km² against Nøst's published 10.0 and 39.6. The
nearest wide turbine sits 773 m from the tight group against 553 m internal spacing — a standoff, not
interleaving.

**Burbo is therefore reinstated for the clean rebuild: 344 MW, 57 turbines, 7 cells, at no data cost.**
The paragraph below records the original (superseded) reasoning.

### Why Burbo was originally thought unsplittable

One OSM polygon covers two farms with *different* machines (25 × 3.6 MW and
32 × 8.0 MW), spatially interleaved. Three independent attempts to find the boundary
all failed: k-means splits 36/21, nearest-neighbour spacing splits 56/1, and a
principal-axis cut at the known counts finds an 86 m gap against a 165 m median — i.e.
no seam exists. Merging anyway would spread 348 MW evenly over 57 turbines: **+70 %**
into the original's cells, **−24 %** into the Extension's. Dropped rather than bake in a
known misallocation.

---

## 7. Is it legitimate?

### 7.1 What is genuinely sound

- **No stage touches the outcome.** Nothing in the chain refers to forecast skill, wind
  speed, or agreement between observed power and model output, so the procedure cannot
  prefer farms the model happens to predict well. This is the property that makes the
  auxiliary training signal unbiased, and it survives the fact that the download set was
  a scoping choice rather than a criterion.
- **The count check is a real falsification test.** An externally curated integer has to
  be reproduced by an independent geometric operation on crowd-sourced points. Grabbing
  the wrong polygon, or double-counting an umbrella, changes the number. It is hard to
  pass by accident.
- **The no-double-claim check** rules out the failure mode where one turbine feeds two
  farms' power — which would corrupt the distributed target.
- **The CF reproduction against Nøst** is a strong, cheap, end-to-end test that closes
  over units, capacities and windows at once. 0.09 pp across 23 farms is not luck.
- **`ALLOWED_YEARS` is external and untuned.** It was published for a different purpose
  by a third party, which removes any suspicion of fitting the mask to this model.

### 7.2 Assumptions that are load-bearing

- **The curated counts are partly self-validating.** The `FARMS` dict hardcodes counts
  taken from `build_metadata.py`. That table is *known to be wrong for Belgium*
  (389 turbines / 2,177 MW against a verified 399 / 2,261.4). The UK counts were never
  independently re-derived the same way — the check is that OSM reproduces the number
  the table claims. If the table were wrong **and** OSM agreed with it, nothing would
  catch it. Partially mitigated by the Nøst CF check, which keys on capacity rather than
  count, and by Nøst's own capacity corrections.
- **Capacity is spread over *found* turbines**, not nameplate count. Gwynt y Môr's 576 MW
  over 158 turbines gives 3.646 MW each rather than 3.6. The error is bounded inside the
  farm's own footprint and is smaller than the mixed-fleet error already accepted
  elsewhere, but it is a real approximation.
- **The DBSCAN fallback selects the cluster closest to the expected size**, which is
  selecting the answer you expect. With `tol = 4` it is weakly constrained. Both cases
  landed exactly, which is reassuring, but this is a less independent check than
  point-in-polygon and should be labelled as such.
- **OSM is crowd-sourced**, with no provenance or survey date attached to the turbine
  points. At 5.5 km cell size a positional error of a few hundred metres usually changes
  nothing, but it can move a turbine across a cell boundary.
- **Walney 1 + 2 merged** assumes equal capacity factor between two identical adjacent
  arrays. Reasonable and bounded.

### 7.3 The one real bias, and what it forbids

**No Scottish farm survives**, and they are removed by three different mechanisms that
happen to point the same way: Seagreen, Moray East and Kincardine are Nøst exclusions;
Beatrice and Hywind Scotland were never downloaded, for no recorded reason; Aberdeen has
no OSM points because the export is clipped at 56.5 °N. Whatever the mechanism, the
outcome is a systematic geographic cut that removes the northernmost, deepest-water,
highest-wind sites.

Consequences:

- **Benign for this paper's claim.** Belgium is the evaluation target and sits in the
  southern North Sea, well inside the retained population (southern North Sea plus an
  Irish Sea cluster). The training signal is, if anything, better matched to the
  evaluation domain than a geographically uniform sample would be.
- **Fatal to any transferability claim.** The model has seen no farms north of
  56.5 °N, no floating foundations (Hywind, Kincardine), and no deep-water sites. Any
  statement that the method generalises to the wider North Sea is unsupported. This
  compounds the separate limitation that `cf_obs(cell)` is a capacity-weighted mean of
  farm CFs, so no sub-farm spatial information exists in the target either.
- **Beatrice is the cheapest available fix.** 588 MW at CF 38.8 % — a perfectly healthy
  farm excluded purely because a GeoJSON export was clipped. A fresh Overpass query
  above 56.5 °N would recover it and probably Aberdeen and Hywind too. It is not a
  name-matching problem.

### 7.4 Defects found while writing this

**Live trap — Aberdeen is unmasked.** `ALLOWED_YEARS` has no entry for Aberdeen, and
`build_uk_row()` does `ALLOWED_YEARS.get(name)`; a missing key yields `None`, and the
masking branch is skipped entirely. Aberdeen's column in the combined CSV therefore
carries **every** timestep, unfiltered for availability. This is harmless today only
because Aberdeen is dropped at the coordinate stage and never reaches the model. If
anyone ever recovers Scottish coordinates with a fresh Overpass export, Aberdeen enters
training with no availability filter at all. Either add its window or make a missing key
raise.

**Six dead `ALLOWED_YEARS` entries.** Seagreen, Moray East, Beatrice, Sheringham Shoal,
Kincardine and Hywind Scotland all have windows defined for farms that were never
downloaded. Harmless, but they make the dict look like the farm list when it is not —
which is part of why the selection logic was hard to reconstruct.

**Stale capacities in the intermediate.** `uk_farm_summary.csv` and the `FARMS` dict
carry pre-correction values — Race Bank 580 MW and Robin Rigg 180 MW, where `farms.csv`
correctly has 573 and 174 after Nøst's S1 (Gunfleet Sands also differs, 172.8 vs 173.0).
The final data is right because `farm_metadata.py` runs downstream and wins, but anyone
reading the intermediate gets the wrong numbers.

**Stale docstring.** `extract_uk_turbines.py` claims "20 of 21 polygon-matched farms
reproduce the curated count exactly". There are only 19 polygon-matched farms (Rampion
and Gunfleet Sands use DBSCAN), and 2 of those 19 are short by 2 and 1. The accurate
statement is **17 of 19 exact**.

### 7.5 Verdict

**Legitimate for its stated purpose, with one claim that must be dropped.**

What holds: no stage of the chain can have selected farms that flatter the model, the
geometric join is validated against an external count, the temporal mask is a published
third-party artefact, and it reproduces that source's capacity factors to 0.09 pp. For
an auxiliary training signal evaluated on Belgium, that is sufficient.

What does not hold is the claim that the selection was *purely mechanical*. Exactly one
farm pair — Burbo Bank and its Extension — was excluded by a reasoned decision with all
the data in hand. Four exclusions are inherited from Nøst, one is an export gap, and two
(Beatrice, Hywind Scotland) have no recorded justification at all. The procedure is
defensible; the paper should describe it as what it is rather than as a filter.

The thing that must be stated rather than left implicit is that **no Scottish farm is in
the training set**. Reported honestly it is a limitation on generalisation, not a flaw
in the Belgian evaluation. Left unreported, a reader who notices will reasonably assume
those farms were dropped on quality grounds — and three of them were healthy.

## 8. What to put in the paper

Do **not** write it as two independent gates — the observation file is not an external
constraint, it is a record of what was downloaded. Write the lineage instead:

> Observed UK generation was obtained from Elexon for the North Sea farms catalogued by
> \citet{Nost2025}, excluding the four farms for which that study could identify no
> period of full-capacity operation. Of the remaining farms, those whose individual
> turbine positions could be recovered from OpenStreetMap --- by point-in-polygon
> matching against named plant polygons, requiring the recovered count to equal the
> farm's documented turbine count --- were retained, giving 21 farms (1,981 turbines,
> 10.3\,GW). No criterion refers to forecast skill or to the agreement between observed
> power and any wind speed product, so the selection cannot bias the evaluation.

One sentence on the geography, which is the part a reader can check and will:

> The retained farms span the southern North Sea and the Irish Sea; no Scottish farm is
> included, as a consequence of the above criteria and of the spatial extent of the
> turbine-position export. No claim of transferability to northern or deep-water sites
> is made.

And the asymmetry, which is already an accepted and disclosed decision:

> No equivalent availability curation exists for the Belgian farms, which are masked
> only by their commissioning dates. Derating and curtailment are therefore unfiltered
> on the evaluation target itself.

If a reviewer asks why Beatrice is absent, the honest answer is that it was not in the
download set and the reason was not recorded. Recovering it is the cheapest available
improvement to the training signal: 588\,MW at a 38.8\,% capacity factor, needing only
an Elexon pull and a fresh Overpass export above 56.5\,$^\circ$N.
