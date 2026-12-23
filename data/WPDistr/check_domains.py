"""What are the inner (CERRA) and outer (ERA5) domains really, and do the forecast files
sit on the inner grid?

The extents are not written down anywhere in the repo -- they are baked into the source
zarrs on /mnt/weatherloss/ -- so this is the only way to read them off. Prints cell counts,
lat/lon bounds and median grid spacing for each, tests the forecast grid against both, and
writes one map with the three outlines.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.spatial import cKDTree, ConvexHull

INNER    = "/mnt/weatherloss/WindPower/data/WPDistr/Anemoidatasets/power_cerra_A.zarr"
OUTER    = "/mnt/weatherloss/WindPower/data/WPDistr/Anemoidatasets/power_era5_A.zarr"
FORECAST = "/home/aaron/PhD/Research/Energy/forecast_20241201030000.nc"
TURBINES = "/home/aaron/PhD/Research/Energy/WindAI/data/Wpower/turbines.csv"
OUT_PNG  = Path(__file__).resolve().parent / "domains.png"

EARTH_R_KM = 6371.0
FINE_KM    = 8.0           # below this = inner resolution, above = outer
PAD        = 1.0
FONT       = 13


def load(path):
    """lat, lon in degrees, lon wrapped to -180..180. Accepts .zarr or .nc."""
    if str(path).endswith(".zarr"):
        import zarr
        g = zarr.open(str(path), mode="r")
        lat = np.asarray(g["latitudes"]).ravel()
        lon = np.asarray(g["longitudes"]).ravel()
    else:
        import xarray as xr
        d = xr.open_dataset(path)
        lat = d["latitude"].values.ravel()
        lon = d["longitude"].values.ravel()
    return lat, np.where(lon > 180.0, lon - 360.0, lon)


def to_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def chord_km(c):
    return 2.0 * EARTH_R_KM * np.arcsin(np.clip(c / 2.0, 0, 1))


def describe(name, path):
    lat, lon = load(path)
    xyz = to_xyz(lat, lon)
    d, _ = cKDTree(xyz).query(xyz, k=2)
    km = chord_km(d[:, 1])
    fine = km < FINE_KM
    print(f"{name:9s} {len(lat):7d} cells   lat {lat.min():6.2f}..{lat.max():6.2f}   "
          f"lon {lon.min():7.2f}..{lon.max():7.2f}   spacing ~{np.median(km):5.1f} km")
    if 0 < fine.sum() < len(km):      # a cutout grid carries both resolutions
        print(f"{'':9s} mixed: {fine.sum():6d} pts @ ~{np.median(km[fine]):.1f} km "
              f"+ {(~fine).sum():5d} pts @ ~{np.median(km[~fine]):.1f} km")
    return lat, lon


def match(fc, grid, name):
    d, _ = cKDTree(to_xyz(*grid)).query(to_xyz(*fc), k=1)
    km = chord_km(d)
    print(f"  vs {name:6s} max {km.max():8.2f} km   median {np.median(km):6.2f} km   "
          f"same cell count: {len(fc[0]) == len(grid[0])}")


def outline(grid):
    pts = np.c_[grid[1], grid[0]]
    v = ConvexHull(pts).vertices
    return pts[np.append(v, v[0])]


def main():
    print("GRIDS")
    inner = describe("inner", INNER)
    outer = describe("outer", OUTER)
    fc    = describe("forecast", FORECAST)

    print("\nFORECAST GRID TEST (0 km = the forecast sits exactly on that grid)")
    match(fc, inner, "inner")
    match(fc, outer, "outer")

    import pandas as pd
    t = pd.read_csv(TURBINES)
    di, do, df = outline(inner), outline(outer), outline(fc)

    DATA = ccrs.PlateCarree()
    ext = [do[:, 0].min() - PAD, do[:, 0].max() + PAD,
           do[:, 1].min() - PAD, do[:, 1].max() + PAD]
    fig = plt.figure(figsize=(11, 10))
    ax = plt.axes(projection=ccrs.Mercator())
    ax.set_extent(ext, crs=DATA)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#eee9dd")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#dce9f2")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.4, ls=":")
    gl = ax.gridlines(draw_labels=True, alpha=0.3)
    gl.xlabel_style = gl.ylabel_style = {"size": FONT - 3}

    for poly, col, lab in ((do, "#7f7f7f", f"ERA5 outer ({len(outer[0])} cells)"),
                           (di, "#2ca02c", f"CERRA inner ({len(inner[0])} cells)"),
                           (df, "#9467bd", f"forecast grid ({len(fc[0])} cells)")):
        ax.plot(poly[:, 0], poly[:, 1], transform=DATA, color=col, lw=2.0, label=lab, zorder=4)
    ax.scatter(t.longitude, t.latitude, s=4, c="#d62728", transform=DATA,
               label=f"turbines ({len(t)})", linewidths=0, zorder=5)

    ax.legend(loc="upper left", fontsize=FONT, markerscale=3, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=120)
    print(f"\nwrote {OUT_PNG}")


if __name__ == "__main__":
    main()
