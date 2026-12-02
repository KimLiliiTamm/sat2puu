"""Estonia in 10 km squares coloured by the mean share error of the test stands in each square.

10 km, not the demo's 5 km: a 5 km square holds about 26 stands, and with one stand's error varying by about
13 pp its mean is half noise (noise sd 2.6 pp against 2.8 pp of real spread, one colour class is 2.5 pp).
A 10 km square holds about 90 stands (noise sd 1.6 pp)."""
import numpy as np

import style as s
from demo import store

GROUP = 2  # 5 km squares per side of a map square: 2 gives 10 km
FEW = 10   # squares with fewer test stands are drawn at half size
EDGES = [10, 12.5, 15, 17.5, 20]  # class limits in pp, shared with fig_map_confidence.py

df = s.load_scored("test")
metrics = s.load_metrics()["sets"]["test"]["corrected"]["1"]

# the store's 5 km squares give the demo overview's means
fine = df.groupby(["square_x", "square_y"])["error_pp"].mean()
overview = {tuple(f["properties"]["square"]): f["properties"]["error_pp"] for f in store.overview("test")["features"]}
assert len(overview) == len(fine)
assert all(abs(overview[key] - e) < 1e-9 for key, e in fine.items())
# county means as in the final report
counties = df.groupby("county")["error_pp"].mean()
for county, value in counties.items():
    assert abs(value - metrics["groups"]["county"][county]["share_error_pp"]) < 1e-9, county
low, high = counties.idxmin(), counties.idxmax()

squares = (df.assign(gx=df.square_x // GROUP, gy=df.square_y // GROUP).groupby(["gx", "gy"])
           .agg(stands=("error_pp", "size"), error=("error_pp", "mean")).reset_index())
print(f"{len(squares)} squares of {5 * GROUP} km, {(squares.stands < FEW).sum()} with fewer than {FEW} stands, "
      f"median {squares.stands.median():.0f} stands")
print(f"counties {counties.min():.2f} ({low}) to {counties.max():.2f} ({high})")
print("squares per class:", np.bincount(np.digitize(squares.error, EDGES), minlength=6))

colors = [s.ERROR_COLORS[c] for c in np.digitize(squares.error, EDGES)]

fig, (ax,) = s.map_figure()
s.map_panel(ax, squares.gx, squares.gy, colors, small=squares.stands < FEW, size=GROUP * s.SQUARE_M)
s.map_scale_key(fig, "Mean share error (pp)", EDGES, s.ERROR_COLORS,
                [(f"Under {FEW} stands", s.MAP_FEW_COLOR, True), ("No test stands", s.MAP_LAND, False)])

s.title(fig, "No part of Estonia is much worse than the rest",
        f"Mean share error of the test stands per {5 * GROUP} km square. County means: {counties.min():.1f} pp ({low}) "
        f"to {counties.max():.1f} pp ({high}).")
s.note(fig, f"{s.thousands(len(df))} test stands in {s.thousands(len(squares))} squares, "
            f"{squares.stands.median():.0f} per square (median); half-size squares hold fewer than {FEW}. "
            f"Error against the forest register.")
s.save(fig, "map_error")
