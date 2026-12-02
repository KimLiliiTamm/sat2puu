"""Estonia in 10 km squares coloured by the mean expected error (the demo's confidence) of the test stands,
in the same squares, classes and colours as fig_map_error.py so the two maps can be shown together."""
import numpy as np

import style as s
from demo import store

GROUP = 2  # as in fig_map_error.py: 10 km squares
FEW = 10   # as in fig_map_error.py
EDGES = [10, 12.5, 15, 17.5, 20]  # as in fig_map_error.py; 10 and 20 are also the demo's confidence limits
assert (EDGES[0], EDGES[-1]) == s.CONFIDENCE_LIMITS

df = s.load_scored("test")

# the store's 5 km squares give the demo overview's values
fine = df.groupby(["square_x", "square_y"])["expected_error_pp"].mean()
overview = {tuple(f["properties"]["square"]): f["properties"]["expected_error_pp"] for f in store.overview("test")["features"]}
assert all(abs(overview[key] - e) < 1e-9 for key, e in fine.items())

squares = (df.assign(gx=df.square_x // GROUP, gy=df.square_y // GROUP).groupby(["gx", "gy"])
           .agg(stands=("error_pp", "size"), error=("error_pp", "mean"), expected=("expected_error_pp", "mean"))
           .reset_index())
# how well the square means agree with the actual error (squares with enough stands)
enough = squares[squares.stands >= FEW]
r = np.corrcoef(enough.error, enough.expected)[0, 1]
# and the county means
counties = df.groupby("county")[["error_pp", "expected_error_pp"]].mean()
county_gap = (counties.expected_error_pp - counties.error_pp).abs().max()
print(f"mean expected {df.expected_error_pp.mean():.2f} pp, actual {df.error_pp.mean():.2f} pp")
print(f"r over {len(enough)} squares with {FEW}+ stands: {r:.3f}; largest county gap {county_gap:.2f} pp")
print("squares per class:", np.bincount(np.digitize(squares.expected, EDGES), minlength=6))

colors = [s.ERROR_COLORS[c] for c in np.digitize(squares.expected, EDGES)]

fig, (ax,) = s.map_figure()
s.map_panel(ax, squares.gx, squares.gy, colors, small=squares.stands < FEW, size=GROUP * s.SQUARE_M)
s.map_scale_key(fig, "Mean expected error (pp)", EDGES, s.ERROR_COLORS,
                [(f"Under {FEW} stands", s.MAP_FEW_COLOR, True), ("No test stands", s.MAP_LAND, False)])

s.title(fig, "The model's own confidence draws much the same map",
        f"Mean expected error of the test stands per {5 * GROUP} km square (below 10 pp: high confidence, "
        f"above 20 pp: low). Correlation with the actual error: {r:.2f}.")
s.note(fig, f"Mean expected error {df.expected_error_pp.mean():.1f} pp, actual {df.error_pp.mean():.1f}. "
            f"Correlation over {len(enough)} squares with {FEW}+ stands; county means agree within "
            f"{np.ceil(county_gap * 10) / 10:.1f} pp. Half-size squares: fewer than {FEW} stands.")
s.save(fig, "map_confidence")
