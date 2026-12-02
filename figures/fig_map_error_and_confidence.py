"""The error map and the confidence map side by side on one slide: mean share error and mean expected error
of the test stands per 10 km square, in the squares and classes of fig_map_error.py."""
import numpy as np

import style as s

GROUP = 2  # as in fig_map_error.py: 10 km squares
FEW = 10   # as in fig_map_error.py
EDGES = [10, 12.5, 15, 17.5, 20]  # as in fig_map_error.py

df = s.load_scored("test")
squares = (df.assign(gx=df.square_x // GROUP, gy=df.square_y // GROUP).groupby(["gx", "gy"])
           .agg(stands=("error_pp", "size"), error=("error_pp", "mean"), expected=("expected_error_pp", "mean"))
           .reset_index())
enough = squares[squares.stands >= FEW]
r = np.corrcoef(enough.error, enough.expected)[0, 1]
print(f"r = {r:.3f} over {len(enough)} squares")

fig, axes = s.map_figure(["Share error", "Expected error"])
counties = s.county_shapes()
for ax, column in zip(axes, ("error", "expected")):
    colors = [s.ERROR_COLORS[c] for c in np.digitize(squares[column], EDGES)]
    s.map_panel(ax, squares.gx, squares.gy, colors, small=squares.stands < FEW, counties=counties, size=GROUP * s.SQUARE_M)
s.map_scale_key(fig, f"Mean per {5 * GROUP} km square (pp)", EDGES, s.ERROR_COLORS,
                [(f"Under {FEW} stands", s.MAP_FEW_COLOR, True), ("No test stands", s.MAP_LAND, False)])

s.title(fig, "Where the model errs more, it expects to",
        f"Mean share error (against the register) and mean expected error of the test stands per {5 * GROUP} km square. "
        f"Correlation: {r:.2f}.")
s.note(fig, f"{s.thousands(len(df))} test stands in {s.thousands(len(squares))} squares. Half-size squares: fewer than {FEW} stands. "
            f"Correlation over the {s.thousands(len(enough))} squares with {FEW}+ stands.")
s.save(fig, "map_error_and_confidence")
