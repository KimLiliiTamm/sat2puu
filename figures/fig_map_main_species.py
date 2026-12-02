"""Two maps side by side: the most common main species per 5 km square by the register and by the model."""
import numpy as np
import pandas as pd

import style as s
from demo import store

FEW = 10  # squares with fewer stands are drawn at half size, as on the error map

df = s.load_scored("test")
# stands with one largest register share (the 661 ties have no register main species); both maps use the same stands
df = df[df.dominant_register.notna()]


def main_species(column):
    """The most common main species per square; ties go to the first in species order, as in the demo."""
    counts = df.groupby(["square_x", "square_y", column]).size().rename("n").reset_index()
    counts["order"] = counts[column].map(s.SPECIES.index)
    counts = counts.sort_values(["square_x", "square_y", "n", "order"], ascending=[True, True, False, True])
    return counts.drop_duplicates(["square_x", "square_y"]).set_index(["square_x", "square_y"])[column]


squares = df.groupby(["square_x", "square_y"]).size().rename("stands").to_frame()
squares["register"] = main_species("dominant_register")
squares["model"] = main_species("dominant_predicted")
squares = squares.reset_index()

# the register map is the demo's overview
overview = {tuple(f["properties"]["square"]): f["properties"]["main_species"] for f in store.overview("test")["features"]}
assert all(overview[(x, y)] == m for x, y, m in zip(squares.square_x, squares.square_y, squares.register))

same = squares.register == squares.model
enough = squares.stands >= FEW
print(f"{len(squares)} squares, same main species in {100 * same.mean():.1f} %; with {FEW}+ stands {100 * same[enough].mean():.1f} %")
print(pd.crosstab(squares.register, squares.model))
for name in ("register", "model"):
    print(name, squares[name].value_counts().to_dict())


def color(species):
    return s.SPECIES_MAP_COLORS.get(species, s.SPECIES_MAP_REST)


fig, axes = s.map_figure(["Forest register", "Model"])
counties = s.county_shapes()
for ax, name in zip(axes, ("register", "model")):
    s.map_panel(ax, squares.square_x, squares.square_y, [color(m) for m in squares[name]], small=squares.stands < FEW,
                 counties=counties)
s.map_category_key(fig, "Most common main species per 5 km square",
                   [(s.SPECIES_NAMES[k], s.SPECIES_MAP_COLORS[k], False) for k in ("MA", "KS", "KU")]
                   + [("Alder, aspen or other", s.SPECIES_MAP_REST, False), (f"Under {FEW} stands", s.MAP_FEW_COLOR, True),
                      ("No test stands", s.MAP_LAND, False)])

s.title(fig, "The model redraws Estonia's forest pattern",
        f"Most common main species of the test stands per 5 km square: the same in {100 * same.mean():.0f} % "
        f"of {s.thousands(len(squares))} squares")
s.note(fig, f"Main species: the largest share of a stand ({s.thousands(len(df))} stands with one largest register share). "
            f"Half-size squares: fewer than {FEW} stands.")
s.save(fig, "map_main_species")
