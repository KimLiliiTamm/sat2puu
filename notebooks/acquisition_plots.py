"""Plot only the tiny acquisition example; no downloads, fitting or labels."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from affine import Affine


def show_acquired_scenes(scenes):
    fig, axes = plt.subplots(len(scenes), 2, figsize=(8, 3.5 * len(scenes)),
                             squeeze=False, layout="constrained")
    for scene, row in zip(scenes, axes):
        grid = Affine(*scene["metadata"]["SCL"]["transform"])
        h, w = scene["bands"]["SCL"].shape
        x0, y0 = grid * (0, 0)
        x1, y1 = grid * (w, h)
        center = scene["polygon"].centroid
        extent = (x0-center.x, x1-center.x, y1-center.y, y0-center.y)
        rgb = np.stack([scene["scaled_native"][band] for band in ("B04", "B03", "B02")], axis=-1)
        row[0].imshow(np.clip(np.nan_to_num(rgb) / .3, 0, 1) ** .7,
                      extent=extent, interpolation="nearest")
        categories = np.where(scene["inside"], np.where(scene["usable"], 2, 1), 0)
        row[1].imshow(categories, extent=extent, vmin=0, vmax=2, interpolation="nearest",
                      cmap=ListedColormap(["#f3f3f3", "#d4a36b", "#4c954a"]))
        geometry = scene["polygon"]
        parts = [geometry] if geometry.geom_type == "Polygon" else geometry.geoms
        for ax in row:
            for part in parts:
                for ring in [part.exterior, *part.interiors]:
                    xx, yy = ring.xy
                    ax.plot(np.asarray(xx)-center.x, np.asarray(yy)-center.y, color="#294663", lw=1.4)
            ax.set(xlabel="East from stand center (m)", ylabel="North (m)")
        date = scene["item"]["properties"]["datetime"][:10]
        row[0].set_title(f"{date} · acquired native 10 m RGB")
        row[1].set_title(f"20 m centers + SCL: {scene['usable'].sum()}/{scene['inside'].sum()} usable")
    fig.legend(handles=[Patch(color="#f3f3f3", label="Center outside stand"),
                        Patch(color="#d4a36b", label="Inside, rejected by quality"),
                        Patch(color="#4c954a", label="Inside, quality accepted")],
               loc="outside lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("One public stand · fixed first scene in June and November", fontsize=12)
    plt.show()
    plt.close(fig)
