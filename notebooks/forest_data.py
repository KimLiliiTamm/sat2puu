"""Small read-only loaders for the local forest data exploration notebook.

No network requests, training, calibration, or protected label readers live here.
The optical store is memory mapped; reductions copy at most 100 views at once.
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPECIES = ("MA", "KS", "KU", "LV", "LM", "HB", "OTHER")
SHARES = tuple("share_" + s for s in SPECIES)
FEATURES = ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12",
            "native10m_B02_std", "native10m_B03_std", "native10m_B04_std", "native10m_B08_std",
            "native10m_B02_finite_fraction", "native10m_B03_finite_fraction",
            "native10m_B04_finite_fraction", "native10m_B08_finite_fraction")
OLD_REGIONS = ("west", "center", "south", "north", "east", "westcentral", "rapla",
               "parnu", "alutaguse", "jarva", "viljandi", "polva", "southeast")
SUBPIXEL_OFFSETS = np.array([[-5., -5.], [-5., 5.], [5., -5.], [5., 5.]])


def _root(root):
    return ROOT if root is None else Path(root).resolve()


def _bool(values):
    if values.dtype == bool:
        return values.to_numpy()
    return values.astype(str).str.lower().eq("true").to_numpy()


def load_store(root=None):
    """Return development metadata and read-only optical memory maps.

    x has axes (year view, <=49 interior cells, <=18 dates, 18 channels).
    dates stores actual day of year, with 0 for missing/padded slots; the
    manifest retains every real scene timestamp even for masked observations.
    """
    root = _root(root)
    directory = root / "data/frontier_v5/enlarged_store_01"
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["role"] != "development_parent_year_view_memmap" or manifest["protected_targets_opened"]:
        raise ValueError("Expected the completed development-only store")
    if "feature_names_path" in manifest:
        if not manifest.get("presentation_slice"):
            raise ValueError("Standalone feature schema requires an explicit presentation slice")
        feature_names = np.load(root / manifest["feature_names_path"], allow_pickle=False)
    else:
        # Reading this tiny NPZ member does not unpack the large optical cube.
        first_source = root / manifest["observation_groups"][0]["physical_source"]["path"]
        with np.load(first_source, allow_pickle=False) as z:
            feature_names = z["feature_names"]
    if tuple(feature_names.astype(str)) != FEATURES:
        raise ValueError("Physical optical feature order differs")
    parents = pd.read_csv(directory / "parents.csv", low_memory=False)
    views = pd.read_csv(directory / "views.csv")
    store = {"root": root, "directory": directory, "manifest": manifest,
             "parents": parents, "views": views, "feature_names": FEATURES}
    for name in ("x", "mask", "dates"):
        store[name] = np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    if (store["x"].shape != (len(views), 49, 18, 18)
            or store["mask"].shape != store["x"].shape[:3]
            or store["dates"].shape != (len(views), 18)):
        raise ValueError("Development store shape differs from the documented schema")
    return store


def choose_slice(store, n=1400, seed=20261006, training_only=True):
    """Choose unique known parents with supported 2025 data, then both years.

    Proportional dominant-class stratification approximates the eligible
    development distribution. Ties use SPECIES order, as explicitly recorded.
    training_only excludes the saved representative development evaluation
    roster. This is a presentation selection, not a new scientific split.
    """
    if not 1 <= int(n) <= 3000:
        raise ValueError("Select 1..3000 parents to keep the notebook bounded")
    parents, views = store["parents"], store["views"]
    available = views.loc[views.year.eq(2025) & _bool(views.supported), "parent_row"].to_numpy()
    allowed = parents.target_status.eq("known").to_numpy(copy=True)
    if training_only:
        allowed &= ~_bool(parents.representative_eval)
    eligible = parents.loc[np.intersect1d(np.flatnonzero(allowed), available)].copy()
    eligible["dominant_species"] = np.array(SPECIES)[eligible[list(SHARES)].to_numpy().argmax(1)]
    count = eligible.dominant_species.value_counts().reindex(SPECIES, fill_value=0)
    n = min(int(n), len(eligible))
    exact = n * count.to_numpy() / len(eligible)
    allocation = np.floor(exact).astype(int)
    for j in np.argsort(-(exact - allocation), kind="stable")[:n - allocation.sum()]:
        allocation[j] += 1
    rng = np.random.default_rng(seed)
    chosen = []
    for species, size in zip(SPECIES, allocation):
        rows = eligible.index[eligible.dominant_species.eq(species)].to_numpy()
        chosen.extend(rng.choice(rows, int(size), replace=False).tolist())
    selected = eligible.loc[sorted(chosen)].copy()
    # DataFrame index remains the original parent_row for alignment.
    indexes = np.flatnonzero(views.parent_row.isin(selected.index).to_numpy())
    selection = {"parent_n": len(selected), "view_n": len(indexes), "seed": int(seed),
                 "training_only": bool(training_only), "eligible_parent_n": len(eligible),
                 "sampling": "proportional dominant-species stratification of unique parents",
                 "dominant_tie_policy": "first maximum in MA, KS, KU, LV, LM, HB, OTHER order",
                 "class_counts": selected.dominant_species.value_counts().to_dict(),
                 "same_parent_2024_views": int(views.iloc[indexes].year.eq(2024).sum()),
                 "excluded": ["unknown labels", "unsupported 2025 views"]
                 + (["representative development evaluation parents"] if training_only else [])}
    return {"parents": selected, "view_indices": indexes.astype(np.int64), "selection": selection}


def series_frame(store, indexes):
    """Median valid cells per stand and physical scene, with missing rows kept.

    Returns id, region, year, date, month, valid_cells and all 18 features.
    Masked cells never contribute. An entirely masked scene has NaN channels
    and 0 valid_cells; date comes from real manifest timestamp, not padded DOY.
    """
    indexes = np.asarray(indexes, dtype=np.int64)
    if len(indexes) > 6000 or np.any(indexes < 0) or np.any(indexes >= len(store["views"])):
        raise ValueError("At most 6000 existing year views are allowed")
    groups = store["manifest"]["observation_groups"]
    frames = []
    for start in range(0, len(indexes), 100):
        ids = indexes[start:start + 100]
        values = np.array(store["x"][ids], dtype=np.float32, copy=True)
        mask = np.asarray(store["mask"][ids])
        values[~mask] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            medians = np.nanmedian(values, axis=1)
        cells = mask.sum(axis=1)
        for local, row in enumerate(store["views"].iloc[ids].itertuples()):
            timestamps = groups[int(row.observation_group)]["timestamps"]
            length = len(timestamps)
            frame = pd.DataFrame(medians[local, :length], columns=FEATURES)
            frame.insert(0, "valid_cells", cells[local, :length])
            frame.insert(0, "date", pd.to_datetime(timestamps, utc=True))
            frame.insert(0, "year", int(row.year))
            frame.insert(0, "region", row.region)
            frame.insert(0, "id", int(row.parent_id))
            frame["month"] = frame.date.dt.month
            frame["view_index"] = int(ids[local])
            frames.append(frame)
    columns = ["id", "region", "year", "date", "month", "valid_cells", *FEATURES, "view_index"]
    return pd.concat(frames, ignore_index=True)[columns] if frames else pd.DataFrame(columns=columns)


def gallery_case(region="rapla", group="mixed", root=None):
    """Return a real contiguous native 10 m RGB and 20 m categorical SCL patch.

    This retained gallery has one June 2025 view per selected development case,
    with raw reflectance RGB and the exact polygon and grid metadata. It has
    no NIR context image. Rendering can apply a disclosed display-only stretch.
    """
    root = _root(root)
    directory = root / "reports/frontier_v3/example_gallery"
    roster = json.loads((directory / "roster.json").read_text())
    if roster["role"] != "development":
        raise ValueError("Expected development gallery")
    cases = [case for case in roster["cases"] if case["region"] == region and case["group"] == group]
    if len(cases) != 1:
        raise ValueError("No unique retained gallery case for region/group")
    case = cases[0]
    path = directory / "cache" / (case["case_id"] + ".npz")
    with np.load(path, allow_pickle=False) as z:
        arrays = {name: z[name] for name in ("rgb", "scl")}
    metadata = json.loads(path.with_suffix(".json").read_text())
    return {**arrays, "metadata": metadata, "case": case, "source": str(path.relative_to(root))}


def load_sparse_scene(region, id, month, root=None):
    """Return actual retained cells for one original development stand/date.

    Selects the scene closest to the 15th within the requested month, then ID;
    it does not silently choose by clouds. Sparse cells are not a continuous
    image. native10m axes are [cell, subpixel, band]; offsets are in metres
    relative to cell center, in exact producer order.
    """
    if region not in OLD_REGIONS or not 1 <= int(month) <= 12:
        raise ValueError("Use one of the original 13 development regions and month 1..12")
    root = _root(root)
    directory = root / "data/frontier_v3/inputs" / region
    metadata = json.loads((directory / "metadata.json").read_text())
    scenes = [(name, value) for name, value in metadata["scenes"].items()
              if pd.Timestamp(value["datetime"]).month == int(month)]
    if not scenes:
        raise ValueError(f"No retained observation for {region}, month {month}; winter was not acquired")
    scene_id, scene = min(scenes, key=lambda pair: (abs(pd.Timestamp(pair[1]["datetime"]).day - 15), pair[0]))
    path = directory / scene["path"]
    with np.load(path, allow_pickle=False) as z:
        keep = z["pixel_id"] == int(id)
        arrays = {name: z[name][keep] for name in ("reflectance", "native10m", "scl", "grid_row", "grid_col", "valid_scl4", "valid_scl45")}
    if not keep.any():
        raise ValueError("Stand has no retained interior cells")
    a, b, c, d, e, f, *_ = metadata["grid"]["transform"]
    cols, rows = arrays["grid_col"] + .5, arrays["grid_row"] + .5
    xy = np.column_stack((a * cols + b * rows + c, d * cols + e * rows + f))
    stands_path = root / "data/frontier_v3/datasets" / region / "sampled_stands.csv"
    stand = pd.read_csv(stands_path, usecols=["id", "geometry_geojson"]).set_index("id").loc[int(id)]
    return {**arrays, "valid_mask": arrays["valid_scl45"], "xy": xy,
            "crs": metadata["grid"]["crs"], "grid_transform": metadata["grid"]["transform"],
            "polygon": json.loads(stand.geometry_geojson), "polygon_crs": "EPSG:3301",
            "timestamp": scene["datetime"], "scene_id": scene_id, "month": int(month),
            "band_names": FEATURES[:10], "native_band_names": FEATURES[:4],
            "subpixel_offsets_m": SUBPIXEL_OFFSETS.copy(), "native_axes": ["cell", "subpixel", "band"],
            "source": str(path.relative_to(root)), "metadata_source": str((directory / "metadata.json").relative_to(root)),
            "radiometry": "dimensionless BOA reflectance; DN*0.0001-0.1, nodata excluded before scaling",
            "selection": "nearest day 15 within month; no cloud-based reselection"}


def radar_window(root=None):
    """Real local 32x32 VV/VH window, 2025-07-14, 10 m native grid.

    Producer convention is calibrated gamma intensity interpreted as linear
    power. A plot can show 10*log10(value) only for positive valid samples.
    """
    root = _root(root)
    directory = root / "reports/frontier_v3/sentinel1_temporal_metadata/native_center_01"
    with np.load(directory / "native_window.npz", allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    receipt = json.loads((directory / "receipt.json").read_text())
    metadata = {key: receipt[key] for key in ("item_id", "acquisition_datetime", "point", "convention", "grids")}
    return {**arrays, "metadata": metadata, "source": str((directory / "native_window.npz").relative_to(root))}
