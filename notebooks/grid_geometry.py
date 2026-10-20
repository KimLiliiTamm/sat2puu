"""Bounded center-in-AOI geometry planning, independent of frozen model inputs.

Geometry and affine must share the caller's declared projected metre CRS.
The closed AOI includes both outer-ring and hole-ring boundaries, but excludes
hole interiors. No repair, buffering, snapping, resampling or raster reads occur.
"""
from __future__ import annotations

import math
from affine import Affine
from shapely.geometry import Point, Polygon


def _integer(value, name, upper):
    if type(value) is not int or not 0 <= value <= upper:
        raise ValueError(f"{name} must be integer 0..{upper}")
    return value


def _xy(affine, col, row):
    # explicit arithmetic works with both affine 2 and 3
    return (affine.a*col + affine.b*row + affine.c,
            affine.d*col + affine.e*row + affine.f)


def cell_polygon(affine, row, col):
    """Exact native footprint, including rotated or negative-axis grids."""
    return Polygon([_xy(affine,*p) for p in ((col, row), (col+1, row),
                                         (col+1, row+1), (col, row+1))])


def center_plan(geometry, affine, width, height, context_halo_cells=0, *,
                max_candidates=100_000, max_cells=50_000, max_context=50_000):
    """Select every in-grid cell whose center is covered by a valid AOI.

    No minimum footprint-overlap requirement applies. All limits fail without
    returning a partial plan. Context is a separate in-grid Chebyshev halo.
    The returned selected overlap area is not complete AOI area coverage.
    """
    if (geometry.geom_type not in ("Polygon", "MultiPolygon") or
            geometry.is_empty or not geometry.is_valid or
            not math.isfinite(geometry.area) or geometry.area <= 0 or
            not all(math.isfinite(v) for v in geometry.bounds)):
        raise ValueError("Valid finite positive-area Polygon/MultiPolygon required; no repair")
    if not isinstance(affine, Affine):
        affine = Affine(*affine)
    if (not all(math.isfinite(v) for v in tuple(affine)) or
            not math.isfinite(affine.determinant) or abs(affine.determinant) <= 1e-12):
        raise ValueError("Finite nondegenerate affine required")
    width = _integer(width, "width", 1_000_000)
    height = _integer(height, "height", 1_000_000)
    if width == 0 or height == 0:
        raise ValueError("Positive grid dimensions required")
    halo = _integer(context_halo_cells, "context_halo_cells", 8)
    candidate_cap = _integer(max_candidates, "max_candidates", 100_000)
    cell_cap = _integer(max_cells, "max_cells", 50_000)
    context_cap = _integer(max_context, "max_context", 50_000)
    if candidate_cap == 0 or cell_cap == 0:
        raise ValueError("Positive candidate and selected cell caps required")
    raster_footprint = Polygon([_xy(affine,*p) for p in ((0,0),(width,0),(width,height),(0,height))])
    if (not raster_footprint.is_valid or
            not all(math.isfinite(v) for v in raster_footprint.bounds) or
            not math.isfinite(raster_footprint.area)):
        raise ValueError("Finite valid raster extent required")
    inverse = ~affine
    x0,y0,x1,y1 = geometry.bounds
    corners = [_xy(inverse,x,y) for x in (x0,x1) for y in (y0,y1)]
    c0 = max(0, math.floor(min(c for c,r in corners))-1)
    c1 = min(width-1, math.ceil(max(c for c,r in corners))+1)
    r0 = max(0, math.floor(min(r for c,r in corners))-1)
    r1 = min(height-1, math.ceil(max(r for c,r in corners))+1)
    candidate_n = max(0,c1-c0+1) * max(0,r1-r0+1)
    if candidate_n > candidate_cap:
        raise ValueError(f"Candidate cell count {candidate_n} exceeds cap {candidate_cap}")
    cell_area = abs(affine.determinant)
    cells = []
    target = set()
    for row in range(r0,r1+1):
        for col in range(c0,c1+1):
            x,y = _xy(affine,col+.5,row+.5)
            if not geometry.covers(Point(x,y)):
                continue
            if len(cells) >= cell_cap:
                raise ValueError(f"Center cell count exceeds cap {cell_cap}; no truncation")
            footprint = cell_polygon(affine,row,col)
            overlap = geometry.intersection(footprint).area
            cells.append(dict(grid_row=row, grid_col=col, center_x=x, center_y=y,
                              fully_contained=bool(geometry.covers(footprint)),
                              overlap_area_m2=overlap, overlap_fraction=overlap/cell_area))
            target.add((row,col))
    context = set()
    for row,col in target:
        for dr in range(-halo,halo+1):
            for dc in range(-halo,halo+1):
                key = row+dr,col+dc
                if 0 <= key[0] < height and 0 <= key[1] < width and key not in target:
                    context.add(key)
                    if len(context) > context_cap:
                        raise ValueError(f"Context cell count exceeds cap {context_cap}; no truncation")
    inside_area = geometry.intersection(raster_footprint).area
    selected_area = math.fsum(c["overlap_area_m2"] for c in cells)
    return dict(schema="geometry_only_center_grid_plan_v01", cells=cells,
                center_cell_n=len(cells), fully_contained_cell_n=sum(c["fully_contained"] for c in cells),
                context_cells=[dict(grid_row=r,grid_col=c) for r,c in sorted(context)],
                context_cell_n=len(context), context_halo_cells=halo,
                candidate_cells_checked=candidate_n, native_cell_area_m2=cell_area,
                aoi_area_m2=geometry.area, aoi_area_inside_raster_m2=inside_area,
                aoi_area_outside_raster_m2=max(0,geometry.area-inside_area),
                selected_cell_overlap_area_m2=selected_area,
                no_center_support=(len(cells)==0),
                inclusion="AOI covers native cell center; no whole-footprint requirement",
                boundary="outer and hole boundaries included; hole interiors excluded",
                context_semantics="separate Chebyshev halo; no AOI target weight",
                area_semantics="selected footprints only; not complete AOI area coverage",
                coordinate_semantics="caller supplies one shared projected metre CRS",
                limits=dict(candidate_cells=candidate_cap,center_cells=cell_cap,context_cells=context_cap),
                raster_values_read=False,models_or_targets_read=False,geometry_repaired=False,
                subsampling=False)
