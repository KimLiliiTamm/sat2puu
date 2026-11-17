"""Audit the existing county reference GeoPackages and cell planning counts."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import date, datetime
import math
from pathlib import Path
import sqlite3
import sys


SPECIES = ("MA", "KS", "KU", "LV", "LM", "HB", "OTHER")
COLUMNS = ("rows", "date_eligible", "area_ha_eligible", "pindala_eligible",
           "area_ha_only", "pindala_only", "invalid_date", "invalid_area_ha",
           "invalid_pindala", "invalid_shares")
CELL_FIELDS = ("stands_before", "stands_area_ge_0_25ha", "stands_no_tile_dropped",
               "stands_zero_cells_dropped", "stands_kept")
FIRST_DAY, LAST_DAY = date(2022, 1, 1), date(2025, 12, 31)


def valid_number(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def scan(paths):
    counts = defaultdict(Counter)
    fields = ",".join(["county", "invent_kp", "area_ha", "pindala", *(f"share_{s}" for s in SPECIES)])
    for path in paths:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            tables = db.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features'").fetchall()
            if tables != [(path.stem,)]:
                raise ValueError(f"{path.name} must contain the feature table {path.stem}")
            table = path.stem.replace('"', '""')
            for county, inventory, measured, reported, *shares in db.execute(f'SELECT {fields} FROM "{table}"'):
                if not county or county == "ALL":
                    raise ValueError(f"{path.name} contains a missing or reserved county")
                c = counts[county]
                c["rows"] += 1
                try:
                    day = datetime.fromisoformat(inventory).date()
                except (TypeError, ValueError):
                    day = None
                dated = day is not None and FIRST_DAY <= day <= LAST_DAY
                c["invalid_date"] += day is None
                c["date_eligible"] += dated
                c["invalid_area_ha"] += not valid_number(measured)
                c["invalid_pindala"] += not valid_number(reported)
                geo = dated and valid_number(measured) and measured >= 0.25
                registry = dated and valid_number(reported) and reported >= 0.25
                c["area_ha_eligible"] += geo
                c["pindala_eligible"] += registry
                c["area_ha_only"] += geo and not registry
                c["pindala_only"] += registry and not geo
                c["invalid_shares"] += not (all(valid_number(s) and s <= 1 for s in shares)
                                            and math.isclose(sum(shares), 1, rel_tol=0, abs_tol=1e-8))
    counts["ALL"] = sum(counts.values(), Counter())
    return counts


def compare(path, counts):
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            county = row["county"]
            if county in seen or county not in counts:
                raise ValueError(f"Unexpected or repeated county {county!r} in {path.name}")
            seen.add(county)
            values = [float(row[field]) for field in CELL_FIELDS]
            if any(not value.is_integer() or value < 0 for value in values):
                raise ValueError(f"{county} has invalid counts in {path.name}")
            before, area, no_tile, zero_cells, kept = map(int, values)
            checks = (("stands_before", before, counts[county]["rows"]),
                      ("stands_area_ge_0_25ha", area, counts[county]["area_ha_eligible"]),
                      ("stands_kept", kept, area - no_tile - zero_cells))
            for stage, recorded, expected in checks:
                if recorded != expected:
                    yield f"{county} {stage}: recorded {recorded}, expected {expected}"
    if seen != counts.keys():
        yield f"Missing counties in {path.name}: {', '.join(sorted(counts.keys() - seen))}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", nargs="?", type=Path, default=Path("data/reference"))
    args = parser.parse_args()
    try:
        paths = sorted(args.reference.glob("stands_*.gpkg"))
        if not paths:
            raise ValueError(f"No stands_*.gpkg found in {args.reference}")
        counts = scan(paths)
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("county", *COLUMNS))
        for county in [*sorted(counts.keys() - {"ALL"}), "ALL"]:
            writer.writerow((county, *(counts[county][column] for column in COLUMNS)))
        cell_table = args.reference / "filter_table_cells.csv"
        mismatches = list(compare(cell_table, counts)) if cell_table.is_file() else []
        for message in mismatches:
            print(message, file=sys.stderr)
        if not cell_table.is_file():
            print("filter_table_cells.csv absent. Cell planning counts were not compared.", file=sys.stderr)
        invalid = any(counts["ALL"][column] for column in COLUMNS if column.startswith("invalid_"))
        return int(invalid or bool(mismatches))
    except (OSError, ValueError, TypeError, KeyError, csv.Error, sqlite3.Error) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
