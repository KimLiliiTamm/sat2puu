"""Build national composition labels from a frozen Metsaregister WFS response."""

from collections.abc import Collection, Iterable, Mapping


SPECIES = ("MA", "KS", "KU", "LV", "LM", "HB", "OTHER")


def first_layer_percentages(
    stand_id: int, features: Iterable[Mapping], *, known_species: Collection[str]
) -> dict[str, int] | None:
    """Aggregate all first-layer elements for one unambiguous parent.

    The caller supplies complete GeoJSON features and the species-code dictionary
    for their source snapshot. Keep the original records, IDs and versions for
    provenance. An absent first layer returns None. Inconsistent records raise
    ValueError so the producer can record a quarantine reason.
    """
    shares = dict.fromkeys(SPECIES, 0)
    feature_ids = set()
    source_ids = set()
    for feature in features:
        row = feature.get("properties")
        if not isinstance(row, Mapping) or row.get("eraldis_id") != stand_id:
            raise ValueError(f"stand {stand_id}: invalid element or parent ID")
        layer = row.get("rinne_kood")
        if not isinstance(layer, str) or not layer.strip():
            raise ValueError(f"stand {stand_id}: missing layer code")
        if layer != "1":
            continue
        feature_id = feature.get("id")
        source_id = row.get("sys_id")
        if not isinstance(feature_id, str) or not feature_id.strip() or type(source_id) is not int:
            raise ValueError(f"stand {stand_id}: missing element identity")
        if feature_id in feature_ids or source_id in source_ids:
            raise ValueError(f"stand {stand_id}: repeated first-layer source identity")
        feature_ids.add(feature_id)
        source_ids.add(source_id)

        code = row.get("puuliik_kood")
        if not isinstance(code, str) or not code.strip() or code not in known_species:
            raise ValueError(f"stand {stand_id}: unrecognized species code {code!r}")
        percentage = row.get("osakaal")
        if type(percentage) is not int or not 0 <= percentage <= 100:
            raise ValueError(f"stand {stand_id}: invalid osakaal {percentage!r}")
        group = code if code in shares else "OTHER"
        shares[group] += percentage

    if not source_ids:
        return None
    total = sum(shares.values())
    if total != 100:
        raise ValueError(f"stand {stand_id}: first-layer coefficients sum to {total}, expected 100")
    return shares
