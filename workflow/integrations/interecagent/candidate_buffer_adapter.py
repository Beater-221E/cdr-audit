"""Repair only upstream CandidateBuffer's implicit full-catalog initialization.

The upstream implementation assumes ``range(1, len(corpus))``. BaseGallery
already uses actual item IDs as its DataFrame index, so that range can omit a
valid last ID or invent IDs in a sparse catalog. No vendor files are changed.
"""
from numbers import Integral


def catalog_item_ids(item_corups):
    """Return unique non-padding IDs in the upstream numeric ordering.

    A loaded BaseGallery has an ``id`` index. Accept an ``id`` column as well
    for the offline resource check before BaseGallery initializes embeddings.
    Reject ambiguous, duplicate or non-integral identifiers instead of guessing.
    """
    frame = item_corups.corups
    if "id" in frame.columns:
        values = frame["id"].tolist()
    elif frame.index.name == "id":
        values = frame.index.tolist()
    else:
        raise ValueError("The corpus must expose its actual item IDs as id column/index")
    ids = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("Item IDs must be integers, not inferred row positions")
        value = int(value)
        if value < 0:
            raise ValueError("Negative item IDs are not supported by the upstream tools")
        ids.append(value)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate corpus item IDs")
    return sorted(value for value in ids if value != 0)


def make_candidate_buffer_class(upstream_class):
    """Subclass an explicitly supplied upstream class; preserve other behavior.

    In particular, do not apply num_limit to the initial catalog. Upstream
    applies it when a tool updates the buffer. clear() still preserves tracker,
    and replan()/init_candidates()/update() keep their upstream semantics.
    The factory also permits CPU tests without constructing the embedding model.
    """
    class CatalogIDCandidateBuffer(upstream_class):
        def __init__(self, item_corups, num_limit=None):
            super().__init__(item_corups, num_limit=num_limit)
            self.memory = catalog_item_ids(self.item_corups)

        def clear(self):
            super().clear()
            self.memory = catalog_item_ids(self.item_corups)

    CatalogIDCandidateBuffer.__name__ = "CatalogIDCandidateBuffer"
    CatalogIDCandidateBuffer.__qualname__ = "CatalogIDCandidateBuffer"
    return CatalogIDCandidateBuffer


def buffer_boundary_audit(item_corups):
    actual = catalog_item_ids(item_corups)
    original = list(range(1, len(item_corups)))
    return {
        "adapter": "actual_catalog_ids_init_and_clear_only",
        "actual_nonpadding_count": len(actual),
        "actual_min_id": min(actual) if actual else None,
        "actual_max_id": max(actual) if actual else None,
        "upstream_default_count": len(original),
        "upstream_missing_actual_ids": sorted(set(actual) - set(original)),
        "upstream_nonexistent_ids": sorted(set(original) - set(actual)),
        "padding_id_excluded": 0,
        "initial_num_limit_behavior": "unchanged_unlimited_full_catalog",
    }
