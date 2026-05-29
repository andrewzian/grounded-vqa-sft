#!/usr/bin/env python3
"""Typed spatial-predicate utilities for region-to-relation grounded reasoning.

Module 3 of the pipeline described in
docs/REGION_TO_RELATION_GROUNDED_REASONING.md. Every predicate here is a
pure function of bbox coordinates (and, where directional, the image
dimensions). The module is CPU-only and has no third-party deps.

Re-exports the geometric primitives from ``derive_bbox_relations`` under
the names the design doc uses (``compute_center``, ``compute_area``,
``is_inside``) so callers can import everything from one place. New
helpers added on top:

  - ``relation_left_right``, ``relation_above_below``,
    ``relation_overlap``, ``relation_size`` — typed predicate strings
    (e.g., ``"dog is left_of tree"``) for use inside the
    *Derived spatial evidence* block.
  - ``count_by_label`` / ``derive_count_relations`` — label-count
    predicates (e.g., ``"count(dog) = 3"``).
  - ``derive_pairwise_relations`` — aggregator that walks the selected
    detections and emits one predicate string per pair, deduplicated and
    capped at ``max_pairs``.
  - ``format_evidence_block_v2`` and ``format_derived_block`` — the two
    structured-text blocks consumed by Module 4. Note: ``_v2`` is used
    only to distinguish from ``derive_bbox_relations.format_evidence_block``,
    which is similar but does not need the literal header for our
    validator's section-header check.

CLI: ``python region_relation_utils.py --self-test``.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from derive_bbox_relations import (  # type: ignore  # noqa: E402
    box_area as compute_area,
    box_center as compute_center,
    contains as is_inside,
    iou,
)
from select_relevant_bboxes import _word_variants  # type: ignore  # noqa: E402

Box = list[float]
Detection = tuple[str, Box]

# Thresholds (kept in lockstep with the design doc §6).
DIRECTIONAL_FRAC_THRESH = 0.10   # center-x / center-y separation as fraction of img dim
OVERLAP_IOU_THRESH = 0.05        # below this, no `overlaps` predicate
SIZE_RATIO_THRESH = 1.5          # area_a / area_b ≥ this → larger; ≤ 1/this → smaller


# ---------------------------------------------------------------------------
# Pairwise typed predicates
# ---------------------------------------------------------------------------

def relation_left_right(
    a_label: str, a: Box, b_label: str, b: Box, img_w: int,
) -> str | None:
    """Return ``"<a_label> is left_of <b_label>"`` (or right_of), else None."""
    cx_a, _ = compute_center(a)
    cx_b, _ = compute_center(b)
    thresh = max(1.0, DIRECTIONAL_FRAC_THRESH * float(img_w))
    if cx_a + thresh < cx_b:
        return f"{a_label} is left_of {b_label}"
    if cx_b + thresh < cx_a:
        return f"{a_label} is right_of {b_label}"
    return None


def relation_above_below(
    a_label: str, a: Box, b_label: str, b: Box, img_h: int,
) -> str | None:
    """Return ``"<a_label> is above <b_label>"`` (or below), else None."""
    _, cy_a = compute_center(a)
    _, cy_b = compute_center(b)
    thresh = max(1.0, DIRECTIONAL_FRAC_THRESH * float(img_h))
    if cy_a + thresh < cy_b:
        return f"{a_label} is above {b_label}"
    if cy_b + thresh < cy_a:
        return f"{a_label} is below {b_label}"
    return None


def relation_overlap(
    a_label: str, a: Box, b_label: str, b: Box,
) -> str | None:
    """Return ``"<a> overlaps <b> (IoU=…)"`` when IoU≥threshold else None."""
    v = iou(a, b)
    if v >= OVERLAP_IOU_THRESH:
        return f"{a_label} overlaps {b_label} (IoU={v:.2f})"
    return None


def relation_size(
    a_label: str, a: Box, b_label: str, b: Box,
) -> str:
    """Return ``"<a> is larger_than <b>"``, ``smaller_than``, or ``similar_in_size_to``."""
    area_a = compute_area(a)
    area_b = compute_area(b)
    if area_a <= 0 or area_b <= 0:
        return f"{a_label} is similar_in_size_to {b_label}"
    ratio = area_a / area_b
    if ratio >= SIZE_RATIO_THRESH:
        return f"{a_label} is larger_than {b_label}"
    if ratio <= 1.0 / SIZE_RATIO_THRESH:
        return f"{a_label} is smaller_than {b_label}"
    return f"{a_label} is similar_in_size_to {b_label}"


def _containment_predicate(
    a_label: str, a: Box, b_label: str, b: Box,
) -> str | None:
    """If one box geometrically contains the other, return the predicate string."""
    if is_inside(a, b):
        return f"{b_label} is inside {a_label}"
    if is_inside(b, a):
        return f"{a_label} is inside {b_label}"
    return None


# ---------------------------------------------------------------------------
# Aggregators
# ---------------------------------------------------------------------------

def derive_pairwise_relations(
    selected: Iterable[Detection],
    img_w: int,
    img_h: int,
    *,
    max_pairs: int = 6,
    include_size: bool = True,
) -> list[str]:
    """Walk pairs of selected detections; return one predicate per pair.

    Containment short-circuits the directional predicates so we don't say
    "X is inside Y" AND "X is left_of Y" in the same line — containment
    is the stronger signal. Overlap is only emitted when neither
    containment nor a directional predicate applies.
    """
    sel = list(selected)
    n = len(sel)
    if n < 2:
        return []
    # Rank pairs by (IoU + distinct-label bonus + tiny area term) so the
    # most informative pairs come first when max_pairs caps the list.
    ranked: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            a_lab, a_box = sel[i]
            b_lab, b_box = sel[j]
            distinct = 0.1 if a_lab != b_lab else 0.0
            area = math.sqrt(max(1.0, compute_area(a_box) * compute_area(b_box)))
            ranked.append((iou(a_box, b_box) + distinct + 1e-6 * area, i, j))
    ranked.sort(key=lambda t: t[0], reverse=True)

    out: list[str] = []
    seen: set[str] = set()
    for _, i, j in ranked[:max_pairs]:
        a_lab, a_box = sel[i]
        b_lab, b_box = sel[j]
        contain = _containment_predicate(a_lab, a_box, b_lab, b_box)
        if contain is not None:
            if contain not in seen:
                out.append(contain)
                seen.add(contain)
            if include_size:
                s = relation_size(a_lab, a_box, b_lab, b_box)
                if s not in seen:
                    out.append(s)
                    seen.add(s)
            continue
        lr = relation_left_right(a_lab, a_box, b_lab, b_box, img_w)
        if lr is not None and lr not in seen:
            out.append(lr)
            seen.add(lr)
        ab = relation_above_below(a_lab, a_box, b_lab, b_box, img_h)
        if ab is not None and ab not in seen:
            out.append(ab)
            seen.add(ab)
        if lr is None and ab is None:
            ov = relation_overlap(a_lab, a_box, b_lab, b_box)
            if ov is not None and ov not in seen:
                out.append(ov)
                seen.add(ov)
        if include_size:
            s = relation_size(a_lab, a_box, b_lab, b_box)
            if s not in seen:
                out.append(s)
                seen.add(s)
    return out


def count_by_label(detections: Iterable[Detection]) -> dict[str, int]:
    """Return a {label: count} mapping for the input detections (case-folded)."""
    c: Counter[str] = Counter()
    for label, _ in detections:
        if label and label.strip():
            c[label.lower().strip()] += 1
    return dict(c)


def derive_count_relations(
    detections: Iterable[Detection],
    question_bag: set[str] | None = None,
    *,
    min_count: int = 2,
) -> list[str]:
    """Emit ``"count(label) = n"`` lines, gated by question relevance.

    Only labels whose singular/plural form is present in ``question_bag``
    are emitted (this prevents the dataset from screaming counts for
    irrelevant clutter). ``count = 1`` lines are suppressed by default
    because they're trivially uninformative.
    """
    counts = count_by_label(detections)
    out: list[str] = []
    for label, n in sorted(counts.items()):
        if n < min_count:
            continue
        if question_bag is not None:
            variants = _word_variants(label)
            if not any(v in question_bag for v in variants):
                continue
        out.append(f"count({label}) = {n}")
    return out


# ---------------------------------------------------------------------------
# Formatting (literal headers required by the validator)
# ---------------------------------------------------------------------------

EVIDENCE_HEADER = "Relevant visual evidence:"
DERIVED_HEADER = "Derived spatial evidence:"


def format_evidence_block_v2(selected: Iterable[Detection]) -> str:
    """Return the *Relevant visual evidence* block (literal header required)."""
    sel = list(selected)
    if not sel:
        return f"{EVIDENCE_HEADER}\n(no detections available)"
    lines = [EVIDENCE_HEADER]
    for i, (label, box) in enumerate(sel, 1):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        lines.append(f"{i}. {label}: <bbox>{x1},{y1},{x2},{y2}</bbox>")
    return "\n".join(lines)


def format_derived_block(
    pairwise: Iterable[str],
    counts: Iterable[str] | None = None,
) -> str:
    """Return the *Derived spatial evidence* block.

    Pairwise predicates render first (most readers care about them more
    than counts); count predicates follow.
    """
    pw = list(pairwise)
    ct = list(counts or [])
    if not pw and not ct:
        return f"{DERIVED_HEADER}\n- (no relations to derive)"
    lines = [DERIVED_HEADER]
    for p in pw:
        lines.append(f"- {p}.")
    for c in ct:
        lines.append(f"- {c}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _run_self_test() -> int:
    # compute_center / compute_area
    cx, cy = compute_center([10, 20, 30, 40])
    assert (cx, cy) == (20.0, 30.0), (cx, cy)
    assert compute_area([10, 20, 30, 40]) == 20.0 * 20.0

    # iou
    assert iou([0, 0, 10, 10], [5, 5, 15, 15]) > 0.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0

    # is_inside
    assert is_inside([0, 0, 100, 100], [10, 10, 50, 50])
    assert not is_inside([10, 10, 50, 50], [0, 0, 100, 100])

    # left/right with explicit threshold (>=10% of img_w=500 = 50px center separation)
    assert relation_left_right("dog", [10, 10, 30, 30], "tree", [200, 10, 230, 30], 500) == "dog is left_of tree"
    assert relation_left_right("tree", [200, 10, 230, 30], "dog", [10, 10, 30, 30], 500) == "tree is right_of dog"
    assert relation_left_right("a", [10, 10, 20, 20], "b", [12, 10, 22, 20], 500) is None

    # above/below
    assert relation_above_below("roof", [100, 10, 200, 30], "door", [100, 200, 200, 280], 300) == "roof is above door"
    assert relation_above_below("door", [100, 200, 200, 280], "roof", [100, 10, 200, 30], 300) == "door is below roof"
    assert relation_above_below("a", [10, 10, 20, 20], "b", [10, 12, 20, 22], 300) is None

    # overlap
    txt = relation_overlap("a", [0, 0, 10, 10], "b", [5, 5, 15, 15])
    assert txt is not None and "overlaps" in txt
    assert relation_overlap("a", [0, 0, 10, 10], "b", [50, 50, 60, 60]) is None

    # size
    assert relation_size("big", [0, 0, 100, 100], "small", [0, 0, 10, 10]) == "big is larger_than small"
    assert relation_size("small", [0, 0, 10, 10], "big", [0, 0, 100, 100]) == "small is smaller_than big"
    assert relation_size("a", [0, 0, 10, 10], "b", [0, 0, 11, 11]) == "a is similar_in_size_to b"

    # count_by_label
    counts = count_by_label([("Cat", [0]*4), ("cat", [0]*4), ("dog", [0]*4)])
    assert counts == {"cat": 2, "dog": 1}, counts

    # derive_count_relations: gated by question bag (cat in bag → emitted; dog not in bag → suppressed)
    bag = {"cat", "cats"}
    rels = derive_count_relations(
        [("cat", [0]*4), ("cat", [0]*4), ("dog", [0]*4)], bag,
    )
    assert rels == ["count(cat) = 2"], rels
    # Unbounded (no bag): count=1 is still suppressed.
    rels = derive_count_relations([("cat", [0]*4), ("dog", [0]*4)], None)
    assert rels == [], rels

    # derive_pairwise_relations: 2 boxes → at least one predicate.
    sel = [("dog", [10, 100, 50, 200]), ("tree", [300, 100, 400, 200])]
    rels = derive_pairwise_relations(sel, 500, 300)
    joined = " | ".join(rels)
    assert "left_of" in joined, joined
    assert "similar_in_size_to" in joined or "larger_than" in joined or "smaller_than" in joined, joined

    # Containment short-circuits left/right.
    sel = [("rug", [10, 10, 200, 200]), ("ant", [50, 50, 60, 60])]
    rels = derive_pairwise_relations(sel, 400, 400)
    joined = " | ".join(rels)
    assert "inside" in joined, joined
    assert "left_of" not in joined and "right_of" not in joined, joined

    # format_evidence_block_v2 — literal header
    ev = format_evidence_block_v2([("dog", [10, 10, 50, 60])])
    assert ev.startswith(EVIDENCE_HEADER), ev
    assert "<bbox>10,10,50,60</bbox>" in ev

    # Empty selection → still has the header.
    ev0 = format_evidence_block_v2([])
    assert ev0.startswith(EVIDENCE_HEADER) and "no detections" in ev0, ev0

    # format_derived_block — literal header, pairwise then counts
    block = format_derived_block(["dog is left_of tree"], ["count(cat) = 2"])
    assert block.startswith(DERIVED_HEADER)
    assert "- dog is left_of tree." in block
    assert "- count(cat) = 2" in block

    # Empty derived block still has header + sentinel.
    b0 = format_derived_block([], [])
    assert b0.startswith(DERIVED_HEADER) and "(no relations" in b0, b0

    print("[region_relation_utils] self-test PASSED")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return _run_self_test()
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
