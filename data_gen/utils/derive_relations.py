#!/usr/bin/env python3
"""Derive simple spatial relations from selected bboxes.

Given a small list of (label, [x1,y1,x2,y2]) detections plus the image
dimensions, produce a human-readable block of derived relations such as
left/right/above/below/inside/overlapping plus relative size and center
distance. The block is what goes into the *Derived visual relations*
section of the new selective-bbox SFT trace.

The module is pure-CPU and has no third-party dependencies.

CLI:
    python derive_bbox_relations.py --self-test
"""
from __future__ import annotations
import argparse
import math
import sys
from typing import Iterable

Box = list[float]
Detection = tuple[str, Box]


def box_center(b: Box) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def contains(outer: Box, inner: Box, tol: float = 4.0) -> bool:
    """Return True if `inner` lies inside `outer` within a few-pixel tolerance."""
    return (
        outer[0] - tol <= inner[0]
        and outer[1] - tol <= inner[1]
        and outer[2] + tol >= inner[2]
        and outer[3] + tol >= inner[3]
        and box_area(inner) <= box_area(outer)
    )


def _size_relation(a: Box, b: Box) -> str:
    aa, ab = box_area(a), box_area(b)
    if ab <= 0 or aa <= 0:
        return "similar in size to"
    ratio = aa / ab
    if ratio >= 1.5:
        return "larger than"
    if ratio <= 1.0 / 1.5:
        return "smaller than"
    return "similar in size to"


def derive_pairwise_relation(
    label_a: str,
    box_a: Box,
    label_b: str,
    box_b: Box,
    img_w: int,
    img_h: int,
) -> str:
    """One-line description summarizing the spatial relation a→b."""
    cx_a, cy_a = box_center(box_a)
    cx_b, cy_b = box_center(box_b)
    iou_ab = iou(box_a, box_b)
    parts: list[str] = []

    # Containment first (cleanest signal).
    if contains(box_a, box_b):
        parts.append(f"{label_b} is inside {label_a}")
    elif contains(box_b, box_a):
        parts.append(f"{label_a} is inside {label_b}")
    else:
        # Horizontal: only call it left/right if delta exceeds 10% of width.
        dx_thresh = max(1.0, 0.10 * img_w)
        if cx_a + dx_thresh < cx_b:
            parts.append(f"{label_a} is left of {label_b}")
        elif cx_b + dx_thresh < cx_a:
            parts.append(f"{label_a} is right of {label_b}")
        # Vertical: same threshold logic.
        dy_thresh = max(1.0, 0.10 * img_h)
        if cy_a + dy_thresh < cy_b:
            parts.append(f"{label_a} is above {label_b}")
        elif cy_b + dy_thresh < cy_a:
            parts.append(f"{label_a} is below {label_b}")
        # Overlap (only mention if non-trivial and not contained).
        if iou_ab >= 0.05:
            parts.append(f"overlapping with IoU={iou_ab:.2f}")
        elif not parts:
            # No directional and no overlap → say "near" or "far" via normalized distance.
            diag = math.sqrt(max(1, img_w) ** 2 + max(1, img_h) ** 2)
            d = math.hypot(cx_a - cx_b, cy_a - cy_b) / diag
            parts.append(
                "near " + label_b if d < 0.15 else f"far from {label_b}"
            )

    # Always include the size comparison and the two centers (compact).
    parts.append(f"{label_a} {_size_relation(box_a, box_b)} {label_b}")
    center_str = (
        f"{label_a} center=({cx_a:.0f},{cy_a:.0f}); "
        f"{label_b} center=({cx_b:.0f},{cy_b:.0f})"
    )
    return "; ".join(parts) + " (" + center_str + ")"


def _pairs_greedy(selected: list[Detection], max_pairs: int) -> list[tuple[Detection, Detection]]:
    """Yield up to `max_pairs` pairs in order of decreasing IoU+area-product.
    Greedy across distinct-label pairs first, then any pairs."""
    pairs: list[tuple[float, Detection, Detection]] = []
    n = len(selected)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = selected[i], selected[j]
            distinct_label_bonus = 0.1 if a[0] != b[0] else 0.0
            iou_ab = iou(a[1], b[1])
            area_term = math.sqrt(box_area(a[1]) * box_area(b[1]))
            score = iou_ab + distinct_label_bonus + 1e-6 * area_term
            pairs.append((score, a, b))
    pairs.sort(key=lambda t: t[0], reverse=True)
    return [(a, b) for (_, a, b) in pairs[:max_pairs]]


def format_relations_block(
    selected: Iterable[Detection],
    img_w: int,
    img_h: int,
    *,
    max_pairs: int = 6,
) -> str:
    """Build the multi-line 'Derived visual relations:' text."""
    sel = list(selected)
    lines: list[str] = ["Derived visual relations:"]
    if len(sel) == 0:
        lines.append("- (no detections to derive relations from)")
        return "\n".join(lines)
    if len(sel) == 1:
        lab, box = sel[0]
        cx, cy = box_center(box)
        lines.append(
            f"- {lab} center=({cx:.0f},{cy:.0f}); area={box_area(box):.0f} px^2 "
            f"({100*box_area(box)/max(1, img_w*img_h):.1f}% of image)"
        )
        return "\n".join(lines)
    for a, b in _pairs_greedy(sel, max_pairs):
        lines.append("- " + derive_pairwise_relation(a[0], a[1], b[0], b[1], img_w, img_h))
    return "\n".join(lines)


def format_evidence_block(
    selected: Iterable[Detection],
) -> str:
    """Build the multi-line 'Relevant visual evidence:' text."""
    sel = list(selected)
    if not sel:
        return "Relevant visual evidence: (none available)"
    lines = ["Relevant visual evidence:"]
    for i, (label, box) in enumerate(sel, 1):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        lines.append(f"{i}. {label}: <bbox>{x1},{y1},{x2},{y2}</bbox>")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _run_self_test() -> int:
    # Contains: small inside large.
    small = [50, 50, 80, 80]
    big = [10, 10, 200, 200]
    assert contains(big, small)
    assert not contains(small, big)

    # IoU sanity.
    assert iou([0, 0, 10, 10], [5, 5, 15, 15]) > 0.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0

    # Pairwise relation: dog left of tree.
    txt = derive_pairwise_relation("dog", [10, 100, 50, 200], "tree", [300, 100, 400, 200], 500, 300)
    assert "left of" in txt, txt

    # Vertical: roof above door.
    txt = derive_pairwise_relation("roof", [100, 10, 200, 50], "door", [120, 200, 180, 290], 500, 300)
    assert "above" in txt, txt

    # Inside relation surfaces.
    txt = derive_pairwise_relation("ant", [55, 55, 65, 65], "rug", [10, 10, 200, 200], 400, 400)
    assert "inside" in txt, txt

    # Full evidence block.
    ev = format_evidence_block([("dog", [10, 10, 50, 60]), ("tree", [100, 100, 200, 200])])
    assert ev.startswith("Relevant visual evidence:") and "<bbox>10,10,50,60</bbox>" in ev

    # Full relations block (2 boxes → 1 pair line).
    rel = format_relations_block(
        [("dog", [10, 100, 50, 200]), ("tree", [300, 100, 400, 200])], 500, 300
    )
    assert "Derived visual relations:" in rel and "left of" in rel, rel

    # Single-box relations block falls back to center+area.
    rel1 = format_relations_block([("dog", [10, 10, 50, 60])], 400, 400)
    assert "center=" in rel1 and "% of image" in rel1, rel1

    # Empty relations block.
    rel0 = format_relations_block([], 400, 400)
    assert "no detections" in rel0, rel0

    print("[derive_bbox_relations] self-test PASSED (8 cases)")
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
