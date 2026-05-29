#!/usr/bin/env python3
"""Select the bboxes relevant to a question / choices / answer / trace.

The previous bbox-ablation arms had two opposite failure modes:
- injection sprinkled <bbox> tags after every label mention (decoration);
- regen left the bbox info implicit and rarely produced an inline tag.

This module exists to support a middle path: pick only the detections
whose labels actually appear in the question, the choices, the gold
answer, or the original reasoning trace, with a small score×area
fallback when no label-based match exists. The selected list is what
the *Relevant visual evidence* block of the new trace cites; spatial
relations are derived only from these.

CLI:
    python select_relevant_bboxes.py --self-test
Self-test exits non-zero if any assertion fires.
"""
from __future__ import annotations
import argparse
import re
import sys
from typing import Iterable

Box = list[float]
Detection = tuple[str, Box]

# Very small stopword list — just enough to keep matches focused on
# content words. Not used for plural normalization.
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being",
    "by", "do", "does", "for", "from", "has", "have", "having",
    "if", "in", "into", "is", "it", "its", "of", "on", "or",
    "that", "the", "their", "this", "to", "was", "were", "with",
    "which", "what", "where", "who", "how", "why", "when",
})


def _word_variants(w: str) -> set[str]:
    """Return a small set of plural/singular variants for word `w`."""
    w = w.lower().strip()
    if not w:
        return set()
    out = {w}
    if w.endswith("ies") and len(w) > 3:
        out.add(w[:-3] + "y")
    elif w.endswith("es") and len(w) > 2:
        out.add(w[:-2])
    elif w.endswith("s") and len(w) > 1 and not w.endswith("ss"):
        out.add(w[:-1])
    else:
        out.add(w + "s")
        if w.endswith("y"):
            out.add(w[:-1] + "ies")
        else:
            out.add(w + "es")
    return out


_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z\-]*")


def build_word_bag(*texts: str) -> set[str]:
    """Lowercase content-word bag with plural/singular variants merged."""
    bag: set[str] = set()
    for t in texts:
        if not t:
            continue
        for tok in _TOKEN_RE.findall(t):
            tok_l = tok.lower()
            if tok_l in _STOPWORDS or len(tok_l) <= 2:
                continue
            bag.update(_word_variants(tok_l))
    return bag


def _box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _is_whole_image(b: Box, img_w: int, img_h: int, area_frac: float = 0.9) -> bool:
    return _box_area(b) >= area_frac * max(1, img_w * img_h)


def select_relevant_bboxes(
    question: str,
    choices: Iterable[str] | None,
    gold_answer: str | None,
    original_trace: str | None,
    detections: Iterable[Detection],
    img_w: int,
    img_h: int,
    *,
    max_k: int = 5,
    fallback_topk_by_score_area: int = 3,
    scores: Iterable[float] | None = None,
) -> list[Detection]:
    """Pick up to `max_k` detections relevant to the question/answer/trace.

    Matching is word-boundary on label tokens against the union of
    plural/singular variants of all content words in the texts. Multiple
    detections sharing a label are kept (each retained as its own pair)
    but the global cap of `max_k` is enforced — boxes are ranked by
    (text-match-strength, score*area) where score defaults to 1.0.
    Whole-image boxes are filtered.

    If no label-based match exists, fall back to the top
    `fallback_topk_by_score_area` detections by (score × area), again
    with whole-image filtering. This guarantees at least *some* evidence
    when detections are available, while still being cheap when labels
    do match.
    """
    choices = list(choices or [])
    dets = list(detections)
    if scores is not None:
        score_list = list(scores)
    else:
        score_list = [1.0] * len(dets)
    if len(score_list) != len(dets):
        score_list = [1.0] * len(dets)

    bag = build_word_bag(question, *choices, gold_answer or "", original_trace or "")

    keep: list[tuple[float, float, Detection]] = []  # (text_match, score*area, det)
    for (label, box), sc in zip(dets, score_list):
        if _is_whole_image(box, img_w, img_h):
            continue
        label_l = (label or "").lower().strip()
        if not label_l:
            continue
        variants = _word_variants(label_l)
        match_strength = 0.0
        for v in variants:
            if v in bag:
                match_strength = max(match_strength, 1.0)
                # bonus for the exact (non-pluralized) label
                if v == label_l:
                    match_strength = 2.0
                    break
        score_area = sc * _box_area(box)
        keep.append((match_strength, score_area, (label_l, box)))

    matched = [t for t in keep if t[0] > 0]
    if matched:
        # primary key: text match strength; secondary: score×area
        matched.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [t[2] for t in matched[:max_k]]

    # Fallback: pick top-k by score×area regardless of label match.
    keep.sort(key=lambda t: t[1], reverse=True)
    return [t[2] for t in keep[: max(1, fallback_topk_by_score_area)]]


# ---------------------------------------------------------------------------
# Self-test (no external dependency)
# ---------------------------------------------------------------------------

def _run_self_test() -> int:
    # Case 1: label matches a word in the question.
    sel = select_relevant_bboxes(
        question="What color is the dog?",
        choices=["red", "brown"],
        gold_answer=None,
        original_trace=None,
        detections=[("dog", [10, 10, 50, 60]), ("tree", [100, 100, 200, 200])],
        img_w=400,
        img_h=400,
    )
    assert sel and sel[0][0] == "dog", f"expected dog top, got {sel}"

    # Case 2: plural in the question, singular in the label.
    sel = select_relevant_bboxes(
        question="How many cats are there?",
        choices=["one", "two", "three"],
        gold_answer="two",
        original_trace=None,
        detections=[("cat", [10, 10, 30, 30]), ("cat", [40, 40, 70, 70])],
        img_w=400,
        img_h=400,
    )
    assert len(sel) == 2 and all(lab == "cat" for lab, _ in sel), f"{sel}"

    # Case 3: no label match → fallback to top score×area.
    sel = select_relevant_bboxes(
        question="What is shown?",
        choices=[],
        gold_answer=None,
        original_trace=None,
        detections=[("widget", [10, 10, 30, 30]), ("gadget", [40, 40, 200, 200])],
        img_w=400,
        img_h=400,
    )
    assert sel[0][0] == "gadget", f"fallback should pick larger box; got {sel}"

    # Case 4: whole-image box is filtered.
    sel = select_relevant_bboxes(
        question="Where is the dog?",
        choices=[],
        gold_answer=None,
        original_trace=None,
        detections=[
            ("dog", [10, 10, 30, 30]),
            ("background", [0, 0, 400, 400]),  # whole image
        ],
        img_w=400, img_h=400,
    )
    assert all(lab != "background" for lab, _ in sel), f"whole-image not filtered: {sel}"

    # Case 5: max_k enforced.
    dets = [(f"obj{i}", [10*i, 10*i, 10*i+5, 10*i+5]) for i in range(10)]
    sel = select_relevant_bboxes(
        question="see obj0 obj1 obj2 obj3 obj4 obj5 obj6 obj7 obj8 obj9",
        choices=[], gold_answer=None, original_trace=None,
        detections=dets, img_w=400, img_h=400, max_k=3,
    )
    assert len(sel) == 3, f"max_k not enforced: {len(sel)}"

    # Case 6: stopwords don't pollute the bag.
    sel = select_relevant_bboxes(
        question="Is the and from in on?",  # all stopwords
        choices=[], gold_answer=None, original_trace=None,
        detections=[("dog", [10, 10, 30, 30])], img_w=400, img_h=400,
    )
    # No matches → fallback returns the dog.
    assert sel and sel[0][0] == "dog", f"{sel}"

    print("[select_relevant_bboxes] self-test PASSED (6 cases)")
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
