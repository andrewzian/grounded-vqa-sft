#!/usr/bin/env python3
"""Rule-based MCQ question-type classifier.

Tags each MCQ example with:
- question_type  ∈ TAXONOMY
- bbox_benefit   ∈ {high, medium, low}
- confidence     ∈ [0.0, 1.0]
- rationale      str (which keywords matched)

Designed as the first stage of the question-type-aware grounded data
construction pipeline. Rule-based by design: deterministic, no model
inference required, fast over 30k LGT examples.

A future LLM-based classifier can plug in via the same JSON output
schema by writing an alternate CLI; downstream filter scripts only
read the schema.

Usage:
    python classify_mcq_question_type.py --self-test
    python classify_mcq_question_type.py \
        --input cs231n_project/data/normalized/lgt_sft_30k_train.normalized.json \
        --output cs231n_project/data/qtype_region_relation/qtype_classification.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path

# -----------------------------------------------------------------------------
# Taxonomy + keyword rules
# -----------------------------------------------------------------------------
TAXONOMY = [
    "spatial_relation",
    "containment_contact",
    "counting",
    "object_localization",
    "object_interaction",
    "size_comparison",
    "attribute_grounded",
    "global_scene",
    "commonsense",
    "OCR_text",
    "other_or_unclear",
]

# Each rule is (regex, weight). Higher cumulative weight wins.
# Keywords are case-insensitive; we compile word-boundary patterns.
RULES = {
    "spatial_relation": [
        (r"\b(left of|right of|above|below|under|over|on top of|"
         r"in front of|behind|beside|between|near to|next to|"
         r"closer|farther|farthest|nearest|adjacent)\b", 1.2),
        (r"\b(on the left|on the right|to the left|to the right)\b", 1.2),
        (r"\b(direction|orientation|side|where on)\b", 0.5),
    ],
    "containment_contact": [
        (r"\b(inside|outside|contain|contains|"
         r"containing|holds|enclosed|surrounded)\b", 0.8),
        (r"\b(touching|touch|attached|connected|stacked)\b", 0.6),
        # "X on the Y" / "X in the Y" pattern is containment-like.
        (r"\b(on the|in the) [a-z]+\?", 0.6),
    ],
    "counting": [
        (r"\bhow many\b", 1.5),
        (r"\b(number of|total of|count|count of|total)\b", 1.0),
    ],
    "object_localization": [
        (r"\bwhere is\b", 1.2),
        (r"\b(which (object|item|thing) (is|appears) (at|near|in))\b", 1.0),
        (r"\b(location|position|placed at|positioned)\b", 0.6),
    ],
    "object_interaction": [
        (r"\b(holding|carrying|wearing|riding|using|touching|"
         r"picking|grabbing|throwing|catching|kicking|hitting|"
         r"pushing|pulling|leaning on)\b", 1.0),
        (r"\b(looking at|facing|watching|pointing at)\b", 0.8),
        (r"\b(sitting on|standing on|lying on)\b", 0.8),
    ],
    "size_comparison": [
        (r"\b(bigger|smaller|larger|taller|shorter|widest|narrowest|"
         r"tallest|shortest|biggest|smallest|widest|tiniest)\b", 1.0),
        (r"\b(longer than|shorter than|bigger than|smaller than)\b", 1.2),
    ],
    "attribute_grounded": [
        # color/material/shape questions that also reference a region
        (r"\bwhat color\b", 0.6),
        (r"\bwhat (material|shape|texture)\b", 0.5),
        (r"\bwhich (one is|object is) (red|blue|green|yellow|black|white|"
         r"orange|purple|pink|brown|gray|grey)\b", 0.8),
    ],
    "global_scene": [
        (r"\bwhat (is the )?(scene|setting|place|location|environment)\b", 1.0),
        (r"\bwhat (kind of|type of) (place|scene|room|environment)\b", 1.0),
        (r"\bwhat (is happening|activity)\b", 0.8),
        (r"\b(indoor|outdoor|weather|time of day)\b", 0.5),
    ],
    "commonsense": [
        (r"\bwhy\b", 1.5),
        (r"\b(likely|purpose|reason|because|in order to)\b", 0.8),
        (r"\b(what (would|could|might) happen|what happens next)\b", 1.2),
        (r"\b(intent|intention|motivation)\b", 0.8),
    ],
    "OCR_text": [
        # Require "text" appear with reading context, not as a bare noun.
        (r"\b(sign|label|caption|letter|letters|digit|digits)\b", 1.0),
        (r"\b(word|words) (on|in|appear|written)\b", 1.0),
        (r"\b(read|reads|written|says|written on|spelled)\b", 1.0),
        (r"\bwhat does .{0,30} (say|read|spell)\b", 1.5),
        (r"\b(number on|date on|brand on)\b", 1.0),
    ],
}

# Compile once
COMPILED = {
    qt: [(re.compile(p, re.IGNORECASE), w) for p, w in rules]
    for qt, rules in RULES.items()
}

BBOX_BENEFIT_MAP = {
    "spatial_relation":    "high",
    "containment_contact": "high",
    "counting":            "high",
    "object_localization": "high",
    "object_interaction":  "high",
    "size_comparison":     "high",
    "attribute_grounded":  "medium",
    "global_scene":        "low",
    "commonsense":         "low",
    "OCR_text":            "low",
    "other_or_unclear":    "low",
}


def classify(question: str, choices=None):
    """Return dict with question_type, bbox_benefit, confidence, rationale."""
    if not question or not isinstance(question, str):
        return {
            "question_type": "other_or_unclear",
            "bbox_benefit": "low",
            "confidence": 0.0,
            "rationale": "empty or non-string question",
        }
    text = question.strip()
    scores = {}  # qt -> (score, matched_strs)
    for qt, rules in COMPILED.items():
        s = 0.0
        matched = []
        for pat, w in rules:
            m = pat.search(text)
            if m:
                s += w
                matched.append(m.group(0))
        if s > 0:
            scores[qt] = (s, matched)
    if not scores:
        return {
            "question_type": "other_or_unclear",
            "bbox_benefit": "low",
            "confidence": 0.0,
            "rationale": "no rule matched",
        }
    qt, (score, matched) = max(scores.items(), key=lambda kv: kv[1][0])
    # Confidence: normalised by 2.0 cap; ties → 0.5.
    conf = min(1.0, score / 2.0)
    if len(scores) > 1:
        # multiple categories matched — slight penalty
        conf *= 0.85
    rationale = f"matched: {', '.join(matched[:3])}"
    return {
        "question_type": qt,
        "bbox_benefit": BBOX_BENEFIT_MAP[qt],
        "confidence": round(conf, 3),
        "rationale": rationale,
    }


# -----------------------------------------------------------------------------
# Extract question + choices from a ShareGPT MCQ example
# -----------------------------------------------------------------------------
def _user_text(ex):
    msgs = ex.get("messages") or []
    for m in msgs:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        return part.get("text", "")
    return ""


CHOICES_RE = re.compile(r"\(([A-D])\)\s*([^()]+?)(?=\s*\([A-D]\)|$)", re.S)


def split_question_and_choices(user_text: str):
    """Strip choice block from user text to get the bare question."""
    if not user_text:
        return "", []
    choices = [(m.group(1), m.group(2).strip()) for m in CHOICES_RE.finditer(user_text)]
    if choices:
        # Question is whatever comes before the first "(A)"
        idx = user_text.find("(A)")
        question = user_text[:idx].strip() if idx > 0 else user_text
    else:
        question = user_text
    return question, [c[1] for c in choices]


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
SELF_TEST_CASES = [
    ("What is to the left of the cup?", "spatial_relation", "high"),
    ("Is the beetle on the paddle?", "containment_contact", "high"),
    ("How many dogs are visible?", "counting", "high"),
    ("Where is the red car?", "object_localization", "high"),
    ("What is the man holding?", "object_interaction", "high"),
    ("Which object is larger?", "size_comparison", "high"),
    ("What color is the object on the left?", "spatial_relation", "high"),  # "left" wins
    ("What is the scene shown in the image?", "global_scene", "low"),
    ("Why is the person using this object?", "commonsense", "low"),
    ("What does the sign say?", "OCR_text", "low"),
    ("Random unmatched text here", "other_or_unclear", "low"),
    ("How many cups are on the table?", "counting", "high"),
    ("What is sitting on the chair?", "object_interaction", "high"),
    ("What is in front of the door?", "spatial_relation", "high"),
]


def self_test():
    ok = 0
    for i, (q, exp_qt, exp_b) in enumerate(SELF_TEST_CASES, 1):
        r = classify(q)
        passed = r["question_type"] == exp_qt and r["bbox_benefit"] == exp_b
        ok += int(passed)
        mark = "✓" if passed else "✗"
        print(f"{mark} {i:2d}. q={q!r}")
        print(f"      expected: {exp_qt}/{exp_b}; got: {r['question_type']}/{r['bbox_benefit']} (conf={r['confidence']})")
    print(f"\nself-test: {ok}/{len(SELF_TEST_CASES)} passed")
    return ok == len(SELF_TEST_CASES)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", help="ShareGPT JSON path (list of examples)")
    p.add_argument("--output", help="JSONL output path (one record per example)")
    p.add_argument("--limit", type=int, default=0, help="0 = all")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        ok = self_test()
        sys.exit(0 if ok else 1)

    if not args.input or not args.output:
        p.error("--input and --output are required (or use --self-test)")

    data = json.load(open(args.input))
    if args.limit > 0:
        data = data[: args.limit]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    qtype_hist = {qt: 0 for qt in TAXONOMY}
    benefit_hist = {"high": 0, "medium": 0, "low": 0}

    with out_path.open("w") as f:
        for i, ex in enumerate(data):
            ut = _user_text(ex)
            question, choices = split_question_and_choices(ut)
            cls = classify(question, choices)
            rec = {
                "idx": i,
                "question": question[:300],
                "n_choices": len(choices),
                "question_type": cls["question_type"],
                "bbox_benefit": cls["bbox_benefit"],
                "confidence": cls["confidence"],
                "rationale": cls["rationale"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            qtype_hist[cls["question_type"]] += 1
            benefit_hist[cls["bbox_benefit"]] += 1

    n = len(data)
    print(f"[done] {n} examples → {out_path}")
    print("\nquestion_type distribution:")
    for qt in TAXONOMY:
        c = qtype_hist[qt]
        print(f"  {qt:<24} {c:6d}  ({100*c/max(1,n):5.1f}%)")
    print("\nbbox_benefit distribution:")
    for b in ["high", "medium", "low"]:
        c = benefit_hist[b]
        print(f"  {b:<10} {c:6d}  ({100*c/max(1,n):5.1f}%)")


if __name__ == "__main__":
    main()
