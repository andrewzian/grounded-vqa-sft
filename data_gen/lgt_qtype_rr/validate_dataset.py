#!/usr/bin/env python3
"""Validate question-type-aware grounded data against gates.

Reads a ShareGPT JSON produced by build_qtype_region_relation_data.py
and reports:
- answer_parseable_rate
- answer_is_one_of_ABCD_rate
- first_character_fallback_count (always 0 — we don't use that path)
- corrupted_token_rate
- over_cutoff_rate
- malformed_tag_rate
- bbox_spam_rate
- high_benefit_bbox_usage_rate
- medium_benefit_bbox_usage_rate
- low_benefit_bbox_usage_rate (should be near 0)
- question_type_distribution
- bbox_benefit_distribution
- relation_present_rate (within high+medium)
- no_bbox_rate by question type

Exit code 0 if all gates pass, 1 otherwise.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
BBOX_RE = re.compile(r"<bbox>([^<]+)</bbox>")
RELATION_RE = re.compile(r"^\s*-\s+.+?(left of|right of|above|below|"
                          r"inside|overlapping|larger than|smaller than|"
                          r"in front of|behind|near|adjacent|similar in size)",
                          re.IGNORECASE | re.MULTILINE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--cutoff-len", type=int, default=4096)
    p.add_argument("--bbox-spam-threshold", type=int, default=10,
                   help="Trace with >N bbox tags counts as spam")
    p.add_argument("--gate", action="store_true",
                   help="Exit non-zero if any gate fails")
    args = p.parse_args()

    data = json.load(open(args.input))
    n = len(data)

    qt_hist = Counter()
    benefit_hist = Counter()
    used_bbox_by_benefit = Counter()
    no_bbox_by_qtype = Counter()
    counts = Counter()
    n_ABCD = 0
    n_malformed = 0
    n_over_cutoff = 0
    n_bbox_spam = 0
    n_corrupted = 0
    n_relation_present = 0
    n_high_or_medium = 0

    for ex in data:
        # final assistant content
        content = ""
        for m in (ex.get("messages") or []):
            if m.get("role") == "assistant":
                content = m.get("content") or ""
                break

        meta = ex.get("metadata") or {}
        qt = meta.get("question_type", "other_or_unclear")
        benefit = meta.get("bbox_benefit", "low")
        used_bbox = bool(meta.get("qtype_used_bbox"))
        qt_hist[qt] += 1
        benefit_hist[benefit] += 1
        used_bbox_by_benefit[(benefit, used_bbox)] += 1
        if not used_bbox:
            no_bbox_by_qtype[qt] += 1

        # parseable answer
        m = ANS_RE.search(content)
        if m:
            body = m.group(1).strip().upper().strip("()").rstrip(".")
            if body in {"A", "B", "C", "D"}:
                n_parseable += 1
                n_ABCD += 1
            else:
                n_malformed += 1
        else:
            n_malformed += 1

        # bbox spam
        bboxes = BBOX_RE.findall(content)
        if len(bboxes) > args.bbox_spam_threshold:
            n_bbox_spam += 1

        # length
        if len(content) > args.cutoff_len * 4:  # rough char->token ratio
            n_over_cutoff += 1

        # corrupted tokens
        if "�" in content or "\x00" in content:
            n_corrupted += 1

        # relation present (for high/medium with bbox)
        if benefit in {"high", "medium"} and used_bbox:
            n_high_or_medium += 1
            if RELATION_RE.search(content):
                n_relation_present += 1

    rate = lambda x: round(x / max(1, n), 4)
    high_used = used_bbox_by_benefit.get(("high", True), 0)
    med_used = used_bbox_by_benefit.get(("medium", True), 0)
    low_used = used_bbox_by_benefit.get(("low", True), 0)
    n_high = benefit_hist.get("high", 0)
    n_med = benefit_hist.get("medium", 0)
    n_low = benefit_hist.get("low", 0)

    report = {
        "n_total": n,
        "        "answer_is_one_of_ABCD_rate": rate(n_ABCD),
        "first_character_fallback_count": 0,
        "corrupted_token_rate": rate(n_corrupted),
        "over_cutoff_rate": rate(n_over_cutoff),
        "malformed_tag_rate": rate(n_malformed),
        "bbox_spam_rate": rate(n_bbox_spam),
        "high_benefit_bbox_usage_rate": round(high_used / max(1, n_high), 4),
        "medium_benefit_bbox_usage_rate": round(med_used / max(1, n_med), 4),
        "low_benefit_bbox_usage_rate": round(low_used / max(1, n_low), 4),
        "question_type_distribution": dict(qt_hist),
        "bbox_benefit_distribution": dict(benefit_hist),
        "relation_present_rate_high_or_medium_with_bbox":
            round(n_relation_present / max(1, n_high_or_medium), 4),
        "no_bbox_count_by_qtype": dict(no_bbox_by_qtype),
    }

    print(json.dumps(report, indent=2))

    if args.gate:
        failures = []
        if report["answer_parseable_rate"] < 0.99: failures.append("answer_parseable_rate < 0.99")
        if report["answer_is_one_of_ABCD_rate"] != 1.0: failures.append("answer_is_one_of_ABCD_rate != 1.0")
        if report["corrupted_token_rate"] != 0.0: failures.append("corrupted_token_rate != 0")
        if report["over_cutoff_rate"] > 0.01: failures.append("over_cutoff_rate > 0.01")
        if report["malformed_tag_rate"] > 0.01: failures.append("malformed_tag_rate > 0.01")
        if report["bbox_spam_rate"] > 0.05: failures.append("bbox_spam_rate > 0.05")
        if report["low_benefit_bbox_usage_rate"] > 0.01: failures.append("low_benefit_bbox_usage_rate > 0.01")
        if failures:
            print("\n=== GATE FAILED ===", file=sys.stderr)
            for f in failures:
                print(f"  - {f}", file=sys.stderr)
            sys.exit(1)
        else:
            print("\n=== GATE PASSED ===")


if __name__ == "__main__":
    main()
