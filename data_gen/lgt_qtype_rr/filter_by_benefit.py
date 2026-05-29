#!/usr/bin/env python3
"""Split MCQ dataset by bbox-benefit using the qtype classifier output.

Inputs:
  --sft           ShareGPT JSON (the MCQ corpus, already answer-normalized).
  --classification JSONL produced by classify_mcq_question_type.py.

Outputs:
  --out-prefix    prefix; writes
        <prefix>_high.json
        <prefix>_medium.json
        <prefix>_low.json
        <prefix>_report.json

Each output is a ShareGPT-compatible JSON (list of examples) so that
build_qtype_region_relation_data.py can route them through different
trace constructors.
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sft", required=True)
    p.add_argument("--classification", required=True)
    p.add_argument("--out-prefix", required=True)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    data = json.load(open(args.sft))
    if args.limit > 0:
        data = data[: args.limit]
    cls_by_idx = {}
    with open(args.classification) as f:
        for line in f:
            r = json.loads(line)
            cls_by_idx[r["idx"]] = r

    buckets = {"high": [], "medium": [], "low": []}
    qtype_hist = Counter()
    benefit_hist = Counter()
    no_cls = 0

    for i, ex in enumerate(data):
        cls = cls_by_idx.get(i)
        if cls is None:
            no_cls += 1
            continue
        ex["metadata"] = dict(ex.get("metadata") or {})
        ex["metadata"]["question_type"] = cls["question_type"]
        ex["metadata"]["bbox_benefit"] = cls["bbox_benefit"]
        ex["metadata"]["qtype_confidence"] = cls["confidence"]
        ex["metadata"]["qtype_rationale"] = cls["rationale"]
        buckets[cls["bbox_benefit"]].append(ex)
        qtype_hist[cls["question_type"]] += 1
        benefit_hist[cls["bbox_benefit"]] += 1

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for b, examples in buckets.items():
        path = out_prefix.with_name(f"{out_prefix.name}_{b}.json")
        with path.open("w") as f:
            json.dump(examples, f, indent=2)
        print(f"  [{b}]  {len(examples):6d} → {path}")

    report = {
        "input_sft": args.sft,
        "input_classification": args.classification,
        "n_total": len(data),
        "n_classified": sum(benefit_hist.values()),
        "n_unclassified": no_cls,
        "qtype_distribution": dict(qtype_hist),
        "benefit_distribution": dict(benefit_hist),
        "out_files": {b: str(out_prefix.with_name(f"{out_prefix.name}_{b}.json")) for b in buckets},
    }
    rp = out_prefix.with_name(f"{out_prefix.name}_report.json")
    with rp.open("w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[report] → {rp}")
    print("\nbbox_benefit distribution:")
    for b in ["high", "medium", "low"]:
        c = benefit_hist[b]
        print(f"  {b:<10} {c:6d}  ({100*c/max(1,len(data)):5.1f}%)")


if __name__ == "__main__":
    main()
