#!/usr/bin/env python3
"""Per-question-type accuracy breakdown for an evaluated arm.

Given an eval results directory (containing the 5 benchmark JSONLs from
dev_test_eval_batched.py) and the trained-set qtype classification
(mapping idx → question_type/bbox_benefit), this would normally let us
compute accuracy stratified by qtype.

However the eval benchmarks (V*Bench / CV-Bench / MMVP / RWQA / MMStar)
are NOT the LGT training corpus — they are independent benchmarks. The
qtype classification we built (on LGT MCQ) doesn't carry over to them.

For an honest per-qtype eval breakdown we therefore re-classify each
benchmark example *in place* by running the same rule-based
classify_mcq_question_type.classify() on the benchmark question text
(via the benchmark HF loader). This yields one qtype per benchmark
sample, which we then join against the eval JSONL records' `idx` to
get (qtype, correct) pairs per benchmark.

Output: a markdown table per benchmark with accuracy-by-qtype, plus
an aggregated overall table.

Usage:
    python score_by_qtype.py \
        --eval-dir cs231n_project/outputs/eval_results_bbox_ablation/lgt_qtype_region_relation_4k_step125_test \
        --output   cs231n_project/docs/error_analysis_bbox_ablation_v3/qtype_breakdown_qtype_arm.md
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

SELF_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SELF_DIR))

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "data_gen" / "lgt_qtype_rr")); from classify_qtype import classify  # noqa: E402
from eval_hf import (
    DATASETS,
    adapt_vstar,
    adapt_cv_bench,
    adapt_mmvp,
    adapt_realworldqa,
    adapt_mmstar,
)  # noqa: E402

from datasets import load_dataset


def _question_for(doc, benchmark):
    """Best-effort extract question text from a benchmark doc."""
    if benchmark == "vstar_bench":
        _, q, _, _ = adapt_vstar(doc)
    elif benchmark == "cv_bench":
        _, q, _, _ = adapt_cv_bench(doc)
    elif benchmark == "mmvp":
        _, q, _, _ = adapt_mmvp(doc)
    elif benchmark == "realworldqa":
        _, q, _, _ = adapt_realworldqa(doc)
    elif benchmark == "mmstar":
        _, q, _, _ = adapt_mmstar(doc)
    else:
        q = ""
    return q or ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--output",   required=True)
    p.add_argument("--benchmarks", default="vstar_bench,cv_bench,mmvp,realworldqa,mmstar")
    args = p.parse_args()

    eval_dir = Path(args.eval_dir)
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]

    # Per-benchmark qtype lookup: idx -> qtype
    qtype_by_bench_idx = {}
    for bench in benchmarks:
        spec = DATASETS[bench]
        ds = load_dataset(spec["path"], name=spec["name"], split=spec["split"], token=True)
        # only test-split idxs (the same selection rule dev_test_eval uses)
        cache = {}
        for i in range(len(ds)):
            if (i % 5 == 0) == (False):  # test split (NOT dev)
                doc = ds[i]
                try:
                    q = _question_for(doc, bench)
                except Exception:
                    q = ""
                cache[i] = classify(q).get("question_type", "other_or_unclear")
        qtype_by_bench_idx[bench] = cache
        print(f"[qtype] {bench}: classified {len(cache)} test samples", file=sys.stderr)

    # Tally (qtype, bench) -> [n_correct, n_total]
    tally = defaultdict(lambda: [0, 0])
    overall = defaultdict(lambda: [0, 0])
    for bench in benchmarks:
        jsonl = eval_dir / f"{bench}.jsonl"
        if not jsonl.exists():
            print(f"[skip] {jsonl} missing", file=sys.stderr)
            continue
        with jsonl.open() as f:
            for line in f:
                r = json.loads(line)
                idx = r.get("idx")
                if idx is None:
                    continue
                qt = qtype_by_bench_idx[bench].get(idx, "other_or_unclear")
                ok = bool(r.get("correct"))
                tally[(qt, bench)][1] += 1
                tally[(qt, bench)][0] += int(ok)
                overall[qt][1] += 1
                overall[qt][0] += int(ok)

    out = []
    out.append(f"# Per-question-type accuracy — {eval_dir.name}\n")
    out.append("## Overall (across all 5 benchmarks)\n")
    out.append("| Question type | correct | total | accuracy |")
    out.append("|---|---:|---:|---:|")
    for qt, (k, n) in sorted(overall.items(), key=lambda kv: -kv[1][1]):
        out.append(f"| {qt} | {k} | {n} | {100*k/max(1,n):.2f}% |")
    out.append("")
    for bench in benchmarks:
        out.append(f"## {bench}\n")
        out.append("| Question type | correct | total | accuracy |")
        out.append("|---|---:|---:|---:|")
        rows = [(qt, *tally[(qt, bench)]) for qt in sorted({qt for (qt, b) in tally if b == bench})]
        rows = [(qt, k, n) for qt, k, n in rows if n > 0]
        rows.sort(key=lambda r: -r[2])
        for qt, k, n in rows:
            out.append(f"| {qt} | {k} | {n} | {100*k/max(1,n):.2f}% |")
        out.append("")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("\n".join(out))
    print(f"[done] {args.output}")
    print(f"  overall qtypes: {len(overall)}")


if __name__ == "__main__":
    main()
