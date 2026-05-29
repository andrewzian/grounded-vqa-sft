#!/usr/bin/env python3
"""Aggregate the 4-way bbox-ablation evaluation results plus baselines.

Reads:
  - cs231n_project/outputs/eval_results_bbox_ablation/{arm}_step*_{dev,test}/summary.json
    for arm in {lpt_bbox_inject, lpt_bbox_regen, lgt_bbox_inject, lgt_bbox_regen}.
  - cs231n_project/outputs/eval_devtest/{baseline}_step*_{dev,test}/summary.json
    for the three published baselines (zero_shot, sft_lpt, sft_lgt).

Selection policy per model row:
  - Among all (step, split=dev) summaries, compute the dev average across the
    five benchmarks (vstar_bench, cv_bench, mmvp, realworldqa, mmstar). The
    checkpoint with the highest dev average is "best". The reported numbers
    come from that step's TEST summary. If --step N is given, use that step
    instead of the dev-best one.
  - If --top-k > 1, the top-K dev steps are reported as sub-rows (avg test
    accuracy across them is the headline number).
  - If a row has no dev summaries at all, fall back to the most recent test
    summary (and warn). If neither is present, every cell is the missing-data
    placeholder.

Outputs:
  - cs231n_project/outputs/eval_results_bbox_ablation/comparison_table.csv
  - cs231n_project/outputs/eval_results_bbox_ablation/comparison_table.md

Hard rules:
  - Missing data prints as "--" (the en-dash placeholder spelled with two
    hyphens for ASCII safety; Markdown will render as plain dashes).
  - No crashes on missing arms.
  - --dry-run prints what would happen and writes nothing.

Usage:
  python aggregate_bbox_ablation_results.py [--output-dir DIR] [--top-k N]
      [--baselines-dir DIR] [--include-dev] [--step N] [--dry-run]

Examples:
  # Default: read everything under outputs/, write to
  # outputs/eval_results_bbox_ablation/comparison_table.{csv,md}
  python aggregate_bbox_ablation_results.py

  # Probe with a non-default baseline source (e.g. existing eval_devtest):
  python aggregate_bbox_ablation_results.py --baselines-dir \
      cs231n_project/outputs/eval_devtest

  # Try-run without writing anything:
  python aggregate_bbox_ablation_results.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
BENCHMARKS = ["vstar_bench", "cv_bench", "mmvp", "realworldqa", "mmstar"]
BENCH_HEADERS = {
    "vstar_bench": "V*Bench",
    "cv_bench":    "CV-Bench",
    "mmvp":        "MMVP",
    "realworldqa": "RWQA",
    "mmstar":      "MMStar",
}
ABLATION_ARMS = [
    "lpt_bbox_inject",
    "lpt_bbox_regen",
    "lgt_bbox_inject",
    "lgt_bbox_regen",
    "lpt_bbox_regen_inject",
    "lgt_bbox_regen_inject",
    "lpt_selective_bbox_reasoning",
    "lgt_selective_bbox_reasoning",
    "lgt_bbox_forced_grounded_regen",
    "lgt_selective_bbox_reasoning_short",
    "lgt_bbox_inject_norm",
]
# Baseline label prefixes we try to discover under --baselines-dir.
BASELINE_PREFIXES = {
    "zero_shot": ["zero_shot"],
    "sft_lpt":   ["sft_lpt_step"],
    "sft_lgt":   ["sft_lgt_step"],
}

MISSING = "--"  # placeholder for missing cells

REPO_ROOT = Path(os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[1])))
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "eval_results"
DEFAULT_BASELINES_DIR = REPO_ROOT / "outputs" / "eval_baselines"

# Layout of the comparison table.
@dataclass
class Row:
    model: str
    bbox_method: str
    trace_regenerated: str
    # Either an arm name (under --output-dir) or a baseline key (under
    # --baselines-dir). Exactly one is set per row.
    arm: Optional[str] = None
    baseline_key: Optional[str] = None
    notes: str = ""

ROWS: List[Row] = [
    Row("Zero-shot baseline",     "none",                "no",  baseline_key="zero_shot"),
    Row("LPT baseline",           "none",                "no",  baseline_key="sft_lpt"),
    Row("LGT baseline",           "none",                "no",  baseline_key="sft_lgt"),
    Row("LPT + bbox injection",   "post-hoc",            "no",  arm="lpt_bbox_inject"),
    Row("LPT + bbox regeneration","Stage 2 conditioned", "yes", arm="lpt_bbox_regen"),
    Row("LGT + bbox injection",   "post-hoc",            "no",  arm="lgt_bbox_inject"),
    Row("LGT + bbox regeneration","Stage 2 conditioned", "yes", arm="lgt_bbox_regen"),
    Row("LPT + regen+inject (hybrid)", "Stage 2 + post-hoc", "yes", arm="lpt_bbox_regen_inject"),
    Row("LGT + regen+inject (hybrid)", "Stage 2 + post-hoc", "yes", arm="lgt_bbox_regen_inject"),
    Row("LPT + selective bbox reasoning", "selective derived evidence", "no",
        arm="lpt_selective_bbox_reasoning"),
    Row("LGT + selective bbox reasoning", "selective derived evidence", "no",
        arm="lgt_selective_bbox_reasoning"),
    Row("LGT + forced-grounded regen", "Stage-2 conditioned + verifier-gated", "yes",
        arm="lgt_bbox_forced_grounded_regen"),
    Row("LGT + selective bbox reasoning (short, normalized)",
        "selective derived evidence + short template", "no",
        arm="lgt_selective_bbox_reasoning_short"),
    Row("LGT + bbox injection (normalized)",
        "post-hoc (normalized-answer baseline)", "no",
        arm="lgt_bbox_inject_norm"),
]


# -----------------------------------------------------------------------------
# Discovery helpers
# -----------------------------------------------------------------------------
# A directory name we treat as a checkpoint summary must end in _{dev|test},
# optionally with a numeric step somewhere in the trailing piece. Examples:
#   lpt_bbox_inject_step1500_test -> step=1500, split=test  (prefix="lpt_bbox_inject_", tail="step1500_test")
#   sft_lpt_step1180_test         -> step=1180, split=test  (prefix="sft_lpt_step",     tail="1180_test")
#   zero_shot_test                -> step=0,    split=test  (prefix="zero_shot",        tail="_test")
TAIL_STEP_SPLIT_RE = re.compile(r"^(?:step)?(\d+)_(dev|test)$")
TAIL_BARE_SPLIT_RE = re.compile(r"^_?(dev|test)$")


def _parse_summary(path: Path) -> Optional[Dict[str, float]]:
    """Return {bench: acc} or None if the summary is unreadable / empty."""
    if not path.is_file():
        return None
    try:
        with open(path) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    results = data.get("results", {})
    out: Dict[str, float] = {}
    for bench in BENCHMARKS:
        val = results.get(bench)
        if isinstance(val, (int, float)):
            out[bench] = float(val)
    return out


def _avg(results: Dict[str, float]) -> Optional[float]:
    vals = [results[b] for b in BENCHMARKS if b in results]
    if not vals:
        return None
    return sum(vals) / len(vals)


@dataclass
class CkptSummary:
    step: int
    split: str               # "dev" or "test"
    path: Path
    results: Dict[str, float] = field(default_factory=dict)


def _discover(root: Path, label_prefix: str) -> List[CkptSummary]:
    """Discover all summaries under root with directories matching
    <label_prefix><...>_step{N}_{dev|test} or <label_prefix>_{dev|test}.

    label_prefix matches the directory name prefix exactly (no underscore added).
    """
    if not root.is_dir():
        return []
    found: List[CkptSummary] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        name = sub.name
        if not name.startswith(label_prefix):
            continue
        tail = name[len(label_prefix):]
        m = TAIL_STEP_SPLIT_RE.match(tail)
        if m:
            step = int(m.group(1))
            split = m.group(2)
        else:
            m2 = TAIL_BARE_SPLIT_RE.match(tail)
            if not m2:
                continue
            step = 0
            split = m2.group(1)
        summary_path = sub / "summary.json"
        results = _parse_summary(summary_path)
        if results is None:
            continue
        found.append(CkptSummary(step=step, split=split, path=summary_path, results=results))
    return found


def _discover_arm(arm_dir: Path, arm: str) -> List[CkptSummary]:
    return _discover(arm_dir, f"{arm}_")


def _discover_baseline(baselines_dir: Path, key: str) -> List[CkptSummary]:
    out: List[CkptSummary] = []
    for prefix in BASELINE_PREFIXES.get(key, []):
        out.extend(_discover(baselines_dir, prefix))
    # Special-case zero_shot: it has no "_step{N}_" piece in this repo,
    # entries look like "zero_shot_dev" / "zero_shot_test".
    return out


# -----------------------------------------------------------------------------
# Selection
# -----------------------------------------------------------------------------
def _pick_best(
    ckpts: List[CkptSummary],
    *,
    top_k: int = 1,
    forced_step: Optional[int] = None,
) -> Tuple[List[CkptSummary], List[CkptSummary], Optional[str]]:
    """Select up to top_k checkpoints. Returns (chosen_test_summaries,
    all_test_summaries, selection_note).

    Selection rules:
      1. If forced_step is given, take the test summary with that step.
      2. Else if dev summaries are present, rank them by dev avg, pick top_k,
         and return the matching test summaries.
      3. Else fall back to the test summary with the highest test avg
         (warn via note).
    """
    test_summaries = [c for c in ckpts if c.split == "test"]
    dev_summaries  = [c for c in ckpts if c.split == "dev"]
    test_by_step = {c.step: c for c in test_summaries}

    if forced_step is not None:
        chosen = [test_by_step[forced_step]] if forced_step in test_by_step else []
        note = (
            f"step={forced_step} (forced)"
            if chosen else f"step={forced_step} requested but no test summary present"
        )
        return chosen, test_summaries, note

    if dev_summaries:
        # Rank dev by avg, descending; keep only those that also have a test
        # summary so we have something to report.
        dev_ranked = sorted(
            dev_summaries,
            key=lambda c: _avg(c.results) or -1.0,
            reverse=True,
        )
        chosen: List[CkptSummary] = []
        steps_used: List[int] = []
        for dev in dev_ranked:
            if dev.step in test_by_step and dev.step not in steps_used:
                chosen.append(test_by_step[dev.step])
                steps_used.append(dev.step)
            if len(chosen) >= top_k:
                break
        if chosen:
            return chosen, test_summaries, "dev-best"
        # All dev steps lack matching test summaries.
        return [], test_summaries, "dev summaries present but no matching test summary"

    if test_summaries:
        # Pick best by test avg.
        test_ranked = sorted(
            test_summaries,
            key=lambda c: _avg(c.results) or -1.0,
            reverse=True,
        )
        return test_ranked[:top_k], test_summaries, "no dev split — fell back to test-avg-best"

    return [], [], "no summaries found"


def _aggregate_results(chosen: List[CkptSummary]) -> Dict[str, float]:
    """Average per-benchmark across the chosen checkpoints. If only one is
    chosen, this is just that checkpoint's results."""
    out: Dict[str, float] = {}
    for bench in BENCHMARKS:
        vals = [c.results[bench] for c in chosen if bench in c.results]
        if vals:
            out[bench] = sum(vals) / len(vals)
    return out


# -----------------------------------------------------------------------------
# Table rendering
# -----------------------------------------------------------------------------
def _fmt_cell(value: Optional[float]) -> str:
    if value is None:
        return MISSING
    return f"{value:.2f}"


def _fmt_delta(value: Optional[float], baseline: Optional[float]) -> str:
    if value is None or baseline is None:
        return MISSING
    delta = value - baseline
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.2f}"


def _build_table(
    row_results: Dict[str, Tuple[Dict[str, float], str, List[CkptSummary], Optional[str]]],
    include_dev: bool,
    dev_results: Dict[str, Dict[str, float]],
) -> Tuple[List[List[str]], Dict[str, str]]:
    """Build header + rows for the comparison table.

    row_results maps Row.model -> (test_results, status_note, all_test_summaries, picked_step_label).
    dev_results maps Row.model -> dev_test_results dict (only if include_dev).
    """
    bench_cols = [BENCH_HEADERS[b] for b in BENCHMARKS]
    headers = [
        "Model/Data", "Bbox Method", "Trace Regenerated?",
        *bench_cols, "Avg", "Δ vs Zero-shot", "Notes",
    ]

    # Resolve zero-shot test avg for the delta column.
    zero_results, _, _, _ = row_results.get("Zero-shot baseline", ({}, "", [], None))
    zero_avg = _avg(zero_results) if zero_results else None

    body: List[List[str]] = []
    for row in ROWS:
        test_results, status, _, picked = row_results.get(row.model, ({}, "missing", [], None))
        bench_cells = [_fmt_cell(test_results.get(b)) for b in BENCHMARKS]
        avg_val = _avg(test_results)
        avg_cell = _fmt_cell(avg_val)
        delta_cell = _fmt_delta(avg_val, zero_avg) if row.model != "Zero-shot baseline" else "-"
        notes = row.notes or ""
        if picked:
            notes = f"{picked}" if not notes else f"{notes} | {picked}"
        body.append([
            row.model,
            row.bbox_method,
            row.trace_regenerated,
            *bench_cells,
            avg_cell,
            delta_cell,
            notes,
        ])

        if include_dev:
            dev_res = dev_results.get(row.model, {})
            dev_bench = [_fmt_cell(dev_res.get(b)) for b in BENCHMARKS]
            dev_avg_cell = _fmt_cell(_avg(dev_res))
            body.append([
                f"  └─ {row.model} (dev)",
                row.bbox_method,
                row.trace_regenerated,
                *dev_bench,
                dev_avg_cell,
                "-",
                "dev split",
            ])

    return [headers, *body], {}


def _render_markdown(table: List[List[str]]) -> str:
    if not table:
        return ""
    out = io.StringIO()
    headers, *rows = table
    out.write("| " + " | ".join(headers) + " |\n")
    out.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
    for r in rows:
        out.write("| " + " | ".join(r) + " |\n")
    return out.getvalue()


def _render_csv(table: List[List[str]]) -> str:
    if not table:
        return ""
    buf = io.StringIO()
    writer = csv.writer(buf)
    for row in table:
        writer.writerow(row)
    return buf.getvalue()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Directory containing {arm}_step*_{dev,test}/summary.json subdirs. "
             "Also where the comparison_table.{csv,md} files are written.",
    )
    ap.add_argument(
        "--baselines-dir", type=Path, default=DEFAULT_BASELINES_DIR,
        help="Directory containing the existing eval_devtest baselines "
             "(zero_shot_*, sft_lpt_step*_*, sft_lgt_step*_*).",
    )
    ap.add_argument(
        "--top-k", type=int, default=1,
        help="Number of best-dev checkpoints to average per arm (default 1).",
    )
    ap.add_argument(
        "--step", type=int, default=None,
        help="Force a specific step for all arms (overrides dev-best selection).",
    )
    ap.add_argument(
        "--include-dev", action="store_true",
        help="Emit an extra sub-row per model showing its dev-split scores.",
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help="Print discovery and selection summary but do not write any files.",
    )
    args = ap.parse_args()

    if args.top_k < 1:
        ap.error("--top-k must be >= 1")

    # Per-row discovery and selection.
    row_results: Dict[str, Tuple[Dict[str, float], str, List[CkptSummary], Optional[str]]] = {}
    dev_results: Dict[str, Dict[str, float]] = {}
    print(f"[discover] output-dir    = {args.output_dir}")
    print(f"[discover] baselines-dir = {args.baselines_dir}")

    for row in ROWS:
        if row.arm:
            ckpts = _discover_arm(args.output_dir, row.arm)
            origin = f"arm={row.arm}"
        elif row.baseline_key:
            ckpts = _discover_baseline(args.baselines_dir, row.baseline_key)
            origin = f"baseline={row.baseline_key}"
        else:
            ckpts = []
            origin = "(unconfigured)"

        chosen, all_test, note = _pick_best(
            ckpts, top_k=args.top_k, forced_step=args.step,
        )
        merged = _aggregate_results(chosen) if chosen else {}
        picked_label = None
        if chosen:
            steps = sorted({c.step for c in chosen})
            picked_label = f"test step(s)={steps}; {note}"
        elif ckpts:
            picked_label = note
        else:
            picked_label = "no summaries"
        row_results[row.model] = (merged, picked_label or note or "", all_test, picked_label)
        print(
            f"[discover] {row.model:<32s} {origin:<32s} "
            f"found={len(ckpts):3d}  chosen={len(chosen)}  -> {picked_label}"
        )

        if args.include_dev:
            dev_ckpts = [c for c in ckpts if c.split == "dev"]
            # Show the dev-best (or the forced step if asked).
            dev_pick: Optional[CkptSummary] = None
            if args.step is not None:
                for c in dev_ckpts:
                    if c.step == args.step:
                        dev_pick = c; break
            elif dev_ckpts:
                dev_pick = max(dev_ckpts, key=lambda c: _avg(c.results) or -1.0)
            dev_results[row.model] = dev_pick.results if dev_pick else {}

    table, _ = _build_table(row_results, args.include_dev, dev_results)
    md = _render_markdown(table)
    csv_str = _render_csv(table)

    if args.dry_run:
        print("\n[dry-run] --- markdown preview ---")
        print(md)
        print("[dry-run] CSV would be written to:",
              args.output_dir / "comparison_table.csv")
        print("[dry-run] Markdown would be written to:",
              args.output_dir / "comparison_table.md")
        print("[dry-run] no files written")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "comparison_table.csv"
    md_path  = args.output_dir / "comparison_table.md"
    with open(csv_path, "w") as f:
        f.write(csv_str)
    with open(md_path, "w") as f:
        f.write(md)
    print(f"\n[write] {csv_path}")
    print(f"[write] {md_path}")
    print("\n--- markdown preview ---")
    print(md)


if __name__ == "__main__":
    main()
