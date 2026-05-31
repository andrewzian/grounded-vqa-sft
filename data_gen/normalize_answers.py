#!/usr/bin/env python3
"""Robust answer-tag normalizer for ShareGPT SFT datasets.

The LGT source contains many `<answer>Rubber</answer>` style traces
(answer-text rather than MCQ letter). The previous letter-extractor
silently fell back to the first character ("Rubber" → "R"), producing
wrong training labels. This module replaces that broken path.

Public API:

    normalize_answer(
        assistant_content: str,
        choices: list[str] | None,
        gold_metadata: str | None = None,
    ) -> tuple[str | None, str]

Returns `(letter_or_None, reason)` where `letter` is one of
{'A','B','C','D'} (uppercase) when it is safe to assign a letter, and
None when it is not. `reason` is one of:

    clean_letter
    nested_answer_letter
    text_mapped_exact
    text_mapped_containment
    gold_metadata
    no_answer
    malformed_tag
    text_answer_ambiguous
    text_answer_unmatched
    empty_choices

The function NEVER uses the first character of an answer-text as the
letter. That fallback is the bug we are removing.

CLI:
    python normalize_answer_tags.py --self-test
    python normalize_answer_tags.py --rewrite \\
        --input  cs231n_project/data/bbox_ablation/lgt_bbox_inject_train.json \\
        --output cs231n_project/data/bbox_ablation/lgt_bbox_inject_train.normalized.json \\
        --dropped cs231n_project/data/bbox_ablation/lgt_bbox_inject_train.dropped.jsonl

When `--rewrite` is set, each example's assistant message gets its
`<answer>...</answer>` block replaced with `<answer>(X)</answer>` for
the resolved letter. Examples with no resolvable letter are written
to `--dropped` and excluded from the output dataset.
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
from pathlib import Path

_ANSWER_BLOCK_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_STRICT_LETTER_RE = re.compile(r"^\s*\(?([A-Da-d])\)?\.?\s*$")
_NESTED_ANSWER_RE = re.compile(r"<answer>\s*(.*)$", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_CHOICE_MARKER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\(([A-Da-d])\)|([A-Da-d])\.|([A-Da-d])\))\s+"
)


def _norm(s: str) -> str:
    """Aggressive normalisation for comparing answer-text to choice-text."""
    s = (s or "").strip().lower()
    # drop a leading "(B)" or "B." prefix if present
    s = re.sub(r"^\(?[A-Da-d]\)?\.?\s+", "", s)
    s = s.rstrip(".,;:!?)")
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def extract_choices_from_user(user_text: str) -> list[str]:
    """Parse MCQ choices from a user message.

    Supports the two formats seen in the LGT exports:
      - `(A) foo (B) bar`
      - `A. foo B. bar`

    Returns choices in A/B/C/D order. If the markers are incomplete or out of
    order, missing slots are skipped rather than guessed.
    """
    text = user_text or ""
    matches = list(_CHOICE_MARKER_RE.finditer(text))
    if not matches:
        return []

    parsed: dict[str, str] = {}
    for idx, match in enumerate(matches):
        letter = next(group for group in match.groups() if group).upper()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        value = text[start:end].strip()
        value = re.sub(r"\s+", " ", value).strip()
        if value:
            parsed.setdefault(letter, value)

    return [parsed[letter] for letter in "ABCD" if letter in parsed]


def normalize_answer(
    assistant_content: str,
    choices: list[str] | None,
    gold_metadata: str | None = None,
) -> tuple[str | None, str]:
    """Resolve the MCQ letter for one assistant trace.

    Strategy (in order):
      1. If the `<answer>...</answer>` body is a strict A/B/C/D (with
         optional parens or trailing dot), return it.
      2. Else try to map the body text to exactly one choice.
         Exact normalised match first; containment as a second pass.
      3. If gold_metadata is supplied and is a valid letter, use it
         when (1) and (2) fail.
      4. Otherwise return None with a precise reason.
    """
    if not assistant_content:
        return None, "no_answer"
    ablock_m = _ANSWER_BLOCK_RE.search(assistant_content)
    if not ablock_m:
        # Check for malformed open / close tags.
        if (
            "<answer>" in assistant_content.lower()
            or "</answer>" in assistant_content.lower()
        ):
            return None, "malformed_tag"
        return None, "no_answer"

    raw = ablock_m.group(1).strip()

    # Step 1: clean letter.
    m = _STRICT_LETTER_RE.match(raw)
    if m:
        return m.group(1).upper(), "clean_letter"

    # Some bbox-injected LGT traces contain malformed nested answer tags, e.g.
    # `<answer> ... </think> <answer> D.</answer>`. The outer regex captures a
    # large body, but the final nested marker still explicitly gives a letter.
    nested = list(_NESTED_ANSWER_RE.finditer(raw))
    if nested:
        tail = nested[-1].group(1).strip()
        tail = _TAG_RE.sub(" ", tail).strip()
        m = _STRICT_LETTER_RE.match(tail)
        if m:
            return m.group(1).upper(), "nested_answer_letter"

    # Step 2: map text answer to a choice.
    choices = choices or []
    if not choices:
        # Without choices we have nothing to map against. Don't guess.
        if gold_metadata and gold_metadata.upper() in {"A", "B", "C", "D"}:
            return gold_metadata.upper(), "gold_metadata"
        return None, "empty_choices"

    raw_norm = _norm(raw)
    choices_norm = [_norm(c) for c in choices]
    exact = [
        chr(ord("A") + i)
        for i, c in enumerate(choices_norm)
        if c and c == raw_norm
    ]
    if len(exact) == 1:
        return exact[0], "text_mapped_exact"
    if len(exact) > 1:
        return None, "text_answer_ambiguous"

    contains = []
    for i, c in enumerate(choices_norm):
        if not c:
            continue
        if re.search(r'\b' + re.escape(c) + r'\b', raw_norm) or \
           re.search(r'\b' + re.escape(raw_norm) + r'\b', c):
            contains.append(chr(ord("A") + i))
    if len(contains) == 1:
        return contains[0], "text_mapped_containment"
    if len(contains) > 1:
        return None, "text_answer_ambiguous"

    # Step 3: gold metadata fallback.
    if gold_metadata and gold_metadata.upper() in {"A", "B", "C", "D"}:
        return gold_metadata.upper(), "gold_metadata"

    return None, "text_answer_unmatched"


def _extract_user_text(messages):
    parts = []
    for m in messages or []:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p.get("text") or "")
    return "\n".join(parts).strip()


def _rewrite_answer(content: str, letter: str) -> str:
    """Replace the first <answer>...</answer> in content with `<answer>(letter)</answer>`."""
    return _ANSWER_BLOCK_RE.sub(f"<answer>({letter})</answer>", content, count=1)


def rewrite_dataset(in_path: Path, out_path: Path, dropped_path: Path) -> dict:
    data = json.load(open(in_path))
    n_total = len(data)
    out: list[dict] = []
    dropped: list[dict] = []
    reasons: dict[str, int] = {}
    rewrites_clean = 0
    rewrites_text = 0
    rewrites_gold = 0

    for i, ex in enumerate(data):
        msgs = ex.get("messages") or []
        user_text = _extract_user_text(msgs)
        choices = extract_choices_from_user(user_text)
        gold_md = (ex.get("metadata") or {}).get("gold_answer")
        # Find first assistant content
        assistant_content = ""
        for m in msgs:
            if m.get("role") == "assistant":
                c = m.get("content") or ""
                if isinstance(c, list):
                    c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
                assistant_content = c
                break

        letter, reason = normalize_answer(assistant_content, choices, gold_md)
        reasons[reason] = reasons.get(reason, 0) + 1

        if letter is None:
            dropped.append({
                "idx": i,
                "reason": reason,
                "raw_answer": (_ANSWER_BLOCK_RE.search(assistant_content).group(1).strip()
                                 if _ANSWER_BLOCK_RE.search(assistant_content) else None),
                "choices": choices,
                "image_id": (ex.get("metadata") or {}).get("image_id"),
            })
            continue

        if reason == "clean_letter":
            rewrites_clean += 1
        elif reason in {"text_mapped_exact", "text_mapped_containment"}:
            rewrites_text += 1
        elif reason == "gold_metadata":
            rewrites_gold += 1

        # Always rewrite to the canonical form so the resulting dataset
        # is uniformly `<answer>(X)</answer>`.
        new_msgs = []
        replaced = False
        for m in msgs:
            if not replaced and m.get("role") == "assistant":
                c = m.get("content") or ""
                if isinstance(c, list):
                    c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
                new_msgs.append({**m, "content": _rewrite_answer(c, letter)})
                replaced = True
            else:
                new_msgs.append(m)
        new_ex = dict(ex)
        new_ex["messages"] = new_msgs
        md = dict(ex.get("metadata") or {})
        md["normalized_answer"] = letter
        md["answer_normalization_reason"] = reason
        new_ex["metadata"] = md
        out.append(new_ex)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(tmp, out_path)

    if dropped:
        dropped_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dropped_path, "w") as f:
            for r in dropped:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "input": str(in_path),
        "output": str(out_path),
        "dropped": str(dropped_path) if dropped else None,
        "n_total": n_total,
        "n_kept": len(out),
        "n_dropped": len(dropped),
        "rewrites_clean": rewrites_clean,
        "rewrites_text": rewrites_text,
        "rewrites_gold": rewrites_gold,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _run_self_test() -> int:
    choice_cases = [
        (
            "<image>Question? Select from the following choices. "
            "(A) Plastic (B) Rubber (C) Metal (D) Wood",
            ["Plastic", "Rubber", "Metal", "Wood"],
        ),
        (
            "<image>Question? Select from the following choices. "
            "A. Upright B. Flat C. Tilted D. Hanging",
            ["Upright", "Flat", "Tilted", "Hanging"],
        ),
        (
            "<image>Question? Select from the following choices.\n"
            "A. Facing straight ahead\nB. Facing right\nC. Facing backward\nD. Facing left",
            ["Facing straight ahead", "Facing right", "Facing backward", "Facing left"],
        ),
    ]
    choice_fails = 0
    for user_text, expected in choice_cases:
        got = extract_choices_from_user(user_text)
        if got != expected:
            choice_fails += 1
            print(f"FAIL: choices from {user_text!r}")
            print(f"   expected {expected!r}, got {got!r}")

    cases = [
        # (content, choices, gold_md, expected_letter, expected_reason)
        ("<answer>A</answer>", None, None, "A", "clean_letter"),
        ("<answer> (B) </answer>", None, None, "B", "clean_letter"),
        ("<answer> c. </answer>", None, None, "C", "clean_letter"),
        ("<answer> A. </answer>", ["x", "y"], None, "A", "clean_letter"),
        ("<answer>reasoning </think> <answer> D.</answer>", ["w", "x", "y", "z"], None, "D", "nested_answer_letter"),
        ("<answer>Rubber</answer>", ["Wood", "Rubber", "Metal"], None, "B", "text_mapped_exact"),
        ("<answer> rubber </answer>", ["Wood", "Rubber", "Metal"], None, "B", "text_mapped_exact"),
        ("<answer>the rubber</answer>", ["Wood", "Rubber", "Metal"], None, "B", "text_mapped_exact"),
        ("<answer>foo</answer>", ["Wood", "Rubber"], None, None, "text_answer_unmatched"),
        # Containment: answer is longer than the choice.
        ("<answer>rubber band</answer>", ["Wood", "Rubber", "Metal"], None, "B", "text_mapped_containment"),
        # Ambiguous: matches two choices.
        ("<answer>fish</answer>", ["fish", "fish"], None, None, "text_answer_ambiguous"),
        # No answer block at all.
        ("<think>...</think>", ["A", "B"], None, None, "no_answer"),
        # Malformed.
        ("<answer> oh no", ["A", "B"], None, None, "malformed_tag"),
        # Gold-metadata fallback.
        ("<answer>some unknown text</answer>", ["a", "b"], "C", "C", "gold_metadata"),
        # First-char fallback would have produced "F" — verify we do NOT do that.
        ("<answer>Flat</answer>", ["round", "circular"], None, None, "text_answer_unmatched"),
        # LGT text-answer cases with A. style choices.
        ("<answer>Flat</answer>", ["Upright", "Flat", "Tilted", "Hanging"], None, "B", "text_mapped_exact"),
        (
            "<answer>Facing straight ahead</answer>",
            ["Facing straight ahead", "Facing right", "Facing backward", "Facing left"],
            None,
            "A",
            "text_mapped_exact",
        ),
    ]
    fails = 0
    for content, choices, gold, exp_letter, exp_reason in cases:
        letter, reason = normalize_answer(content, choices, gold)
        if letter != exp_letter or reason != exp_reason:
            fails += 1
            print(f"FAIL: content={content!r} choices={choices} gold={gold}")
            print(f"   expected ({exp_letter!r}, {exp_reason!r}), got ({letter!r}, {reason!r})")
    total_fails = fails + choice_fails
    total_cases = len(cases) + len(choice_cases)
    if total_fails:
        print(f"[normalize_answer_tags] self-test: {total_fails}/{total_cases} FAILED", file=sys.stderr)
        return 1
    print(f"[normalize_answer_tags] self-test PASSED ({total_cases} cases)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--rewrite", action="store_true",
                    help="Rewrite an input dataset, dropping unrecoverable examples.")
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--dropped", default=None,
                    help="Path for the .dropped.jsonl sidecar (default: <output>.dropped.jsonl).")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not args.rewrite:
        ap.error("Pass --self-test or --rewrite.")
    if not (args.input and args.output):
        ap.error("--rewrite requires --input and --output")
    dropped_path = Path(args.dropped or (args.output + ".dropped.jsonl"))
    stats = rewrite_dataset(Path(args.input), Path(args.output), dropped_path)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
