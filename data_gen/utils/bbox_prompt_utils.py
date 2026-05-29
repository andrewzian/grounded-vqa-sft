"""Shared helpers for bbox-conditioned prompt rendering and post-hoc bbox
injection into reasoning traces.

Two prompt-side formats:
  Format A (compact `Detected objects:` block) — for Stage-2 prompting (the
    reasoning-regeneration agent feeds this into the model to condition the
    new trace on the bboxes). Same shape as `phase_b_gsam_cond.render_detection_block`.
  Format B (`<ground />` self-closing tags) — for inline use inside final
    SFT reasoning traces if/when the regeneration agent decides to emit
    structured grounding rather than free-text bbox spans. Optional, used
    only if a builder/regen run asks for it.

And one trace-side helper:
  inject_bbox_tags_in_trace(text, label_to_boxes) -> (new_text, n_injected)
    — thin wrapper around the proven `inject_bboxes` from
    `lgt_run/repo/inject_bbox_traces.py`. We try to `import` it first (so a
    single source-of-truth is used in the bbox-injection ablations); if the
    `lgt_run/repo` path is not on sys.path the helper falls back to a
    re-implementation in this module marked clearly as ATTRIBUTION.

Example invocation (Format A):
    >>> from bbox_prompt_utils import format_detected_objects_block
    >>> det = [("dog", [10,20,100,200]), ("cat", [50,80,150,300])]
    >>> print(format_detected_objects_block(det))
    Detected objects:
      - object: dog, bbox: [10, 20, 100, 200]
      - object: cat, bbox: [50, 80, 150, 300]

I/O schema for inject_bbox_tags_in_trace:
    Input: trace text (str), label_to_boxes ({label: [[x1,y1,x2,y2], ...]}).
    Output: (new_text, n_injected) — same as upstream inject_bboxes.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

# Try to import the proven injector from lgt_run/repo first so all callers
# use a single source of truth. Fall back to a local copy if unavailable.
_UPSTREAM_INJECT = None
for cand in (
    Path.home() / "lgt_run" / "repo",
    Path("/mnt/home/virginiac-nvid-15dda7/lgt_run/repo"),
):
    if (cand / "inject_bbox_traces.py").is_file():
        sys.path.insert(0, str(cand))
        try:
            from inject_bbox_traces import inject_bboxes as _UPSTREAM_INJECT  # type: ignore
        except Exception:
            _UPSTREAM_INJECT = None
        break


# ----- Fallback injector (ATTRIBUTION: derived from lgt_run/repo/inject_bbox_traces.py) -----

_FALLBACK_SKIP_LABELS = {"item", "object", "thing", "items", "objects", "things"}
_FALLBACK_PLURAL_RE = re.compile(r"^(.+?)(s|es)$")


def _fallback_label_variants(label: str) -> list[str]:
    label = label.lower().strip()
    variants = {label}
    if not label.endswith("s"):
        variants.add(label + "s")
    m = _FALLBACK_PLURAL_RE.match(label)
    if m:
        variants.add(m.group(1))
    return [v for v in variants if v]


def _format_bbox(box: list[float]) -> str:
    x1, y1, x2, y2 = box
    return f"{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}"


def _format_bbox_group(boxes: list[list[float]]) -> str:
    if len(boxes) == 1:
        return f"<bbox>{_format_bbox(boxes[0])}</bbox>"
    inner = " ".join(f"<bbox>{_format_bbox(b)}</bbox>" for b in boxes)
    return f"<bbox-list>{inner}</bbox-list>"


def _fallback_inject(
    text: str, label_to_boxes: dict[str, list[list[float]]]
) -> tuple[str, int]:
    labels = sorted(
        (lab for lab in label_to_boxes if lab not in _FALLBACK_SKIP_LABELS),
        key=len,
        reverse=True,
    )
    new_text = text
    injections = 0
    for lab in labels:
        boxes = label_to_boxes[lab]
        for variant in _fallback_label_variants(lab):
            pattern = re.compile(r"\b" + re.escape(variant) + r"\b", re.IGNORECASE)
            match = pattern.search(new_text)
            if match:
                tag = " " + _format_bbox_group(boxes)
                new_text = new_text[: match.end()] + tag + new_text[match.end() :]
                injections += 1
                break
    return new_text, injections


# ----- Format A: Stage-2-prompt `Detected objects:` block ------------------

def format_detected_objects_block(
    detections: list[tuple[str, list[float]]] | Iterable[tuple[str, list[float]]],
    style: str = "compact",
    max_n: int = 30,
) -> str:
    """Render a `Detected objects:` block for use in user-message prompts.

    Args:
        detections: list of (label, [x1,y1,x2,y2]).
        style: 'compact' (one per line, `- object: <label>, bbox: [x,y,x,y]`)
               'inline'  (one comma-separated line).
        max_n: cap so very-dense detection lists don't blow up the prompt.

    The 'compact' style is the canonical Stage-2 prompt format that the
    regeneration agent (`phase_b_gsam_cond.py`) consumes. See its
    `render_detection_block` for the original shape.
    """
    dets = list(detections)
    if not dets:
        return "Detected objects: (none — reason directly from the image)"

    if style == "compact":
        lines = ["Detected objects:"]
        for label, box in dets[:max_n]:
            x1, y1, x2, y2 = [int(round(c)) for c in box]
            lines.append(f"  - object: {label}, bbox: [{x1}, {y1}, {x2}, {y2}]")
        if len(dets) > max_n:
            lines.append(f"  ... ({len(dets) - max_n} more boxes truncated)")
        return "\n".join(lines)

    if style == "inline":
        parts = []
        for label, box in dets[:max_n]:
            x1, y1, x2, y2 = [int(round(c)) for c in box]
            parts.append(f"{label}:[{x1},{y1},{x2},{y2}]")
        suffix = ""
        if len(dets) > max_n:
            suffix = f" ... ({len(dets) - max_n} more truncated)"
        return "Detected objects: " + ", ".join(parts) + suffix

    raise ValueError(f"unknown style {style!r} (expected 'compact' or 'inline')")


# ----- Format B: inline `<ground />` self-closing tags --------------------

def format_grounding_tags(
    detections: list[tuple[str, list[float]]],
) -> str:
    """Render detections as inline `<ground label=... bbox=... />` tags.

    Optional Format B for SFT-trace use. Not produced by the post-hoc
    injector (that one emits `<bbox>x,y,x,y</bbox>` directly); this helper
    is intended for builders that want a richer structured tag in the trace.
    """
    parts = []
    for label, box in detections:
        x1, y1, x2, y2 = [int(round(c)) for c in box]
        parts.append(f'<ground label="{label}" bbox="[{x1},{y1},{x2},{y2}]" />')
    return " ".join(parts)


# ----- Trace-side helper ---------------------------------------------------

def inject_bbox_tags_in_trace(
    text: str, label_to_boxes: dict[str, list[list[float]]]
) -> tuple[str, int]:
    """Insert `<bbox>x,y,x,y</bbox>` tags after entity mentions in `text`.

    Returns (new_text, n_injections). Reuses the upstream
    `lgt_run/repo/inject_bbox_traces.inject_bboxes` when importable; otherwise
    uses the in-module fallback (which is a byte-for-byte port of the same
    upstream function — see ATTRIBUTION above).
    """
    if not text or not label_to_boxes:
        return text, 0
    if _UPSTREAM_INJECT is not None:
        return _UPSTREAM_INJECT(text, label_to_boxes)
    return _fallback_inject(text, label_to_boxes)


# ----- ShareGPT-level injection helper (shared by LPT and LGT builders) ---

_THINK_RE = re.compile(r"(<think>)(.*?)(</think>)", re.DOTALL)


def inject_bbox_into_sharegpt_example(
    example: dict,
    label_to_boxes: dict[str, list[list[float]]],
) -> tuple[dict, dict]:
    """Inject `<bbox>` tags into the assistant message of one ShareGPT example.

    Returns (new_example, stats) where stats is:
        {'injections': int, 'used_think_block': bool, 'had_assistant': bool,
         'labels_used': [...]}

    Falls back to whole-assistant-content scanning if no `<think>` block is
    found (LPT may occasionally have raw text without explicit `<think>`).

    The example dict is mutated by-reference (we return it for convenience).
    """
    stats = {
        "injections": 0,
        "used_think_block": False,
        "had_assistant": False,
        "labels_used": [],
    }
    if not label_to_boxes:
        return example, stats

    used_labels: set[str] = set()
    for m in example.get("messages", []):
        if m.get("role") != "assistant":
            continue
        stats["had_assistant"] = True
        content = m.get("content") or ""
        match = _THINK_RE.search(content)
        if match:
            think_text = match.group(2)
            new_think, n_inj = inject_bbox_tags_in_trace(think_text, label_to_boxes)
            if n_inj > 0:
                # Track which labels were used by diffing tag insertions.
                for lab in label_to_boxes:
                    if f"<bbox>" in new_think and lab in think_text.lower():
                        used_labels.add(lab)
                m["content"] = (
                    content[: match.start()]
                    + match.group(1)
                    + new_think
                    + match.group(3)
                    + content[match.end() :]
                )
                stats["injections"] += n_inj
                stats["used_think_block"] = True
        else:
            # Fallback: scan the whole assistant content.
            new_content, n_inj = inject_bbox_tags_in_trace(content, label_to_boxes)
            if n_inj > 0:
                m["content"] = new_content
                stats["injections"] += n_inj
                stats["used_think_block"] = False
                for lab in label_to_boxes:
                    if lab in content.lower():
                        used_labels.add(lab)
        # only first assistant message gets injected (rest left alone)
        break

    stats["labels_used"] = sorted(used_labels)
    return example, stats


# ----- Regen-builder helper: merge a Stage-2 regen line into an SFT example

def apply_regen_trace_to_example(
    example: dict,
    raw_trace: str,
    detections_used: list[dict] | None = None,
    note: str | None = None,
) -> dict:
    """Replace the assistant-message content of an SFT example with a regen trace.

    Args:
        example: a ShareGPT-format dict (mutated in place; returned for chain).
        raw_trace: the regenerated text, expected to contain
            `<think>...</think> <answer>X</answer>`. Pasted verbatim into the
            single assistant message (system/user messages untouched).
        detections_used: optional list of {"label", "bbox"} dicts copied
            into example["metadata"]["bboxes_used"] for downstream debug.
        note: optional prefix prepended to the assistant content (e.g.
            `[REGEN_STUB] ` for dry-run stubs).

    Returns the same example object (with `metadata.bbox_variant` stamped).
    """
    for m in example.get("messages", []):
        if m.get("role") == "assistant":
            content = raw_trace if not note else f"{note}{raw_trace}"
            m["content"] = content
            break

    meta = example.setdefault("metadata", {})
    meta["bbox_variant"] = "regen"
    if detections_used is not None:
        meta["bboxes_used"] = detections_used
    return example


def stub_regen_trace(original_trace: str) -> str:
    """Produce a `[REGEN_STUB]`-prefixed trace for dry-run plumbing tests.

    Keeps the original assistant content so downstream plumbing sees a
    realistic shape; just stamps a header so it's never mistaken for a
    real regenerated trace.
    """
    if not original_trace:
        return "[REGEN_STUB] <think> stub trace </think> <answer> A </answer>"
    return "[REGEN_STUB] " + original_trace
