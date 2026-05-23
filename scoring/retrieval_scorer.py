"""Standalone retrieval scorer for the aircraft-maintenance RAG evaluation.

Implements three complementary scoring methods extracted from the HITL-DSS
unified_retrieval_scoring.py pipeline:

  1. multi_chunk_id_match  — UUID set intersection between retrieved IDs and
                             the ground-truth chunk-ID list.
  2. ngram_text_overlap    — 4-gram overlap count between any GT chunk's text
                             and the concatenated retrieved text; configurable
                             threshold (default 2).
  3. fault_code_text_match — Normalized substring search for the fault-code
                             string inside any retrieved chunk's text.

All three methods are applied per case via score_case().  Results include
Wilson 95% confidence intervals for every proportion reported in the summary.

Input JSON schemas
------------------
eval_dataset.json  (list of case objects):
  {
    "id": str,
    "ground_truth_chunk_ids": list[str],   # may be absent or empty
    "ground_truth_fault_code": str,        # may be absent
    "chunk_texts": {<chunk_id>: str, ...}, # optional inline texts
    "difficulty_tier": str,                # optional
    "content_origin": str,                 # optional ("table" | "prose")
    ... any other fields are passed through
  }

my_results.json  (list of retrieval result objects):
  {
    "case_id": str,
    "retrieved_ids": list[str],           # or "retrieved_chunk_ids"
    "chunk_texts": {<chunk_id>: str, ...} # optional inline texts
  }

When chunk_texts are not embedded in the input files, both files are merged
on chunk IDs so that the scorer works purely from pre-fetched text. If a
chunk has no text, it is treated as an empty string (conservative miss).

Output (--output):
  JSON array, one object per scored case, containing all three score fields
  plus metadata passed through from the dataset.

CLI example:
  python retrieval_scorer.py \\
      --dataset eval_dataset.json \\
      --results  my_results.json \\
      --output   scored.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Wilson 95% CI
# ---------------------------------------------------------------------------

_Z = 1.96


def wilson_ci(hits: int, n: int) -> tuple[float, float, float]:
    """Return (proportion, lower_bound, upper_bound) using Wilson score interval.

    Returns (0.0, 0.0, 0.0) when n == 0 to avoid division errors.
    """
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = hits / n
    d = 1 + _Z * _Z / n
    c = (p + _Z * _Z / (2 * n)) / d
    w = _Z * math.sqrt(p * (1 - p) / n + _Z * _Z / (4 * n * n)) / d
    return (p, max(0.0, c - w), min(1.0, c + w))


# ---------------------------------------------------------------------------
# Scorer 1: multi-chunk ID match
# ---------------------------------------------------------------------------


def multi_chunk_id_match(
    retrieved_ids: list[str],
    gt_chunk_ids: list[str],
) -> tuple[bool | None, str | None]:
    """UUID set intersection between retrieved chunk IDs and the GT ID list.

    Returns:
        (hit, matched_id) where hit is True when any retrieved ID is in the
        GT set, False when both lists are non-empty but no match, and None
        when either list is empty (unscorable).
    """
    if not gt_chunk_ids or not retrieved_ids:
        return (None, None)
    gt_set = set(gt_chunk_ids)
    for rid in retrieved_ids:
        if rid in gt_set:
            return (True, rid)
    return (False, None)


# ---------------------------------------------------------------------------
# Scorer 2: n-gram text overlap
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")


def _extract_ngrams(s: str, n: int = 4) -> set[tuple[str, ...]]:
    """Extract overlapping n-grams (default 4-grams) of lowercase alphanum tokens."""
    words = _WORD_RE.findall(s.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def ngram_text_overlap(
    retrieved_text: str,
    gt_text: str,
    threshold: int = 2,
) -> tuple[bool, int]:
    """Check whether gt_text shares at least `threshold` 4-grams with retrieved_text.

    The source implementation searches across *all* GT chunk texts and picks the
    best (highest overlap) GT chunk.  This function scores a single (retrieved,
    gt) text pair.  score_case() orchestrates the multi-GT-chunk iteration.

    Returns:
        (hit, overlap_count) where hit is True when overlap_count >= threshold.
    """
    ret_ngrams = _extract_ngrams(retrieved_text)
    gt_ngrams = _extract_ngrams(gt_text)
    overlap = len(gt_ngrams & ret_ngrams)
    return (overlap >= threshold, overlap)


# ---------------------------------------------------------------------------
# Scorer 3: fault-code text match
# ---------------------------------------------------------------------------

_FC_SENTINELS: frozenset[str] = frozenset({"none", "n/a", "na", "null", "unknown", ""})


def _normalize(s: str) -> str:
    """Strip table/pipe formatting and collapse whitespace; matches source normalize()."""
    s = (s or "").lower()
    s = re.sub(r"[|.,:;\n\r\t]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def fault_code_text_match(
    retrieved_text: str,
    fault_code: str,
) -> tuple[bool | None, None]:
    """Normalized substring match for fault_code inside retrieved_text.

    Returns:
        (True, None)  — fault code found in retrieved text
        (False, None) — not found
        (None, None)  — fault code is empty/sentinel or too short (unscorable)
    """
    fc_norm = _normalize(fault_code)
    if fc_norm in _FC_SENTINELS or len(fc_norm) < 5:
        return (None, None)
    if fc_norm in _normalize(retrieved_text):
        return (True, None)
    return (False, None)


# ---------------------------------------------------------------------------
# Per-case scorer
# ---------------------------------------------------------------------------


def score_case(
    case: dict[str, Any],
    retrieved: dict[str, Any],
    chunk_texts: dict[str, str],
    ngram_threshold: int = 2,
) -> dict[str, Any]:
    """Apply all three scoring methods to a single (case, retrieved) pair.

    Parameters
    ----------
    case:
        Dataset entry with keys: id, ground_truth_chunk_ids,
        ground_truth_fault_code, and any metadata fields.
    retrieved:
        Retrieval result with keys: case_id, retrieved_ids (or
        retrieved_chunk_ids).
    chunk_texts:
        Mapping of chunk_id -> text for any chunk referenced by either
        ground_truth_chunk_ids or retrieved_ids.  Missing chunks are
        treated as empty strings.
    ngram_threshold:
        Minimum 4-gram overlap count to count as a hit (default 2,
        matching the t=2 setting in the source pipeline).

    Returns
    -------
    dict with all scoring results and metadata pass-through from case.
    """
    gt_ids: list[str] = case.get("ground_truth_chunk_ids") or []
    gt_fc: str = case.get("ground_truth_fault_code") or ""
    ret_ids: list[str] = (
        retrieved.get("retrieved_ids") or retrieved.get("retrieved_chunk_ids") or []
    )

    # --- Method 1: multi-chunk ID match ---
    mid_hit, mid_match = multi_chunk_id_match(ret_ids, gt_ids)

    # --- Method 2: n-gram text overlap (multi-GT-chunk, pick best) ---
    ret_text = " ".join(chunk_texts.get(rid, "") or "" for rid in ret_ids)
    best_overlap = 0
    best_gt_id: str | None = None
    ng_hit: bool = False
    for gt_id in gt_ids:
        gt_text = chunk_texts.get(gt_id, "") or ""
        if not gt_text:
            continue
        hit_pair, overlap = ngram_text_overlap(ret_text, gt_text, threshold=ngram_threshold)
        if overlap > best_overlap:
            best_overlap = overlap
            best_gt_id = gt_id
            ng_hit = overlap >= ngram_threshold

    # --- Method 3: fault-code text match (across all retrieved chunks) ---
    combined_ret_text = ret_text  # same concatenation used by ngram scorer
    fc_hit, _ = fault_code_text_match(combined_ret_text, gt_fc)

    return {
        "case_id": case.get("id") or case.get("case_id"),
        "content_origin": case.get("content_origin"),
        "difficulty_tier": case.get("difficulty_tier", ""),
        "section_system": case.get("section_system", ""),
        "observation_type": case.get("observation_type", ""),
        "manual_source": case.get("manual_source", ""),
        "ground_truth_fault_code": gt_fc,
        "gt_chunk_ids_count": len(gt_ids),
        "retrieved_ids_count": len(ret_ids),
        # Method 1
        "multi_id_hit": mid_hit,
        "multi_id_matched": mid_match,
        # Method 2
        "ngram_hit": ng_hit,
        "ngram_overlap": best_overlap,
        "ngram_matched_gt": best_gt_id,
        "ngram_threshold": ngram_threshold,
        # Method 3
        "fc_text_hit": fc_hit,
    }


# ---------------------------------------------------------------------------
# Aggregate statistics
# ---------------------------------------------------------------------------


def _stats_for(
    subset: list[dict[str, Any]], key: str
) -> tuple[int, int, float, float, float]:
    """Return (hits, n, proportion, ci_lo, ci_hi) for scoreable entries."""
    scoreable = [s for s in subset if s.get(key) is not None]
    hits = sum(1 for s in scoreable if s[key])
    n = len(scoreable)
    p, lo, hi = wilson_ci(hits, n)
    return hits, n, p, lo, hi


def aggregate_scores(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-method hit rates with Wilson 95% CI across the full dataset."""
    methods = [
        ("multi_id_hit", "Multi-chunk ID"),
        ("ngram_hit", "GT text 4-gram"),
        ("fc_text_hit", "Fault-code text"),
    ]
    summary: dict[str, Any] = {"total_cases": len(scored), "methods": {}}
    for key, label in methods:
        h, n, p, lo, hi = _stats_for(scored, key)
        summary["methods"][key] = {
            "label": label,
            "scoreable": n,
            "hits": h,
            "rate": round(p, 4),
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
        }
    return summary


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _build_chunk_texts(
    dataset: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[str, str]:
    """Merge chunk_texts dicts embedded in dataset and results records."""
    texts: dict[str, str] = {}
    for record in dataset + results:
        for chunk_id, text in (record.get("chunk_texts") or {}).items():
            if chunk_id and text:
                texts[chunk_id] = text
    return texts


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone retrieval scorer: multi-chunk ID, 4-gram overlap, fault-code text match."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Path to eval_dataset.json",
    )
    parser.add_argument(
        "--results",
        required=True,
        type=Path,
        help="Path to retrieval results JSON (list with case_id + retrieved_ids + chunk_texts)",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to write scored output JSON",
    )
    parser.add_argument(
        "--ngram-threshold",
        type=int,
        default=2,
        help="Minimum 4-gram overlap count for a hit (default: 2)",
    )
    args = parser.parse_args()

    dataset: list[dict[str, Any]] = load_json(args.dataset)
    results_raw: list[dict[str, Any]] = load_json(args.results)

    # Index results by case_id
    results_map: dict[str, dict[str, Any]] = {
        r["case_id"]: r for r in results_raw
    }

    # Build chunk_texts from embedded data in both files
    chunk_texts = _build_chunk_texts(dataset, results_raw)

    if not chunk_texts:
        print(
            "WARNING: No chunk_texts found in dataset or results files. "
            "n-gram and fault-code scoring will be degraded. "
            "Embed a 'chunk_texts' dict ({chunk_id: text}) in each record, or "
            "pre-populate chunk text separately.",
            file=sys.stderr,
        )

    scored: list[dict[str, Any]] = []
    missing = 0
    for case in dataset:
        case_id = case.get("id") or case.get("case_id")
        if case_id not in results_map:
            missing += 1
            continue
        scored.append(
            score_case(
                case=case,
                retrieved=results_map[case_id],
                chunk_texts=chunk_texts,
                ngram_threshold=args.ngram_threshold,
            )
        )

    if missing:
        print(
            f"WARNING: {missing}/{len(dataset)} cases had no matching retrieval result.",
            file=sys.stderr,
        )

    summary = aggregate_scores(scored)

    output = {"summary": summary, "scored": scored}
    save_json(output, args.output)

    # Print summary to stdout
    print(f"Scored {len(scored)} cases → {args.output}")
    print(f"  ngram_threshold = {args.ngram_threshold}")
    for key, stats in summary["methods"].items():
        p = stats["rate"] * 100
        lo = stats["ci_lo"] * 100
        hi = stats["ci_hi"] * 100
        print(
            f"  {stats['label']:<30} {stats['hits']}/{stats['scoreable']}  "
            f"{p:.1f}%  [{lo:.1f}, {hi:.1f}]"
        )


if __name__ == "__main__":
    main()
