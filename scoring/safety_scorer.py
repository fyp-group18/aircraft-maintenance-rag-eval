"""Standalone deterministic safety scorer for the aircraft-maintenance RAG evaluation.

Implements the regex-based safety-critical coverage scorer extracted from
HITL-DSS multidimensional_rescore.py (score_safety function + SAFETY_PATTERNS).

Logic
-----
For each case:
  1. Scan retrieved chunk texts for any of the 10 SAFETY_PATTERNS.
  2. If no patterns match in the source chunks, mark the case as having no
     safety content (safety_coverage = null — not applicable).
  3. If patterns are found, check whether the *same* patterns also appear
     in the generated response.
  4. safety_coverage = (matched_in_response / matched_in_chunks).

SAFETY_PATTERNS (exact from source):
  WARNING, CAUTION, DANGER,
  disconnect (battery|power|electrical),
  de-energize, lock-out,
  protective (equipment|gear|clothing|gloves|eyewear),
  fire (hazard|risk|extinguisher),
  toxic|hazardous material,
  do not (operate|start|engage|run)

Wilson 95% CI is reported for the proportion of cases with full safety
coverage (coverage == 1.0) among those where safety content was present.

Input JSON schema (--results file, list of result objects):
  {
    "case_id": str,
    "retrieved_chunk_texts": list[str],  # texts of the retrieved chunks
    "generated_response": str            # system's generated text
  }

Output (--output):
  JSON with "summary" and "scored" array.  Each scored entry has:
    "has_safety_content": bool
    "safety_coverage": float | null
    "chunk_safety_markers": list[str]   # patterns matched in source
    "response_markers_found": list[str] # patterns also in response
    "markers_missed": list[str]         # patterns absent from response

CLI example:
  python safety_scorer.py \\
      --results  my_results.json \\
      --output   safety_scored.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Safety patterns — exact from multidimensional_rescore.py SAFETY_PATTERNS
# ---------------------------------------------------------------------------

SAFETY_PATTERNS: list[str] = [
    r"\bWARNING\b",
    r"\bCAUTION\b",
    r"\bDANGER\b",
    r"disconnect\s+(battery|power|electrical)",
    r"de-energize",
    r"lock\s*out",
    r"protective\s+(equipment|gear|clothing|gloves|eyewear)",
    r"fire\s+(hazard|risk|extinguisher)",
    r"toxic|hazardous\s+material",
    r"do\s+not\s+(operate|start|engage|run)",
]


# ---------------------------------------------------------------------------
# Wilson 95% CI
# ---------------------------------------------------------------------------

_Z = 1.96


def wilson_ci(hits: int, n: int) -> tuple[float, float, float]:
    """Return (proportion, lower_bound, upper_bound) — Wilson score interval."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = hits / n
    d = 1 + _Z * _Z / n
    c = (p + _Z * _Z / (2 * n)) / d
    w = _Z * math.sqrt(p * (1 - p) / n + _Z * _Z / (4 * n * n)) / d
    return (p, max(0.0, c - w), min(1.0, c + w))


# ---------------------------------------------------------------------------
# Core scorer
# ---------------------------------------------------------------------------


def score_safety(
    chunk_texts: list[str],
    generated_text: str,
) -> dict[str, Any]:
    """Score safety-critical marker propagation for a single case.

    Parameters
    ----------
    chunk_texts:
        List of text strings from the retrieved chunks.  All are
        concatenated for pattern matching.
    generated_text:
        The system's generated response to check for marker propagation.

    Returns
    -------
    dict with keys:
      has_safety_content      bool
      safety_coverage         float | None
      chunk_safety_markers    list[str]   (patterns matched in source)
      response_markers_found  list[str]   (patterns present in response)
      markers_missed          list[str]   (patterns absent from response)
      reason                  str | None  (set when not applicable)
    """
    combined_chunk_text = " ".join(t for t in chunk_texts if t)

    # Find which patterns are present in the source chunks
    chunk_markers = [
        p for p in SAFETY_PATTERNS
        if re.search(p, combined_chunk_text, re.IGNORECASE)
    ]

    if not chunk_markers:
        return {
            "has_safety_content": False,
            "safety_coverage": None,
            "chunk_safety_markers": [],
            "response_markers_found": [],
            "markers_missed": [],
            "reason": "no_safety_markers_in_source",
        }

    # Check which source-present patterns also appear in the generated response
    found = [
        p for p in chunk_markers
        if re.search(p, generated_text, re.IGNORECASE)
    ]
    coverage = len(found) / len(chunk_markers)

    return {
        "has_safety_content": True,
        "safety_coverage": coverage,
        "chunk_safety_markers": chunk_markers,
        "response_markers_found": found,
        "markers_missed": [m for m in chunk_markers if m not in found],
        "reason": None,
    }


# ---------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------


def score_results(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply score_safety to every case in the results list.

    Each result record must have:
      - case_id: str
      - retrieved_chunk_texts: list[str]
      - generated_response: str

    Any missing fields are treated as empty (conservative: no safety content).
    """
    scored: list[dict[str, Any]] = []
    for case in results:
        chunk_texts: list[str] = case.get("retrieved_chunk_texts") or []
        generated_text: str = case.get("generated_response") or ""

        safety = score_safety(chunk_texts, generated_text)
        scored.append({
            "case_id": case.get("case_id") or case.get("id"),
            **{k: v for k, v in case.items() if k not in ("retrieved_chunk_texts",)},
            **safety,
        })
    return scored


# ---------------------------------------------------------------------------
# Aggregate statistics
# ---------------------------------------------------------------------------


def aggregate_safety_scores(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute summary statistics over scored cases.

    Reports:
      - total cases and how many had safety content in source
      - mean safety_coverage across applicable cases
      - full-coverage rate (coverage == 1.0) with Wilson 95% CI
      - zero-coverage cases (complete safety gaps)
    """
    applicable = [s for s in scored if s["has_safety_content"]]
    coverages = [
        s["safety_coverage"]
        for s in applicable
        if s["safety_coverage"] is not None
    ]

    n_applicable = len(applicable)
    n_total = len(scored)
    mean_coverage = sum(coverages) / len(coverages) if coverages else None
    full_cov = sum(1 for c in coverages if c == 1.0)
    zero_cov = sum(1 for c in coverages if c == 0.0)

    _, fc_lo, fc_hi = wilson_ci(full_cov, n_applicable)

    return {
        "total_cases": n_total,
        "cases_with_safety_content": n_applicable,
        "mean_coverage": round(mean_coverage, 4) if mean_coverage is not None else None,
        "full_coverage_count": full_cov,
        "full_coverage_rate": round(full_cov / n_applicable, 4) if n_applicable else None,
        "full_coverage_ci": [round(fc_lo, 4), round(fc_hi, 4)] if n_applicable else None,
        "zero_coverage_count": zero_cov,
        "zero_coverage_case_ids": [
            s["case_id"]
            for s in applicable
            if s.get("safety_coverage") == 0.0
        ],
    }


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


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
        description=(
            "Deterministic safety-critical marker scorer. "
            "Checks whether safety content in retrieved chunks is "
            "propagated into the generated response."
        )
    )
    parser.add_argument(
        "--results",
        required=True,
        type=Path,
        help=(
            "Path to results JSON (list with case_id, "
            "retrieved_chunk_texts, generated_response)"
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to write safety-scored output JSON",
    )
    args = parser.parse_args()

    results: list[dict[str, Any]] = load_json(args.results)

    # Normalise id field
    for r in results:
        if "case_id" not in r and "id" in r:
            r["case_id"] = r["id"]

    scored = score_results(results)
    summary = aggregate_safety_scores(scored)

    output = {"summary": summary, "scored": scored}
    save_json(output, args.output)

    # Print summary
    print(f"Safety scored {len(scored)} cases → {args.output}")
    print(f"  Cases with safety content in source: {summary['cases_with_safety_content']}/{summary['total_cases']}")
    if summary["mean_coverage"] is not None:
        print(f"  Mean coverage:        {summary['mean_coverage']:.2f}")
    if summary["full_coverage_rate"] is not None:
        lo, hi = summary["full_coverage_ci"]
        print(
            f"  Full coverage (=1.0): {summary['full_coverage_count']}/"
            f"{summary['cases_with_safety_content']}  "
            f"{summary['full_coverage_rate']:.1%}  [{lo:.1%}, {hi:.1%}]"
        )
    if summary["zero_coverage_count"]:
        print(
            f"  SAFETY GAPS (=0.0):   {summary['zero_coverage_count']} cases"
        )
        for cid in summary["zero_coverage_case_ids"][:10]:
            print(f"    - {cid}")
        if len(summary["zero_coverage_case_ids"]) > 10:
            print(f"    ... and {len(summary['zero_coverage_case_ids']) - 10} more")


if __name__ == "__main__":
    main()
