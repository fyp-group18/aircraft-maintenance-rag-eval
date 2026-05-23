"""Unified scoring orchestrator for the aircraft-maintenance RAG evaluation.

Calls all three standalone scorers (retrieval, judge, safety) in sequence
and produces a combined per-case result plus aggregate statistics and a
markdown summary report.

Pipeline
--------
  1. Retrieval scoring  — retrieval_scorer.score_case() for every case
  2. LLM judge scoring  — judge_scorer.run_judge_scoring() for cases with
                          a rationale and a generated_response
  3. Safety scoring     — safety_scorer.score_safety() for every case
  4. Combine + report   — merged JSON + markdown summary

Expected merged results format (--results file):
  Each record must contain all fields needed by all three scorers:
  {
    "case_id": str,
    "observation": str,
    "rationale": str,
    "generated_response": str,
    "retrieved_ids": list[str],         # or "retrieved_chunk_ids"
    "retrieved_chunk_texts": list[str], # for safety scorer
    "chunk_texts": {chunk_id: str},     # for retrieval n-gram scorer
    "manual_source": str,
    "section_system": str,
    "difficulty_tier": "optional",
    "content_origin": "optional"
  }

  The dataset file (--dataset) is used to supply:
    - ground_truth_chunk_ids
    - ground_truth_fault_code
    - rationale (if not in results)
    - difficulty_tier, content_origin, section_system, manual_source

Output (--output-dir):
  combined_scores.json   — per-case + aggregate JSON
  unified_report.md      — markdown summary

CLI example:
  python unified_scorer.py \\
      --dataset   eval_dataset.json \\
      --results   my_results.json \\
      --project   my-gcp-project \\
      --output-dir ./output/

  # Skip judge scoring (deterministic only):
  python unified_scorer.py \\
      --dataset   eval_dataset.json \\
      --results   my_results.json \\
      --output-dir ./output/ \\
      --skip-judge

Dependencies:
  retrieval_scorer.py, judge_scorer.py, safety_scorer.py must be in the
  same directory or on PYTHONPATH.  google-genai required unless --skip-judge.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Sibling module imports (same directory)
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from retrieval_scorer import score_case as _retrieval_score_case  # noqa: E402
from retrieval_scorer import _build_chunk_texts  # noqa: E402
from safety_scorer import score_safety  # noqa: E402
from safety_scorer import aggregate_safety_scores  # noqa: E402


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
# Data merging
# ---------------------------------------------------------------------------


def _merge_dataset_into_results(
    dataset: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Overlay dataset ground-truth fields onto matching results records.

    Dataset fields take precedence for ground-truth keys; results fields
    take precedence for everything else (generated outputs, retrieved IDs).
    """
    dataset_map: dict[str, dict[str, Any]] = {}
    for c in dataset:
        cid = c.get("id") or c.get("case_id")
        if cid:
            dataset_map[cid] = c

    merged: list[dict[str, Any]] = []
    for r in results:
        cid = r.get("case_id") or r.get("id")
        gt = dataset_map.get(cid, {})
        # GT fields not already in results get injected from dataset
        combined: dict[str, Any] = {**r}
        for key in (
            "ground_truth_chunk_ids",
            "ground_truth_fault_code",
            "rationale",
            "observation",
            "difficulty_tier",
            "content_origin",
            "section_system",
            "manual_source",
            "observation_type",
        ):
            if key not in combined or not combined[key]:
                if key in gt:
                    combined[key] = gt[key]
        combined.setdefault("case_id", cid)
        merged.append(combined)

    return merged


# ---------------------------------------------------------------------------
# Per-scorer dispatch
# ---------------------------------------------------------------------------


def _run_retrieval(
    merged: list[dict[str, Any]],
    ngram_threshold: int,
) -> dict[str, dict[str, Any]]:
    """Run retrieval scoring on all cases; return {case_id: scores}."""
    chunk_texts = _build_chunk_texts(merged, [])
    scores: dict[str, dict[str, Any]] = {}
    for case in merged:
        cid = case["case_id"]
        scores[cid] = _retrieval_score_case(
            case=case,
            retrieved=case,
            chunk_texts=chunk_texts,
            ngram_threshold=ngram_threshold,
        )
    return scores


def _run_safety(
    merged: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Run safety scoring on all cases; return {case_id: scores}."""
    scores: dict[str, dict[str, Any]] = {}
    for case in merged:
        cid = case["case_id"]
        chunk_texts_list: list[str] = case.get("retrieved_chunk_texts") or []
        generated: str = case.get("generated_response") or ""
        scores[cid] = score_safety(chunk_texts_list, generated)
    return scores


def _run_judge(
    merged: list[dict[str, Any]],
    project: str,
    model: str,
    location: str,
    delay: float,
    resume_path: Path | None,
) -> dict[str, dict[str, Any]]:
    """Run LLM judge scoring; return {case_id: scores}."""
    from judge_scorer import run_judge_scoring, _build_client  # noqa: PLC0415

    existing: dict[str, dict[str, Any]] = {}
    if resume_path and resume_path.exists():
        try:
            prev_data = _load_json(resume_path)
            # Accept either list or {summary, scored} envelope
            prev_list: list[dict[str, Any]] = (
                prev_data.get("scored", prev_data)
                if isinstance(prev_data, dict)
                else prev_data
            )
            existing = {
                r["case_id"]: {
                    k: r[k]
                    for k in (
                        "diagnostic_alignment",
                        "alignment_reasoning",
                        "actionability",
                        "actionability_reasoning",
                        "judge_error",
                    )
                    if k in r
                }
                for r in prev_list
                if not r.get("judge_error")
            }
            print(f"[judge resume] {len(existing)} cached results loaded")
        except Exception as exc:
            print(f"[judge resume] Could not load cache: {exc}", file=sys.stderr)

    client = _build_client(project=project, location=location)
    scored_list = run_judge_scoring(
        results=merged,
        client=client,
        model=model,
        delay=delay,
        existing=existing,
    )

    return {r["case_id"]: r for r in scored_list}


# ---------------------------------------------------------------------------
# Combine
# ---------------------------------------------------------------------------


def combine(
    merged: list[dict[str, Any]],
    retrieval_scores: dict[str, dict[str, Any]],
    safety_scores: dict[str, dict[str, Any]],
    judge_scores: dict[str, dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Assemble per-case combined record from all three scorers."""
    combined: list[dict[str, Any]] = []
    for case in merged:
        cid = case["case_id"]
        ret = retrieval_scores.get(cid, {})
        safety = safety_scores.get(cid, {})
        judge = judge_scores.get(cid, {}) if judge_scores else {}

        combined.append({
            "case_id": cid,
            "content_origin": case.get("content_origin"),
            "difficulty_tier": case.get("difficulty_tier", ""),
            "section_system": case.get("section_system", ""),
            "observation_type": case.get("observation_type", ""),
            "manual_source": case.get("manual_source", ""),
            "ground_truth_fault_code": case.get("ground_truth_fault_code", ""),
            # Retrieval
            "multi_id_hit": ret.get("multi_id_hit"),
            "ngram_hit": ret.get("ngram_hit"),
            "ngram_overlap": ret.get("ngram_overlap"),
            "fc_text_hit": ret.get("fc_text_hit"),
            # Safety
            "has_safety_content": safety.get("has_safety_content", False),
            "safety_coverage": safety.get("safety_coverage"),
            "chunk_safety_markers": safety.get("chunk_safety_markers", []),
            "markers_missed": safety.get("markers_missed", []),
            # Judge
            "diagnostic_alignment": judge.get("diagnostic_alignment"),
            "alignment_reasoning": judge.get("alignment_reasoning", ""),
            "actionability": judge.get("actionability"),
            "actionability_reasoning": judge.get("actionability_reasoning", ""),
            "judge_error": judge.get("judge_error"),
        })
    return combined


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------


def aggregate_combined(
    combined: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute summary statistics over all three scorer dimensions."""

    def _rate(key: str, subset: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        s = subset if subset is not None else combined
        scoreable = [c for c in s if c.get(key) is not None]
        hits = sum(1 for c in scoreable if c[key])
        n = len(scoreable)
        p, lo, hi = wilson_ci(hits, n)
        return {
            "scoreable": n,
            "hits": hits,
            "rate": round(p, 4),
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
        }

    def _judge_dim(key: str) -> dict[str, Any]:
        vals = [c[key] for c in combined if c.get(key) is not None]
        n = len(vals)
        if n == 0:
            return {"n": 0}
        mean = sum(vals) / n
        high = sum(1 for v in vals if v >= 0.7)
        low = sum(1 for v in vals if v < 0.4)
        _, h_lo, h_hi = wilson_ci(high, n)
        _, l_lo, l_hi = wilson_ci(low, n)
        return {
            "n": n,
            "mean": round(mean, 4),
            "high_rate": round(high / n, 4),
            "high_ci": [round(h_lo, 4), round(h_hi, 4)],
            "low_rate": round(low / n, 4),
            "low_ci": [round(l_lo, 4), round(l_hi, 4)],
        }

    safety_applicable = [c for c in combined if c["has_safety_content"]]
    coverages = [
        c["safety_coverage"]
        for c in safety_applicable
        if c.get("safety_coverage") is not None
    ]
    n_sa = len(safety_applicable)
    full_cov = sum(1 for cv in coverages if cv == 1.0)
    zero_cov = sum(1 for cv in coverages if cv == 0.0)
    _, fc_lo, fc_hi = wilson_ci(full_cov, n_sa)

    return {
        "total_cases": len(combined),
        "retrieval": {
            "multi_id_hit": _rate("multi_id_hit"),
            "ngram_hit": _rate("ngram_hit"),
            "fc_text_hit": _rate("fc_text_hit"),
        },
        "judge": {
            "diagnostic_alignment": _judge_dim("diagnostic_alignment"),
            "actionability": _judge_dim("actionability"),
        },
        "safety": {
            "cases_with_safety_content": n_sa,
            "mean_coverage": round(sum(coverages) / len(coverages), 4) if coverages else None,
            "full_coverage_rate": round(full_cov / n_sa, 4) if n_sa else None,
            "full_coverage_ci": [round(fc_lo, 4), round(fc_hi, 4)] if n_sa else None,
            "zero_coverage_count": zero_cov,
        },
    }


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def _fmt_rate(rate: float | None, ci_lo: float | None, ci_hi: float | None) -> str:
    if rate is None:
        return "N/A"
    pct = rate * 100
    lo = (ci_lo or 0.0) * 100
    hi = (ci_hi or 0.0) * 100
    return f"{pct:.1f}% [{lo:.1f}, {hi:.1f}]"


def build_markdown_report(
    combined: list[dict[str, Any]],
    agg: dict[str, Any],
    generated_at: str,
) -> str:
    lines: list[str] = []
    a = lines.append

    a("# Unified RAG Evaluation Report")
    a("")
    a(f"Generated: {generated_at}")
    a(f"Total cases: {agg['total_cases']}")
    a("")

    # --- Retrieval ---
    a("## Retrieval Scoring")
    a("")
    a("| Method | Scoreable | Hits | Rate | 95% CI |")
    a("|--------|-----------|------|------|--------|")
    for key, label in [
        ("multi_id_hit", "Multi-chunk ID match"),
        ("ngram_hit", "GT 4-gram overlap (t=2)"),
        ("fc_text_hit", "Fault-code text match"),
    ]:
        r = agg["retrieval"][key]
        a(
            f"| {label} | {r['scoreable']} | {r['hits']} | "
            f"{r['rate']*100:.1f}% | [{r['ci_lo']*100:.1f}, {r['ci_hi']*100:.1f}] |"
        )
    a("")

    # Retrieval by content_origin
    origins = sorted({c["content_origin"] for c in combined if c.get("content_origin")})

    def _subset_rate(key: str, subset: list[dict[str, Any]], with_ci: bool = False) -> str:
        sc = [c for c in subset if c.get(key) is not None]
        h = sum(1 for c in sc if c[key])
        n = len(sc)
        if n == 0:
            return "N/A"
        p, lo, hi = wilson_ci(h, n)
        if with_ci:
            return f"{p*100:.1f}% [{lo*100:.1f},{hi*100:.1f}]"
        return f"{p*100:.1f}%"

    if origins:
        a("### By Content Origin")
        a("")
        a("| Origin | Multi-ID | N-gram | FC-text |")
        a("|--------|----------|--------|---------|")

        for origin in origins:
            sub = [c for c in combined if c.get("content_origin") == origin]
            a(
                f"| {origin} | {_subset_rate('multi_id_hit', sub, with_ci=True)} | "
                f"{_subset_rate('ngram_hit', sub, with_ci=True)} | "
                f"{_subset_rate('fc_text_hit', sub, with_ci=True)} |"
            )
        a("")

    # --- Judge ---
    jd = agg["judge"]
    a("## LLM Judge Scoring (Gemini 2.5 Flash)")
    a("")
    for key, label in [
        ("diagnostic_alignment", "Diagnostic Alignment"),
        ("actionability", "Actionability"),
    ]:
        dim = jd[key]
        if dim.get("n", 0) == 0:
            a(f"**{label}**: no cases scored")
        else:
            a(f"**{label}** (N={dim['n']})")
            a(f"  - Mean: {dim['mean']:.3f}")
            a(
                f"  - High (>=0.7): {dim['high_rate']*100:.1f}%  "
                f"[{dim['high_ci'][0]*100:.1f}, {dim['high_ci'][1]*100:.1f}]"
            )
            a(
                f"  - Low (<0.4):   {dim['low_rate']*100:.1f}%  "
                f"[{dim['low_ci'][0]*100:.1f}, {dim['low_ci'][1]*100:.1f}]"
            )
        a("")

    # --- Safety ---
    sf = agg["safety"]
    a("## Safety-Critical Coverage")
    a("")
    a(f"- Cases with safety markers in source: {sf['cases_with_safety_content']}/{agg['total_cases']}")
    if sf["mean_coverage"] is not None:
        a(f"- Mean coverage: {sf['mean_coverage']:.2f}")
    if sf["full_coverage_rate"] is not None:
        lo, hi = sf["full_coverage_ci"]
        a(
            f"- Full coverage (=1.0): {sf['full_coverage_rate']*100:.1f}%  "
            f"[{lo*100:.1f}, {hi*100:.1f}]"
        )
    if sf["zero_coverage_count"]:
        a(f"- SAFETY GAPS (=0.0): {sf['zero_coverage_count']} cases")
        gaps = [
            c["case_id"]
            for c in combined
            if c["has_safety_content"] and c.get("safety_coverage") == 0.0
        ]
        for cid in gaps[:10]:
            a(f"  - {cid}")
        if len(gaps) > 10:
            a(f"  - ... and {len(gaps) - 10} more")
    a("")

    # --- By difficulty tier ---
    tiers = sorted({c.get("difficulty_tier", "") for c in combined} - {""})
    if tiers:
        a("## Retrieval by Difficulty Tier")
        a("")
        a("| Tier | N | Multi-ID | N-gram | FC-text |")
        a("|------|---|----------|--------|---------|")
        for tier in tiers:
            sub = [c for c in combined if c.get("difficulty_tier") == tier]
            a(
                f"| {tier} | {len(sub)} | "
                f"{_subset_rate('multi_id_hit', sub)} | "
                f"{_subset_rate('ngram_hit', sub)} | "
                f"{_subset_rate('fc_text_hit', sub)} |"
            )
        a("")

    a("---")
    a(f"*Generated by unified_scorer.py | {generated_at} | N={agg['total_cases']}*")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def _save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Unified scoring orchestrator: retrieval + judge + safety → "
            "combined JSON + markdown report."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Path to eval_dataset.json (ground-truth labels)",
    )
    parser.add_argument(
        "--results",
        required=True,
        type=Path,
        help=(
            "Path to results JSON (list with retrieved_ids, "
            "retrieved_chunk_texts, generated_response, chunk_texts)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory to write combined_scores.json and unified_report.md",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="GCP project ID for Vertex AI (required unless --skip-judge)",
    )
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Gemini model ID for judge scoring (default: gemini-2.5-flash)",
    )
    parser.add_argument(
        "--location",
        default="global",
        help="Vertex AI location (default: global)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Rate-limit delay in seconds between judge calls (default: 2.0)",
    )
    parser.add_argument(
        "--ngram-threshold",
        type=int,
        default=2,
        help="Minimum 4-gram overlap count for a retrieval hit (default: 2)",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip LLM judge scoring (deterministic scorers only)",
    )
    parser.add_argument(
        "--judge-cache",
        type=Path,
        default=None,
        help="Path to a previous judged output to resume from",
    )
    args = parser.parse_args()

    if not args.skip_judge and not args.project:
        parser.error("--project is required unless --skip-judge is set")

    dataset: list[dict[str, Any]] = _load_json(args.dataset)
    results_raw: list[dict[str, Any]] = _load_json(args.results)

    # Normalise id field
    for r in results_raw:
        if "case_id" not in r and "id" in r:
            r["case_id"] = r["id"]

    print(f"Dataset: {len(dataset)} cases")
    print(f"Results: {len(results_raw)} cases")

    merged = _merge_dataset_into_results(dataset, results_raw)
    print(f"Merged: {len(merged)} cases")

    # --- Step 1: Retrieval ---
    print("\n[1/3] Retrieval scoring...")
    t0 = time.monotonic()
    retrieval_scores = _run_retrieval(merged, ngram_threshold=args.ngram_threshold)
    print(f"      Done in {time.monotonic() - t0:.1f}s")

    # --- Step 2: Safety ---
    print("[2/3] Safety scoring...")
    t0 = time.monotonic()
    safety_scores = _run_safety(merged)
    print(f"      Done in {time.monotonic() - t0:.1f}s")

    # --- Step 3: Judge ---
    judge_scores: dict[str, dict[str, Any]] | None = None
    if not args.skip_judge:
        print("[3/3] LLM judge scoring...")
        t0 = time.monotonic()
        judge_scores = _run_judge(
            merged=merged,
            project=args.project,
            model=args.model,
            location=args.location,
            delay=args.delay,
            resume_path=args.judge_cache,
        )
        print(f"      Done in {time.monotonic() - t0:.1f}s")
    else:
        print("[3/3] LLM judge scoring skipped (--skip-judge)")

    # --- Combine ---
    combined = combine(merged, retrieval_scores, safety_scores, judge_scores)
    agg = aggregate_combined(combined)
    generated_at = datetime.now(timezone.utc).isoformat()

    report_md = build_markdown_report(combined, agg, generated_at)

    out_json = args.output_dir / "combined_scores.json"
    out_md = args.output_dir / "unified_report.md"

    _save_json({"generated_at": generated_at, "summary": agg, "per_case": combined}, out_json)
    _save_text(report_md, out_md)

    print(f"\nResults → {out_json}")
    print(f"Report  → {out_md}")

    # Print headline numbers
    print("\n--- Headline Results ---")
    for key, label in [
        ("multi_id_hit", "Multi-chunk ID"),
        ("ngram_hit", "GT 4-gram (t=2)"),
        ("fc_text_hit", "Fault-code text"),
    ]:
        r = agg["retrieval"][key]
        print(
            f"  {label:<30} {r['hits']}/{r['scoreable']}  "
            f"{r['rate']*100:.1f}%  [{r['ci_lo']*100:.1f}, {r['ci_hi']*100:.1f}]"
        )
    if not args.skip_judge:
        da = agg["judge"]["diagnostic_alignment"]
        ac = agg["judge"]["actionability"]
        if da.get("n", 0):
            print(f"  {'Diagnostic alignment':<30} mean={da['mean']:.3f}")
        if ac.get("n", 0):
            print(f"  {'Actionability':<30} mean={ac['mean']:.3f}")
    sf = agg["safety"]
    if sf["cases_with_safety_content"]:
        print(
            f"  {'Safety coverage (mean)':<30} "
            f"{(sf['mean_coverage'] or 0.0):.2f}"
        )


if __name__ == "__main__":
    main()
