"""
Standalone case-level observation-to-ground-truth mapping verifier.

Originally part of the HITL-DSS evaluation pipeline. Adapted for the
reproducibility package.

This script verifies that each eval case has a correct
observation → ground_truth mapping. It is NOT a fault-code existence check
(that is handled by cross_model_verify.py). This script checks: "Given this
technician observation, is the assigned ground truth (fault code or chunk) a
correct or plausible match?"

Two independent LLMs judge each case:
  Primary:   Gemini (configurable, default gemini-2.5-pro)
  Secondary: DeepSeek (configurable, default deepseek-ai/deepseek-v3.2-maas)

Disagreements are flagged for human review.

NOTE — removed dependencies from the original HITL-DSS pipeline:

  core.config.genai_client
    The original used a pre-configured Vertex AI singleton from the HITL-DSS
    config module. Here we construct google.genai.Client from CLI args.

  core.database.SessionLocal + core.models.DocumentChunkMultimodal
    The original fetched chunk text for prose cases from a live PostgreSQL
    database (pgvector / Cloud SQL). In this standalone version, chunk text is
    read from a --chunks JSON file instead. The file must be a flat mapping of
    {"<chunk_id>": "<chunk_text>", ...}. Users must export this mapping from
    their own database before running the script. See --chunks argument.

Usage:
    python case_level_verify.py \\
        --dataset combined_eval_dataset.json \\
        --chunks chunks.json \\
        --project my-gcp-project \\
        --output case_level_results.json

    # Resume from checkpoint
    python case_level_verify.py \\
        --dataset combined_eval_dataset.json \\
        --chunks chunks.json \\
        --project my-gcp-project \\
        --output case_level_results.json \\
        --resume case_level_results.json

Input format:
    --dataset: JSON array of eval cases. Each case must have at minimum:
        {
          "id": str,
          "origin": "table" | "prose",
          "observation": str,
          "ground_truth_fault_code": str,          # required for table cases
          "ground_truth_chunk_id": str | null,     # required for prose cases
          "manual_source": str,
          "section_system": str,
          "difficulty_tier": "easy" | "medium" | "hard",
          "observation_type": str
        }
        Cases with origin=="prose" that have no matching chunk_id in --chunks
        will be skipped with verdict ERROR.

    --chunks: JSON object mapping chunk_id -> chunk_text:
        {
          "abc123": "The landing gear actuator must be inspected...",
          ...
        }
        To produce this file from the HITL-DSS database:
          psql $DATABASE_URL -c "\\copy (SELECT id, text FROM document_chunk_multimodal) TO chunks.csv CSV HEADER"
        Then convert to JSON with any script of your choice.

Checkpoint / resume:
    Progress is written to --output after every 50 cases. Pass --resume with
    the same path to pick up from where a previous run stopped. Cases already
    in the output file are skipped.

Output files:
    --output (e.g. case_level_results.json) — full per-case results
    <stem>_manifest.json                    — flagged cases sorted by priority
    <stem>_checkpoint.json                  — rolling checkpoint
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import google.genai as genai
from google.genai import types as genai_types


# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------

MODEL_PRIMARY_DEFAULT = "gemini-2.5-pro"
MODEL_SECONDARY_DEFAULT = "deepseek-ai/deepseek-v3.2-maas"

GEMINI_DELAY_DEFAULT = 1.5    # seconds between Gemini calls
DEEPSEEK_DELAY_DEFAULT = 2.5  # conservative rate-limiting for DeepSeek via Vertex
MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# Verification prompts
# ---------------------------------------------------------------------------

_TABLE_VERIFY_PROMPT = """\
You are verifying the quality of a synthetic evaluation dataset for an aircraft \
fault diagnosis system.

TECHNICIAN OBSERVATION (synthetic, written to simulate field language):
{observation}

ASSIGNED GROUND TRUTH FAULT CODE:
{fault_code}

MANUAL SOURCE: {manual_source}
SECTION/SYSTEM: {section_system}

{chunk_context}

TASK: Judge whether this observation PLAUSIBLY maps to this fault code.

Criteria:
- Would a technician describing this fault code's symptoms plausibly write something \
like this observation?
- The observation does NOT need to be an exact match — it can describe downstream \
effects, use slang, or focus on one aspect of the fault.
- But it must be DIAGNOSTICALLY RELATED. An observation about brakes should not map \
to an engine fault code.
- If the observation could map to MULTIPLE fault codes, that's acceptable as long as \
the assigned code is one valid option.

Respond in this exact JSON format, nothing else:
{{"verdict": "VALID" | "INVALID" | "AMBIGUOUS", "confidence": "high" | "medium" | "low", \
"reasoning": "<one sentence explaining your judgment>", \
"better_code": "<if INVALID, suggest what the correct fault code should be, or null>"}}

Rules for verdicts:
- VALID: The observation is a plausible description of this fault. A technician \
experiencing this fault might write this.
- INVALID: The observation describes a clearly different fault or system. The mapping \
is wrong.
- AMBIGUOUS: The observation could plausibly map to this fault code OR to a different \
one. The mapping is defensible but not the strongest match.
"""

_PROSE_VERIFY_PROMPT = """\
You are verifying the quality of a synthetic evaluation dataset for an aircraft \
diagnostic retrieval system.

TECHNICIAN OBSERVATION (synthetic, written to simulate field language):
{observation}

ASSIGNED GROUND TRUTH MANUAL PASSAGE:
---
{chunk_text}
---

MANUAL SOURCE: {manual_source}
SECTION/SYSTEM: {section_system}

TASK: Judge whether a retrieval system SHOULD return this passage in response to \
this observation.

Criteria:
- Would this passage help a technician who reported this observation?
- The passage does NOT need to answer the observation directly — it can contain \
relevant procedures, inspection steps, or technical context.
- But the passage must be TOPICALLY RELEVANT. A passage about wing inspection should \
not be the ground truth for an engine observation.
- If multiple passages could be relevant, that's acceptable as long as this passage \
is one valid result.

Respond in this exact JSON format, nothing else:
{{"verdict": "VALID" | "INVALID" | "AMBIGUOUS", "confidence": "high" | "medium" | "low", \
"reasoning": "<one sentence explaining your judgment>"}}

Rules for verdicts:
- VALID: This passage is relevant to the observation. A retrieval system returning it \
would be helpful.
- INVALID: This passage is about a clearly different topic, system, or procedure. \
The mapping is wrong.
- AMBIGUOUS: The passage is tangentially relevant but not the best match. The mapping \
is defensible but weak.
"""


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def _build_table_prompt(case: dict[str, Any]) -> str:
    chunk_context = ""
    if case.get("_chunk_text"):
        chunk_context = (
            "RELEVANT MANUAL PASSAGE (for additional context):\n---\n"
            + case["_chunk_text"][:2000]
            + "\n---"
        )
    return _TABLE_VERIFY_PROMPT.format(
        observation=case["observation"],
        fault_code=case["ground_truth_fault_code"],
        manual_source=case["manual_source"],
        section_system=case["section_system"],
        chunk_context=chunk_context,
    )


def _build_prose_prompt(case: dict[str, Any]) -> str:
    return _PROSE_VERIFY_PROMPT.format(
        observation=case["observation"],
        chunk_text=case["_chunk_text"][:3000],
        manual_source=case["manual_source"],
        section_system=case["section_system"],
    )


# ---------------------------------------------------------------------------
# JSON response parser
# ---------------------------------------------------------------------------


def _parse_json_response(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        return {"verdict": "ERROR", "reasoning": f"No JSON found: {text[:120]}"}
    depth, end = 0, start
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError:
        return {"verdict": "ERROR", "reasoning": f"Parse failed: {text[:120]}"}


# ---------------------------------------------------------------------------
# Model call with retry
# ---------------------------------------------------------------------------


def _call_model(
    client: genai.Client,
    model_id: str,
    prompt: str,
    delay_after: float,
) -> dict[str, Any]:
    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=4000,
                ),
            )
            raw_text = response.text
            if raw_text is None:
                raw_text = ""
                if response.candidates:
                    for part in response.candidates[0].content.parts or []:
                        if hasattr(part, "text") and part.text:
                            raw_text += part.text
                if not raw_text:
                    finish = (
                        getattr(response.candidates[0], "finish_reason", "unknown")
                        if response.candidates
                        else "no_candidates"
                    )
                    return {
                        "verdict": "ERROR",
                        "reasoning": f"Empty response (finish={finish})",
                    }
            time.sleep(delay_after)
            return _parse_json_response(raw_text)
        except Exception as exc:
            wait = 5 * (attempt + 1)
            print(
                f"  [{model_id} attempt {attempt+1}/{MAX_RETRIES}] "
                f"{str(exc)[:80]} — retry in {wait}s"
            )
            time.sleep(wait)
    return {"verdict": "ERROR", "reasoning": "All retries failed"}


# ---------------------------------------------------------------------------
# Chunk text loader (file-based, replaces DB query)
# ---------------------------------------------------------------------------


def _attach_chunk_texts(
    cases: list[dict[str, Any]],
    chunk_map: dict[str, str],
) -> None:
    """Attach chunk text from the in-memory chunk_map to each case as _chunk_text.

    In the original HITL-DSS pipeline, chunk text was fetched from PostgreSQL
    (DocumentChunkMultimodal.text) in a single batched query. Here we read
    from a pre-exported dict (chunk_id -> text) loaded from --chunks.
    """
    missing: list[str] = []
    for case in cases:
        cid = case.get("ground_truth_chunk_id")
        if cid and cid != "UNRESOLVED":
            text = chunk_map.get(cid)
            case["_chunk_text"] = text
            if text is None and case.get("origin") == "prose":
                missing.append(case["id"])
        else:
            case["_chunk_text"] = None

    if missing:
        print(
            f"WARNING: {len(missing)} prose case(s) have no chunk text in --chunks file "
            f"and will be skipped."
        )
        if len(missing) <= 20:
            print(f"  IDs: {missing}")


# ---------------------------------------------------------------------------
# Agreement determination
# ---------------------------------------------------------------------------


def _determine_agreement(g: dict[str, Any], d: dict[str, Any]) -> str:
    gv = g.get("verdict", "ERROR")
    dv = d.get("verdict", "ERROR")
    if gv == "ERROR" or dv == "ERROR":
        return "PARTIAL"
    if gv == dv:
        return "AGREE"
    return "DISAGREE"


# ---------------------------------------------------------------------------
# Core verification loop
# ---------------------------------------------------------------------------


def run_verification(
    client: genai.Client,
    all_cases: list[dict[str, Any]],
    primary_model: str,
    secondary_model: str,
    gemini_delay: float,
    deepseek_delay: float,
    start_index: int,
    existing_results: list[dict[str, Any]],
    checkpoint_path: Path,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = list(existing_results)
    total = len(all_cases)

    for i, case in enumerate(all_cases[start_index:], start=start_index):
        case_num = i + 1
        print(
            f"[{case_num}/{total}] {case['id']} ({case['origin']})...",
            end=" ",
            flush=True,
        )

        if case["origin"] == "prose" and not case.get("_chunk_text"):
            result: dict[str, Any] = {
                "id": case["id"],
                "origin": case["origin"],
                "difficulty_tier": case.get("difficulty_tier", ""),
                "observation_type": case.get("observation_type", ""),
                "observation": case["observation"],
                "ground_truth_fault_code": case.get("ground_truth_fault_code", ""),
                "ground_truth_chunk_id": case.get("ground_truth_chunk_id", ""),
                "gemini": {
                    "verdict": "ERROR",
                    "reasoning": "Chunk text not found in --chunks file",
                },
                "deepseek": {
                    "verdict": "ERROR",
                    "reasoning": "Chunk text not found in --chunks file",
                },
                "agreement": "PARTIAL",
            }
            results.append(result)
            print("SKIP (no chunk text)")
            continue

        if case["origin"] == "table":
            prompt = _build_table_prompt(case)
        else:
            prompt = _build_prose_prompt(case)

        gemini_result = _call_model(client, primary_model, prompt, gemini_delay)
        deepseek_result = _call_model(client, secondary_model, prompt, deepseek_delay)
        agreement = _determine_agreement(gemini_result, deepseek_result)

        result = {
            "id": case["id"],
            "origin": case["origin"],
            "difficulty_tier": case.get("difficulty_tier", ""),
            "observation_type": case.get("observation_type", ""),
            "observation": case["observation"],
            "ground_truth_fault_code": case.get("ground_truth_fault_code", ""),
            "ground_truth_chunk_id": case.get("ground_truth_chunk_id", ""),
            "gemini": gemini_result,
            "deepseek": deepseek_result,
            "agreement": agreement,
        }
        results.append(result)

        gv = gemini_result.get("verdict", "?")
        dv = deepseek_result.get("verdict", "?")
        print(f"G:{gv} D:{dv} -> {agreement}")

        # Rolling checkpoint every 50 cases
        if case_num % 50 == 0:
            with open(checkpoint_path, "w") as f:
                json.dump(
                    {"checkpoint_at": case_num, "results": results}, f, indent=2
                )
            print(f"  [Checkpoint saved: {case_num} cases -> {checkpoint_path}]")

    return results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _analyze(results: list[dict[str, Any]]) -> None:
    n = len(results)
    agreement_counts = Counter(r["agreement"] for r in results)
    print("\n=== OVERALL AGREEMENT ===")
    for k, v in agreement_counts.most_common():
        print(f"  {k}: {v} ({v/n*100:.1f}%)")

    for model in ["gemini", "deepseek"]:
        verdicts = Counter(r[model].get("verdict", "?") for r in results)
        print(f"\n=== {model.upper()} VERDICTS ===")
        for k, v in verdicts.most_common():
            print(f"  {k}: {v} ({v/n*100:.1f}%)")

    for origin in ["table", "prose"]:
        subset = [r for r in results if r["origin"] == origin]
        if not subset:
            continue
        agree = Counter(r["agreement"] for r in subset)
        print(f"\n=== {origin.upper()} AGREEMENT (N={len(subset)}) ===")
        for k, v in agree.most_common():
            print(f"  {k}: {v} ({v/len(subset)*100:.1f}%)")

    for tier in ["easy", "medium", "hard"]:
        subset = [r for r in results if r.get("difficulty_tier") == tier]
        if not subset:
            continue
        agree = Counter(r["agreement"] for r in subset)
        print(f"\n=== {tier.upper()} DIFFICULTY AGREEMENT (N={len(subset)}) ===")
        for k, v in agree.most_common():
            print(f"  {k}: {v} ({v/len(subset)*100:.1f}%)")

    both_invalid = [
        r
        for r in results
        if r["gemini"].get("verdict") == "INVALID"
        and r["deepseek"].get("verdict") == "INVALID"
    ]
    print(f"\n=== BOTH MODELS SAY INVALID: {len(both_invalid)} ===")
    for r in both_invalid:
        print(
            f"  {r['id']} ({r['origin']}): "
            f"G: {r['gemini'].get('reasoning','')[:80]}"
        )
        print(f"    D: {r['deepseek'].get('reasoning','')[:80]}")

    disagree = [r for r in results if r["agreement"] == "DISAGREE"]
    print(f"\n=== DISAGREE: {len(disagree)} ===")
    for r in disagree:
        print(
            f"  {r['id']} ({r['origin']}): "
            f"G:{r['gemini'].get('verdict')} D:{r['deepseek'].get('verdict')}"
        )
        print(f"    Obs: {r['observation'][:100]}")
        print(f"    G: {r['gemini'].get('reasoning','')[:80]}")
        print(f"    D: {r['deepseek'].get('reasoning','')[:80]}")

    partial = [r for r in results if r["agreement"] == "PARTIAL"]
    print(f"\n=== PARTIAL (one model errored): {len(partial)} ===")
    for r in partial:
        print(
            f"  {r['id']}: G:{r['gemini'].get('verdict')} D:{r['deepseek'].get('verdict')}"
        )


def _build_manifest(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    manifest: list[dict[str, Any]] = []

    for r in results:
        gv = r["gemini"].get("verdict", "ERROR")
        dv = r["deepseek"].get("verdict", "ERROR")

        if gv == "INVALID" and dv == "INVALID":
            priority, reason = "critical", "Both models reject mapping"
        elif r["agreement"] == "DISAGREE":
            priority, reason = "high", f"Gemini={gv}, DeepSeek={dv}"
        elif gv == "AMBIGUOUS" and dv == "AMBIGUOUS":
            priority, reason = "medium", "Both models say ambiguous"
        elif r["agreement"] == "PARTIAL":
            priority, reason = "medium", f"Model error: Gemini={gv}, DeepSeek={dv}"
        else:
            continue

        manifest.append(
            {
                "id": r["id"],
                "origin": r["origin"],
                "priority": priority,
                "reason": reason,
                "observation": r["observation"],
                "ground_truth_fault_code": r.get("ground_truth_fault_code", ""),
                "ground_truth_chunk_id": r.get("ground_truth_chunk_id", ""),
                "gemini_verdict": gv,
                "gemini_reasoning": r["gemini"].get("reasoning", ""),
                "deepseek_verdict": dv,
                "deepseek_reasoning": r["deepseek"].get("reasoning", ""),
                "suggested_action": "REMOVE" if priority == "critical" else "REVIEW",
            }
        )

    manifest.sort(key=lambda x: priority_order[x["priority"]])
    return manifest


def _print_summary_report(
    results: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    primary_model: str,
    secondary_model: str,
    output_results: Path,
    output_manifest: Path,
) -> None:
    n = len(results)
    if n == 0:
        print("No results to report.")
        return

    def _count(pred: Any) -> int:
        return sum(1 for r in results if pred(r))

    both_valid = _count(
        lambda r: r["gemini"].get("verdict") == "VALID"
        and r["deepseek"].get("verdict") == "VALID"
    )
    both_ambiguous = _count(
        lambda r: r["gemini"].get("verdict") == "AMBIGUOUS"
        and r["deepseek"].get("verdict") == "AMBIGUOUS"
    )
    both_invalid = _count(
        lambda r: r["gemini"].get("verdict") == "INVALID"
        and r["deepseek"].get("verdict") == "INVALID"
    )
    disagree = _count(lambda r: r["agreement"] == "DISAGREE")
    partial = _count(lambda r: r["agreement"] == "PARTIAL")

    def _coarse(v: str) -> str:
        return "pass" if v in ("VALID", "AMBIGUOUS") else "fail"

    coarse_agree = _count(
        lambda r: _coarse(r["gemini"].get("verdict", "")) == _coarse(r["deepseek"].get("verdict", ""))
        and r["gemini"].get("verdict", "ERROR") != "ERROR"
        and r["deepseek"].get("verdict", "ERROR") != "ERROR"
    )

    table_cases = [r for r in results if r["origin"] == "table"]
    prose_cases = [r for r in results if r["origin"] == "prose"]

    def _origin_valid(subset: list[dict[str, Any]]) -> int:
        return sum(
            1
            for r in subset
            if r["gemini"].get("verdict") == "VALID"
            and r["deepseek"].get("verdict") == "VALID"
        )

    def _origin_flagged(subset: list[dict[str, Any]]) -> int:
        return sum(
            1
            for r in subset
            if r["gemini"].get("verdict") == "INVALID"
            or r["deepseek"].get("verdict") == "INVALID"
            or r["agreement"] in ("DISAGREE", "PARTIAL")
        )

    usable = _count(
        lambda r: r["gemini"].get("verdict") in ("VALID", "AMBIGUOUS")
        and r["deepseek"].get("verdict") in ("VALID", "AMBIGUOUS")
    )
    label_noise = both_invalid + disagree
    priority_counts = Counter(m["priority"] for m in manifest)

    secondary_short = secondary_model.split("/")[-1]

    print("\n" + "=" * 62)
    print("  CASE-LEVEL MAPPING VERIFICATION REPORT")
    print(f"  N={n}, Models: {primary_model} + {secondary_short}")
    print("=" * 62)

    print("\n--- OVERALL ---")
    print(f"  Total cases verified:     {n}")
    print(f"  Both VALID (clean):       {both_valid} ({both_valid/n*100:.1f}%)")
    print(f"  Both AMBIGUOUS:           {both_ambiguous} ({both_ambiguous/n*100:.1f}%)")
    print(f"  Both INVALID (bad):       {both_invalid} ({both_invalid/n*100:.1f}%)")
    print(f"  DISAGREE:                 {disagree} ({disagree/n*100:.1f}%)")
    print(f"  PARTIAL (model error):    {partial} ({partial/n*100:.1f}%)")

    print("\n--- INTER-MODEL AGREEMENT ---")
    strict_agree = _count(lambda r: r["agreement"] == "AGREE")
    print(
        f"  Strict agreement (same verdict): {strict_agree}/{n} ({strict_agree/n*100:.1f}%)"
    )
    print(
        f"  Coarse agreement (pass/fail):    {coarse_agree}/{n} ({coarse_agree/n*100:.1f}%)"
    )

    print("\n--- BY ORIGIN ---")
    print(f"  Table (N={len(table_cases)}):")
    tval = _origin_valid(table_cases)
    tflag = _origin_flagged(table_cases)
    print(
        f"    Both VALID: {tval} ({tval/max(len(table_cases),1)*100:.1f}%)  |  Flagged: {tflag}"
    )
    print(f"  Prose (N={len(prose_cases)}):")
    pval = _origin_valid(prose_cases)
    pflag = _origin_flagged(prose_cases)
    print(
        f"    Both VALID: {pval} ({pval/max(len(prose_cases),1)*100:.1f}%)  |  Flagged: {pflag}"
    )

    print("\n--- BY DIFFICULTY ---")
    for tier in ["easy", "medium", "hard"]:
        subset = [r for r in results if r.get("difficulty_tier") == tier]
        if subset:
            tv = _origin_valid(subset)
            print(
                f"  {tier.capitalize():6s}: Both VALID: {tv}/{len(subset)} ({tv/len(subset)*100:.1f}%)"
            )

    print("\n--- HUMAN REVIEW NEEDED ---")
    print(
        f"  Critical (both INVALID):    {priority_counts.get('critical', 0):3d}  -> suggest REMOVE from dataset"
    )
    print(
        f"  High (disagree):            {priority_counts.get('high', 0):3d}  -> human adjudicates"
    )
    print(
        f"  Medium (both ambiguous):    {priority_counts.get('medium', 0):3d}  -> human decides keep/strengthen"
    )

    print("\n--- DATASET QUALITY ESTIMATE ---")
    print(f"  Clean cases (both VALID):                 {both_valid}/{n}")
    print(f"  Usable cases (VALID or AMBIGUOUS):        {usable}/{n}")
    print(
        f"  Estimated label noise (INVALID+DISAGREE): {label_noise}/{n} ({label_noise/n*100:.1f}%)"
    )

    print(f"\n  Review manifest: {output_manifest}")
    print(f"  Full results:    {output_results}")
    print("=" * 62)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_client(project: str, location: str) -> genai.Client:
    return genai.Client(vertexai=True, project=project, location=location)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone case-level observation-to-ground-truth mapping verifier. "
            "Verifies that each eval case correctly maps an observation to its "
            "assigned fault code or manual chunk."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help=(
            "Path to combined eval dataset JSON (array of case objects). "
            "Each case must have: id, origin, observation, ground_truth_fault_code, "
            "ground_truth_chunk_id, manual_source, section_system, difficulty_tier."
        ),
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        required=True,
        help=(
            "Path to chunks JSON file: {chunk_id: chunk_text, ...}. "
            "Used to look up chunk text for prose cases. "
            "Generate from DB: SELECT id, text FROM document_chunk_multimodal."
        ),
    )
    parser.add_argument(
        "--project",
        required=True,
        help="GCP project ID for Vertex AI.",
    )
    parser.add_argument(
        "--location",
        default="global",
        help="Vertex AI location (default: global).",
    )
    parser.add_argument(
        "--primary-model",
        default=MODEL_PRIMARY_DEFAULT,
        help=f"Primary Vertex AI model ID (default: {MODEL_PRIMARY_DEFAULT}).",
    )
    parser.add_argument(
        "--secondary-model",
        default=MODEL_SECONDARY_DEFAULT,
        help=f"Secondary Vertex AI model ID (default: {MODEL_SECONDARY_DEFAULT}).",
    )
    parser.add_argument(
        "--rate-limit-delay",
        type=float,
        default=None,
        help=(
            "Override seconds between API calls. "
            f"Default: {GEMINI_DELAY_DEFAULT}s primary, "
            f"{DEEPSEEK_DELAY_DEFAULT}s secondary."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("case_level_results.json"),
        help="Output JSON path for full results (default: case_level_results.json).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help=(
            "Path to a prior checkpoint or results JSON to resume from. "
            "Cases already present in that file will be skipped."
        ),
    )
    args = parser.parse_args()

    gemini_delay = args.rate_limit_delay if args.rate_limit_delay is not None else GEMINI_DELAY_DEFAULT
    deepseek_delay = (
        args.rate_limit_delay + 1.0
        if args.rate_limit_delay is not None
        else DEEPSEEK_DELAY_DEFAULT
    )

    output_results = args.output
    output_manifest = args.output.parent / (args.output.stem + "_manifest.json")
    checkpoint_path = args.output.parent / (args.output.stem + "_checkpoint.json")

    # Load dataset
    with open(args.dataset) as f:
        all_cases: list[dict[str, Any]] = json.load(f)

    # Normalise origin field (default to "table" if absent)
    for case in all_cases:
        case.setdefault("origin", "table")

    print(f"Total cases in dataset: {len(all_cases)}")

    # Load chunk map (file-based replacement for the DB query in original code)
    print(f"Loading chunk texts from {args.chunks}...")
    with open(args.chunks) as f:
        chunk_map: dict[str, str] = json.load(f)
    print(f"  {len(chunk_map)} chunks loaded.")

    _attach_chunk_texts(all_cases, chunk_map)

    missing_prose = [
        c["id"]
        for c in all_cases
        if c["origin"] == "prose" and not c.get("_chunk_text")
    ]
    print(f"Prose cases with missing chunk text: {len(missing_prose)}")

    # Handle resume
    start_index = 0
    existing_results: list[dict[str, Any]] = []

    if args.resume:
        if not args.resume.exists():
            print(f"ERROR: Resume file not found: {args.resume}")
            return
        with open(args.resume) as f:
            resume_data = json.load(f)
        # Support both checkpoint format {"checkpoint_at": N, "results": [...]}
        # and full results format {"results": [...]}
        existing_results = resume_data.get("results", [])
        start_index = resume_data.get("checkpoint_at", len(existing_results))
        print(
            f"Resuming from case {start_index + 1} "
            f"({len(existing_results)} already done)"
        )

    client = _build_client(args.project, args.location)
    primary_model = args.primary_model
    secondary_model = args.secondary_model

    print(f"\nPrimary:   {primary_model}  (delay={gemini_delay}s)")
    print(f"Secondary: {secondary_model}  (delay={deepseek_delay}s)")
    print("-" * 62)

    results = run_verification(
        client=client,
        all_cases=all_cases,
        primary_model=primary_model,
        secondary_model=secondary_model,
        gemini_delay=gemini_delay,
        deepseek_delay=deepseek_delay,
        start_index=start_index,
        existing_results=existing_results,
        checkpoint_path=checkpoint_path,
    )

    # Analysis
    _analyze(results)

    # Build manifest
    manifest = _build_manifest(results)

    # Print summary
    _print_summary_report(
        results,
        manifest,
        primary_model,
        secondary_model,
        output_results,
        output_manifest,
    )

    # Save full results
    output_payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "primary_model": primary_model,
        "secondary_model": secondary_model,
        "results": results,
        "summary": {
            "total": len(results),
            "both_valid": sum(
                1
                for r in results
                if r["gemini"].get("verdict") == "VALID"
                and r["deepseek"].get("verdict") == "VALID"
            ),
            "both_invalid": sum(
                1
                for r in results
                if r["gemini"].get("verdict") == "INVALID"
                and r["deepseek"].get("verdict") == "INVALID"
            ),
            "disagree": sum(1 for r in results if r["agreement"] == "DISAGREE"),
            "partial": sum(1 for r in results if r["agreement"] == "PARTIAL"),
        },
    }
    with open(output_results, "w") as f:
        json.dump(output_payload, f, indent=2)
    print(f"\nResults saved to: {output_results}")

    with open(output_manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest saved to: {output_manifest}")
    print(f"  Total flagged: {len(manifest)}")
    priority_counts = Counter(m["priority"] for m in manifest)
    for k in ["critical", "high", "medium"]:
        print(f"  {k}: {priority_counts.get(k, 0)}")


if __name__ == "__main__":
    main()
