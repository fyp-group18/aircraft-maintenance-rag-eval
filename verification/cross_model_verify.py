"""
Standalone fault code existence verifier.

Originally part of the HITL-DSS evaluation pipeline. Adapted for the
reproducibility package.

This script verifies that each ground_truth_fault_code in a synthetic eval
dataset actually exists as a legitimate troubleshooting PROBLEM entry in the
source aircraft maintenance manual.

Two independent LLMs are called via Vertex AI to cross-check each code.
Agreement between models on label existence catches fabricated codes without
requiring domain expertise.

NOTE — removed dependencies from the original HITL-DSS pipeline:

  core.config.genai_client
    The original used a pre-configured singleton Vertex AI client.
    Here we construct google.genai.Client from CLI args (--project, --location).

  core.crud.multimodal_semantic_search + modules.embeddings.embed
    The original performed a Tier-1 deterministic retrieval check: it embedded
    the fault code text with the project's pgvector embedding model, then ran a
    cosine-similarity search against the indexed manual chunks. If the fault
    code string appeared as a substring in any of the top-10 retrieved chunks,
    verification was short-circuited as "retrieval_confirmed" without calling
    an LLM. This check is omitted here because the vector index is not part of
    the reproducibility package. All codes therefore flow through the LLM path
    (Tier-2). The agreement field will never be "retrieval_confirmed" when
    running this standalone script.

Usage:
    # Primary model only
    python cross_model_verify.py \\
        --dataset eval_dataset.json \\
        --project my-gcp-project \\
        --output results.json

    # Cross-model verification (primary + secondary)
    python cross_model_verify.py \\
        --dataset eval_dataset.json \\
        --project my-gcp-project \\
        --cross-verify \\
        --primary-model gemini-3-flash-preview \\
        --secondary-model deepseek-ai/deepseek-v3.2-maas \\
        --output results.json

    # Resume / re-check partial cases from a prior run
    python cross_model_verify.py \\
        --recheck results.json \\
        --project my-gcp-project \\
        --cross-verify

Checkpoint / resume:
    Pass --recheck <previous_results.json> to re-run only "partial" cases
    (cases where one model errored). The merged output overwrites --output.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import google.genai as genai
from google.genai import types


# ---------------------------------------------------------------------------
# Default model registry — both served via Vertex AI
# ---------------------------------------------------------------------------

MODEL_PRIMARY_DEFAULT = "gemini-3-flash-preview"
MODEL_SECONDARY_DEFAULT = "deepseek-ai/deepseek-v3.2-maas"  # Vertex AI Model Garden


# ---------------------------------------------------------------------------
# Domain-grounded LSA system prompt
# ---------------------------------------------------------------------------

_SYSTEM_CONTEXT = """You are verifying a synthetic evaluation dataset for an aircraft maintenance diagnostic system.

Your task is to determine whether the provided "ground_truth_fault_code" is a legitimate troubleshooting PROBLEM entry from the cited aircraft maintenance manual.

CRITICAL CONTEXT

The source manuals are for Light Sport Aircraft (LSA):

* CubCrafters CC11-100 → SC10000AMM
* Aeropools WT9 Dynamic → AS-AMM-01-000

These manuals do NOT use:

* ATA fault codes
* MSG-3 codes
* alphanumeric troubleshooting identifiers
* iSpec 2200 fault identifiers

The troubleshooting tables use plain English sentences as fault identifiers.

Examples of valid fault identifiers:

* "Engine does not start"
* "Tail Wheel Shimmies"
* "Landing Gear Sags"
* "Card sticks"
* "Piston Does Not Retract"
* "Flaps do not move in unison"

These sentences ARE the fault codes.

PRIMARY TASK

Determine whether the provided ground_truth_fault_code exists as a troubleshooting PROBLEM entry in the cited manual excerpt.

The evaluation priority is:

1. Explicit manual evidence
2. Near-verbatim semantic equivalence
3. Diagnostic reasoning/inference

Direct manual evidence always overrides inference.

IMPORTANT RULES

1. AUTHORITATIVE MANUAL RULE

If a manual excerpt is explicitly provided in the input and the ground_truth_fault_code appears verbatim in that excerpt, it MUST be treated as VALID.

The provided manual excerpt overrides:

* prior assumptions
* aircraft knowledge
* ATA conventions
* expected terminology style
* external aviation knowledge

Never reject an explicit manual entry because it:

* sounds informal
* sounds too technical
* is short
* contains grammatical issues
* seems unusual
* conflicts with aircraft expectations

2. DIRECT MATCH PRIORITY RULE

If a symptom phrase appears verbatim or near-verbatim in the troubleshooting table, it must be matched directly BEFORE using broader abstract categories or inferred semantic groupings.

Do NOT replace explicit manual entries with generalized categories.

Examples of incorrect abstraction:

* replacing "Starter turns engine slowly when hot"
  with "Starter rotates slowly"
* replacing "Tail Wheel does not Swivel"
  with "Steering issue"
* replacing "Flaps do not move in unison"
  with "Flap asymmetry"

3. NO LEXICAL MISMATCH HALLUCINATION

Do NOT invalidate a fault code merely because:

* synonyms exist
* wording differs from expected phrasing
* the phrase sounds uncommon
* the wording is highly specific

Avoid false negatives caused by over-generalization or lexical mismatch.

4. DO NOT INVENT DIFFERENT MANUAL CONTENT

Do NOT claim the manual uses alternative wording unless the provided excerpt explicitly shows different wording.

Do NOT fabricate substitute entries.

If the exact phrase appears in the excerpt, treat it as authoritative.

5. NO AIRCRAFT CONFIGURATION OVERRIDES

Do NOT invalidate entries using assumptions such as:

* "WT9 uses a nose wheel"
* "fixed gear aircraft cannot have this problem"
* "LSA manuals would not phrase it this way"

The provided manual evidence always takes precedence over external aircraft assumptions.

6. CONTENT OVER STYLE

Evaluate whether the fault code exists in the troubleshooting table, NOT whether the wording sounds natural, standardized, simplified, ATA-compliant, or technically elegant.

Do NOT perform style critique.

7. OBSERVATION MAPPING RULE

The observation may contain:

* pilot language
* mechanic descriptions
* inferred symptoms
* post-maintenance findings
* operational anomalies

The observation does NOT need to match the manual wording verbatim.

The task is to determine whether the ground_truth_fault_code is a valid troubleshooting entry supported by the cited manual.

8. STRUCTURE-AWARE EVALUATION

Understand the hierarchy of troubleshooting tables:

* PROBLEM = fault identifier
* PROBABLE CAUSE = possible underlying causes
* REMEDY = corrective action

Do NOT confuse:

* causes with fault codes
* remedies with fault codes
* abstract system categories with troubleshooting entries

Example:

* "Low Voltage" may be the PROBLEM
* "Bad regulator" is a PROBABLE CAUSE
* "Replace regulator" is a REMEDY

9. DIAGNOSTIC REASONING CONSTRAINT

Diagnostic reasoning and inference are allowed ONLY when:

* the manual excerpt is incomplete
* no explicit entry is available
* multiple entries plausibly match

Inference must NEVER override an explicit troubleshooting entry.

10. OVER-VERBATIM BIAS PREVENTION

Do NOT reject semantically equivalent entries solely because punctuation, capitalization, article usage, or minor wording differs.

Minor variations should still be treated as plausible matches when clearly referring to the same troubleshooting entry.

OUTPUT LABELS

Return ONLY ONE of the following:

* VALID
  The ground_truth_fault_code appears verbatim or near-verbatim in the cited troubleshooting table.

* INVALID
  The ground_truth_fault_code does not appear and is not semantically supported by the cited manual excerpt.

* AMBIGUOUS
  Multiple troubleshooting entries could reasonably match the observation.

When INVALID or AMBIGUOUS, briefly explain why.

IMPORTANT EVALUATION PRINCIPLES

* Prefer direct manual grounding over inference.
* Verbatim manual matches should receive highest confidence.
* Do not speculate about alternative manuals unless explicitly provided.
* Do not substitute generalized terminology for explicit troubleshooting entries.
* Avoid lexical mismatch hallucinations and false-negative retrieval behavior.
* Do not override explicit manual evidence with external aviation knowledge.
"""


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def _build_verification_prompt(
    fault_code: str,
    manual_source: str,
    page_reference: str,
    section_system: str,
) -> str:
    return f"""{_SYSTEM_CONTEXT}

Case to verify:
- Fault code: "{fault_code}"
- Manual source: "{manual_source}"
- Section/System: "{section_system}"
- Page reference: "{page_reference}"

Respond ONLY with this JSON (no markdown, no backticks):
{{"exists_plausible": true/false, "confidence": "high"/"medium"/"low", "reasoning": "brief explanation", "red_flags": []}}"""


def _build_unconfirmed_prompt(
    fault_code: str,
    manual_source: str,
    page_reference: str,
    section_system: str,
) -> str:
    return f"""{_SYSTEM_CONTEXT}

ADDITIONAL NOTE: This fault code was NOT found in the indexed manual content via retrieval search. This may be due to:
1. SYNONYM/PARAPHRASE: The code is a valid fault but worded differently than how it appears in the manual.
2. EXTRACTION GAP: The code may exist in a table or section that was not properly indexed (common with PDF table extraction).
3. FABRICATION: The code appears to be fabricated.

If you believe this is a synonym/paraphrase, suggest the correct wording in "suggested_correction".

Case to verify:
- Fault code: "{fault_code}"
- Manual source: "{manual_source}"
- Section/System: "{section_system}"
- Page reference: "{page_reference}"

Respond ONLY with this JSON (no markdown, no backticks):
{{"exists_plausible": true/false, "confidence": "high"/"medium"/"low", "reasoning": "brief explanation", "red_flags": [], "suggested_correction": null}}"""


# ---------------------------------------------------------------------------
# JSON response parser
# ---------------------------------------------------------------------------


def _parse_json_response(raw: str) -> dict[str, Any]:
    """Parse JSON from a model response, handling markdown fences and trailing text."""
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
    # Fallback: extract first balanced JSON object via brace matching
    start = text.find("{")
    if start == -1:
        raise json.JSONDecodeError("No JSON object found", text, 0)
    depth, end = 0, start
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    return json.loads(text[start:end])


# ---------------------------------------------------------------------------
# Vertex AI model call
# ---------------------------------------------------------------------------


def verify_with_model(
    client: genai.Client,
    fault_code: str,
    manual_source: str,
    page_reference: str,
    section_system: str,
    model_id: str,
) -> dict[str, Any]:
    """Ask a Vertex AI model whether a fault code is plausible.

    Because the standalone script has no access to the pgvector index, all
    codes use the unconfirmed prompt (Tier-2 LLM path). The original Tier-1
    deterministic retrieval check required the HITL-DSS database and embedding
    model, which are not shipped with the reproducibility package.
    """
    prompt = _build_unconfirmed_prompt(
        fault_code,
        manual_source,
        page_reference,
        section_system,
    )
    raw_text = ""
    try:
        response = client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=2048,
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
                    "exists_plausible": None,
                    "confidence": "error",
                    "reasoning": f"Model returned empty response (finish_reason={finish})",
                    "red_flags": [],
                }
        return _parse_json_response(raw_text)
    except json.JSONDecodeError:
        return {
            "exists_plausible": None,
            "confidence": "error",
            "reasoning": f"JSON parse failed: {raw_text[:200]}",
            "red_flags": [],
        }
    except Exception as exc:
        return {
            "exists_plausible": None,
            "confidence": "error",
            "reasoning": str(exc),
            "red_flags": [],
        }


# ---------------------------------------------------------------------------
# Verification dataclass
# ---------------------------------------------------------------------------


@dataclass
class VerificationResult:
    fault_code: str
    manual_source: str
    section_system: str
    page_reference: str
    primary: dict[str, Any]
    secondary: dict[str, Any] | None
    # "agree_valid" | "agree_invalid" | "disagree" | "partial" | "single_model"
    agreement: str


# ---------------------------------------------------------------------------
# Agreement determination
# ---------------------------------------------------------------------------


def _determine_agreement(
    primary_result: dict[str, Any],
    secondary_result: dict[str, Any] | None,
) -> str:
    p_valid = primary_result.get("exists_plausible")
    if secondary_result and secondary_result.get("confidence") != "skipped":
        s_valid = secondary_result.get("exists_plausible")
        if p_valid is None or s_valid is None:
            return "partial"
        if p_valid == s_valid:
            return "agree_valid" if p_valid else "agree_invalid"
        return "disagree"
    return "single_model"


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def _load_checkpoint(output_path: Path) -> dict[str, Any] | None:
    """Return checkpoint dict if output_path exists and has partial results."""
    if not output_path.exists():
        return None
    try:
        with open(output_path) as f:
            data = json.load(f)
        if "results" in data and isinstance(data["results"], list):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return None


def _save_results(
    output_path: Path,
    results: list[VerificationResult],
    primary_model: str,
    secondary_model: str | None,
    dataset_ref: str,
) -> None:
    models_used = [primary_model]
    if secondary_model:
        models_used.append(secondary_model)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_ref,
        "models_used": models_used,
        "results": [asdict(r) for r in results],
        "summary": {
            "total": len(results),
            "retrieval_confirmed": sum(
                1 for r in results if r.agreement == "retrieval_confirmed"
            ),
            "agree_valid": sum(1 for r in results if r.agreement == "agree_valid"),
            "agree_invalid": sum(1 for r in results if r.agreement == "agree_invalid"),
            "disagree": sum(1 for r in results if r.agreement == "disagree"),
            "flagged_codes": [
                r.fault_code
                for r in results
                if r.agreement in ("agree_invalid", "disagree")
            ],
        },
    }
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


# ---------------------------------------------------------------------------
# Core verification loop
# ---------------------------------------------------------------------------


def _verify_codes(
    client: genai.Client,
    unique_codes: dict[str, dict],
    primary_model: str,
    secondary_model: str | None,
    rate_limit_delay: float,
    already_verified: dict[str, VerificationResult],
    output_path: Path,
    dataset_ref: str,
) -> list[VerificationResult]:
    """Verify each fault code; skip codes already present in already_verified."""
    total = len(unique_codes)
    remaining = {k: v for k, v in unique_codes.items() if k not in already_verified}

    print(f"\nPrimary model:   {primary_model}")
    if secondary_model:
        print(f"Secondary model: {secondary_model}")
    print(f"\nTotal unique fault codes:  {total}")
    print(f"Already verified:          {len(already_verified)}")
    print(f"To verify this run:        {len(remaining)}")
    print("-" * 60)

    results: list[VerificationResult] = list(already_verified.values())

    for i, (code, meta) in enumerate(remaining.items(), 1):
        print(f"  [{i}/{len(remaining)}] {code[:60]}...", end=" ", flush=True)

        primary_result = verify_with_model(
            client=client,
            fault_code=code,
            manual_source=meta["manual_source"],
            page_reference=meta["page_reference"],
            section_system=meta["section_system"],
            model_id=primary_model,
        )
        time.sleep(rate_limit_delay)

        secondary_result: dict[str, Any] | None = None
        if secondary_model:
            secondary_result = verify_with_model(
                client=client,
                fault_code=code,
                manual_source=meta["manual_source"],
                page_reference=meta["page_reference"],
                section_system=meta["section_system"],
                model_id=secondary_model,
            )
            time.sleep(rate_limit_delay)

        agreement = _determine_agreement(primary_result, secondary_result)

        status = {
            "agree_valid": "OK",
            "agree_invalid": "FLAGGED",
            "disagree": "DISAGREE",
            "partial": "PARTIAL",
            "single_model": (
                "OK" if primary_result.get("exists_plausible") else "FLAGGED"
            ),
        }
        print(status.get(agreement, "?"))

        result = VerificationResult(
            fault_code=code,
            manual_source=meta["manual_source"],
            section_system=meta["section_system"],
            page_reference=meta["page_reference"],
            primary=primary_result,
            secondary=secondary_result,
            agreement=agreement,
        )
        results.append(result)

        # Checkpoint after every verified code so progress is never lost
        _save_results(output_path, results, primary_model, secondary_model, dataset_ref)

    return results


def verify_dataset(
    client: genai.Client,
    dataset_path: Path,
    primary_model: str,
    secondary_model: str | None,
    rate_limit_delay: float,
    output_path: Path,
) -> list[VerificationResult]:
    """Load dataset, deduplicate fault codes, and verify each one."""
    with open(dataset_path) as f:
        data = json.load(f)

    unique_codes: dict[str, dict] = {}
    for item in data:
        code = item["ground_truth_fault_code"]
        if code not in unique_codes:
            unique_codes[code] = {
                "manual_source": item.get("manual_source", ""),
                "section_system": item.get("section_system", ""),
                "page_reference": item.get("page_reference", ""),
            }
        for alt in item.get("ambiguous_alternatives", []):
            if alt not in unique_codes:
                unique_codes[alt] = {
                    "manual_source": item.get("manual_source", ""),
                    "section_system": item.get("section_system", ""),
                    "page_reference": "",
                }

    # Resume: load already-verified codes from an existing output file
    already_verified: dict[str, VerificationResult] = {}
    checkpoint = _load_checkpoint(output_path)
    if checkpoint:
        for r in checkpoint["results"]:
            already_verified[r["fault_code"]] = VerificationResult(
                **{k: r[k] for k in VerificationResult.__dataclass_fields__}
            )
        print(f"Checkpoint found: {len(already_verified)} codes already verified.")

    return _verify_codes(
        client=client,
        unique_codes=unique_codes,
        primary_model=primary_model,
        secondary_model=secondary_model,
        rate_limit_delay=rate_limit_delay,
        already_verified=already_verified,
        output_path=output_path,
        dataset_ref=str(dataset_path),
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def print_verification_report(
    results: list[VerificationResult],
    primary_model: str,
    secondary_model: str | None,
) -> None:
    n = len(results)
    if n == 0:
        print("No results to report.")
        return

    counts = {
        k: sum(1 for r in results if r.agreement == k)
        for k in (
            "retrieval_confirmed",
            "agree_valid",
            "agree_invalid",
            "disagree",
            "partial",
            "single_model",
        )
    }

    print("\n" + "=" * 60)
    print("  CROSS-MODEL VERIFICATION REPORT")
    print("=" * 60)
    print(f"\n  Primary:   {primary_model}")
    if secondary_model:
        print(f"  Secondary: {secondary_model}")
    print(f"\n  Total unique fault codes verified: {n}")
    print(
        f"  Both models agree valid:    {counts['agree_valid']:>4} ({counts['agree_valid'] / n:.1%})"
    )
    print(
        f"  Both models agree invalid:  {counts['agree_invalid']:>4} ({counts['agree_invalid'] / n:.1%})"
    )
    print(
        f"  Models disagree:            {counts['disagree']:>4} ({counts['disagree'] / n:.1%})"
    )
    print(
        f"  Partial (one model errored): {counts['partial']:>4} ({counts['partial'] / n:.1%})"
    )
    print(
        f"  Single model only:          {counts['single_model']:>4} ({counts['single_model'] / n:.1%})"
    )

    flagged = [r for r in results if r.agreement in ("agree_invalid", "disagree")]
    if flagged:
        print(f"\n  FLAGGED CODES ({len(flagged)}):")
        print("  " + "-" * 55)
        for r in flagged:
            print(f"  [{r.agreement.upper()}] {r.fault_code}")
            print(f"    Primary:   {r.primary.get('reasoning', 'N/A')[:80]}")
            if r.secondary:
                print(f"    Secondary: {r.secondary.get('reasoning', 'N/A')[:80]}")
            red_flags = r.primary.get("red_flags", [])
            if r.secondary:
                red_flags = red_flags + r.secondary.get("red_flags", [])
            if red_flags:
                print(f"    Red flags: {', '.join(red_flags)}")
    else:
        print("\n  No flagged codes. All labels appear plausible.")

    print("\n" + "=" * 60)


# ---------------------------------------------------------------------------
# Re-check mode (re-run partial/disagree cases from a prior results file)
# ---------------------------------------------------------------------------


def recheck_partial(
    client: genai.Client,
    recheck_path: Path,
    primary_model: str,
    secondary_model: str | None,
    rate_limit_delay: float,
    output_path: Path,
) -> list[VerificationResult]:
    """Re-verify only partial cases (one model errored) from a prior run."""
    with open(recheck_path) as f:
        prev = json.load(f)

    prev_results = prev["results"]
    to_recheck = [r for r in prev_results if r["agreement"] == "partial"]

    print(f"\nRe-checking {len(to_recheck)} partial cases from {recheck_path}")
    print(f"Primary model:   {primary_model}")
    if secondary_model:
        print(f"Secondary model: {secondary_model}")
    print("-" * 60)

    recheck_map: dict[str, VerificationResult] = {}

    for i, r in enumerate(to_recheck, 1):
        code = r["fault_code"]
        print(f"  [{i}/{len(to_recheck)}] {code[:60]}...", end=" ", flush=True)

        pri = r["primary"]
        sec = r.get("secondary")
        pri_errored = pri.get("exists_plausible") is None
        sec_errored = sec is None or sec.get("exists_plausible") is None

        if pri_errored:
            new_pri = verify_with_model(
                client=client,
                fault_code=code,
                manual_source=r["manual_source"],
                page_reference=r["page_reference"],
                section_system=r["section_system"],
                model_id=primary_model,
            )
            time.sleep(rate_limit_delay)
        else:
            new_pri = pri

        new_sec: dict[str, Any] | None = sec
        if sec_errored and secondary_model:
            new_sec = verify_with_model(
                client=client,
                fault_code=code,
                manual_source=r["manual_source"],
                page_reference=r["page_reference"],
                section_system=r["section_system"],
                model_id=secondary_model,
            )
            time.sleep(rate_limit_delay)

        agreement = _determine_agreement(new_pri, new_sec)

        status_map = {
            "agree_valid": "OK",
            "agree_invalid": "FLAGGED",
            "disagree": "DISAGREE",
            "partial": "PARTIAL",
            "single_model": "OK" if new_pri.get("exists_plausible") else "FLAGGED",
        }
        print(status_map.get(agreement, "?"))

        recheck_map[code] = VerificationResult(
            fault_code=code,
            manual_source=r["manual_source"],
            section_system=r["section_system"],
            page_reference=r["page_reference"],
            primary=new_pri,
            secondary=new_sec,
            agreement=agreement,
        )

    # Merge: replace rechecked entries, keep everything else unchanged
    merged: list[VerificationResult] = []
    for r in prev_results:
        if r["fault_code"] in recheck_map:
            merged.append(recheck_map[r["fault_code"]])
        else:
            merged.append(
                VerificationResult(
                    **{k: r[k] for k in VerificationResult.__dataclass_fields__}
                )
            )

    _save_results(output_path, merged, primary_model, secondary_model, str(recheck_path))
    return merged


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_client(project: str, location: str) -> genai.Client:
    return genai.Client(vertexai=True, project=project, location=location)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone fault code existence verifier. "
            "Verifies ground_truth_fault_code entries against LLM judgment "
            "using Vertex AI."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Path to eval_dataset.json. Required unless --recheck is used.",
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
        "--cross-verify",
        action="store_true",
        help="Enable cross-model verification with the secondary model.",
    )
    parser.add_argument(
        "--rate-limit-delay",
        type=float,
        default=1.5,
        help="Seconds between API calls (default: 1.5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("verification_results.json"),
        help="Output JSON path (default: verification_results.json).",
    )
    parser.add_argument(
        "--recheck",
        type=Path,
        help=(
            "Previous verification_results.json. "
            "Re-verify partial/error cases only and merge back."
        ),
    )
    args = parser.parse_args()

    if not args.recheck and not args.dataset:
        parser.error("--dataset is required unless --recheck is used.")

    client = _build_client(args.project, args.location)
    primary_model = args.primary_model
    secondary_model = args.secondary_model if args.cross_verify else None

    if args.recheck:
        results = recheck_partial(
            client=client,
            recheck_path=args.recheck,
            primary_model=primary_model,
            secondary_model=secondary_model,
            rate_limit_delay=args.rate_limit_delay,
            output_path=args.output,
        )
    else:
        results = verify_dataset(
            client=client,
            dataset_path=args.dataset,
            primary_model=primary_model,
            secondary_model=secondary_model,
            rate_limit_delay=args.rate_limit_delay,
            output_path=args.output,
        )

    print_verification_report(results, primary_model, secondary_model)
    print(f"\n  Results saved to: {args.output}\n")


if __name__ == "__main__":
    main()
