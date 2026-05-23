# Faithfulness Scoring — Reference Documentation

## Overview

Faithfulness measures whether the generated diagnostic response is grounded
in the retrieved context (i.e., the repair steps reference content from the
retrieved manual chunks, not hallucinated information).

The HITL-DSS system uses an **InlineEvaluator** that runs synchronously
before the response is shown to the user. This scorer is tightly integrated
with the LangGraph diagnostic pipeline and cannot be extracted as a
standalone script without the full HITL-DSS application stack.

## Architecture

The InlineEvaluator implements a dual-level faithfulness check:

### Whole-Plan Faithfulness
- Model: gemini-2.5-flash-lite (fast, inline gate)
- Prompt: RAGAS-inspired faithfulness prompt from `prompts/system_prompts.py`
- Input: full generated response + concatenated retrieved chunk texts
- Output: faithfulness score (0.0–1.0)
- Threshold: < 0.5 = hallucinated (red badge)

### Per-Step Faithfulness
- Model: gemini-2.5-flash-lite
- Input: each repair step individually + retrieved chunk texts
- Output per step: `faithful` (bool), `reason`, `source_chunk_ids`,
  `grounding_label` (verbatim/paraphrased/synthesized/ungrounded)
- Badge logic: >= 1 unfaithful step = yellow minimum; >= 30% unfaithful = red

## Scoring in the Benchmark

For the 300-case E2E evaluation, faithfulness scores were captured from the
InlineEvaluator during the LangGraph pipeline execution. The scores in
`results/e2e_results.json` and `results/multidimensional_results.json`
include the `faithfulness` field per case.

**Results (N=297 scored, 3 unscored):**
- Mean faithfulness: 0.991
- Hallucination rate (faithfulness < 0.5): 0.7% [0.2%, 2.4%]
- Badge distribution: green=278, yellow=15, red=4

## Reproducing Faithfulness Scores

To reproduce faithfulness scoring on your own RAG pipeline outputs:

1. **Use a RAGAS faithfulness prompt.** The core question is: "For each
   claim in the response, is it supported by the retrieved context?"

2. **Score per-step if your response has structured steps.** Individual
   step scoring catches localized hallucinations that whole-plan scoring
   may miss.

3. **Use temperature=0.0** for the judge model to maximize reproducibility.

4. **A simple alternative:** For a lightweight approximation, check whether
   key technical terms (component names, procedure numbers, torque values)
   in the response appear in the retrieved chunks. This won't catch
   semantic hallucination but catches fabricated specifics.

## Reference Implementation

The full implementation is in the HITL-DSS codebase:
- `modules/graph/eval_logic.py` — `evaluate_whole_plan_faithfulness()`,
  `evaluate_per_step_faithfulness()`
- `prompts/system_prompts.py` — `PROMPT_SYNC_FAITHFULNESS`,
  `PROMPT_SYNC_PER_STEP_FAITHFULNESS`
- `modules/graph/nodes.py` — `InlineEvaluator` node function
