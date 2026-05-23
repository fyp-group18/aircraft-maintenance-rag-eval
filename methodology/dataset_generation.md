# Dataset Generation Methodology

## Overview

Three evaluation datasets were constructed to benchmark a Human-in-the-Loop
Diagnostic Support System (HITL-DSS) that uses retrieval-augmented generation
over aircraft maintenance manuals.

| Dataset | Cases | Origin | Ground Truth Type |
|---|---|---|---|
| Table | 150 | Troubleshooting table rows | `ground_truth_fault_code` (verbatim table entry) + `ground_truth_chunk_ids` |
| Prose | 150 | Prose manual sections | `ground_truth_chunk_id` (DB chunk UUID) + `ground_truth_chunk_ids` |
| Image | 45 | Figure-dependent content | `ground_truth_fault_code` + `figure_reference` |

Source manuals:
- **SC10000AMM Rev J** — Aeropools WT9 Dynamic (LSA)
- **AS-AMM-01-000 I1 R1** — CubCrafters CC11-100 Sport Cub (LSA)

## Step 1 — Phase 1 Manual Inventory (Label Set Construction)

**Purpose:** Extract the complete label set of fault codes from both manuals.

The inventory serves as the LABEL SET — every generated observation must map
to an entry in this inventory. No fault code outside the inventory may appear
in any dataset.

**Process:**
1. Each manual's troubleshooting tables were systematically extracted
2. Every PROBLEM column entry was captured as a fault code
3. Each entry recorded: fault code (verbatim text), manual source,
   section/system, probable causes summary, remedy summary, page reference

**Key constraint:** These LSA manuals do NOT use alphanumeric fault coding
systems (no ATA, MSG-3, or iSpec 2200 codes). The troubleshooting tables use
plain English sentences as fault identifiers (e.g., "Engine does not start",
"Tail Wheel Shimmies", "Card sticks"). Grammatical errors in fault labels
are preserved from the original manual (e.g., "Stall warning does comes on
at a speed less than 6 mph above the stall").

**Result:** 126 unique fault codes across both manuals
(see `datasets/fault_code_inventory.json`).

## Step 2 — Table-Origin Dataset (150 Cases)

**Generator model:** gemini-2.5-flash

For each fault code in the inventory, synthetic technician observations were
generated — natural-language descriptions of symptoms as a field technician
would describe them, NOT copy-pasted manual text.

**Observation realism rules:**
- Written as a field technician would speak or type: terse, sometimes
  grammatically rough, field slang permitted
- Varied detail level: one sentence to 2-3 sentences with context
- Sensory descriptions: sounds, smells, visual cues
- Some observations include irrelevant details (red herrings)
- Never verbatim copy of manual symptom descriptions
- 4-gram circularity check: no 4-word phrase from the observation may appear
  in the source manual passage (prevents trivial retrieval)

**Difficulty tier assignment:**
- Easy (N=39, 26%): observation closely mirrors manual phrasing
- Medium (N=73, 49%): observation paraphrases or describes consequences
- Hard (N=38, 25%): downstream effects, combined symptoms, colloquial language

**Observation types:**
- `symptom_report` (N=43): describing what the aircraft does
- `operational_anomaly` (N=42): describing abnormal behavior during operation
- `part_replacement` (N=45): describing findings during/after maintenance
- `inspection_finding` (N=20): describing visual/physical inspection results

**Manual distribution:** SC10000AMM: 71, AS-AMM-01-000: 79

**Ground truth fields:**
- `ground_truth_fault_code`: verbatim from manual troubleshooting table
  PROBLEM column
- `ground_truth_chunk_ids`: list of ALL chunk UUIDs containing the fault
  code text, backfilled by querying the chunks database:
  ```sql
  SELECT id FROM chunks
  WHERE document_id = <manual_doc_id>
  AND content ILIKE '%<fault_code_text>%'
  ```
  This resolved a scoring artifact where selecting a single arbitrary UUID
  produced misleading strict-match retrieval scores (54.7% → 90.0% after
  multi-chunk correction).

## Step 3 — Prose-Origin Dataset (150 Cases)

**Sampler:** `prose_sampler.py` — selects qualifying prose chunks from the
chunks database using relevance keyword filtering and manual-stratified
sampling. Excludes table-origin chunks.

**Generator model:** gemini-2.5-flash
**Temperature:** 0.7, thinking_budget: 1024

**Process:**
1. Sample 150 prose chunks (75 per manual) from the DB, excluding chunks
   that are part of troubleshooting tables
2. For each chunk, gemini-2.5-flash generates a technician observation that
   would lead a diagnostic retrieval system to retrieve that specific chunk
3. Ground truth is the chunk UUID (`ground_truth_chunk_id`) — the prose
   dataset tests retrieval of specific manual passages, not fault code matching
4. `ground_truth_fault_code` was backfilled WHERE a clear mapping exists to
   an inventory entry. Cases with no clear fault code mapping have
   `ground_truth_fault_code: "NONE"`.

**4-gram circularity guard:** The generator prompt explicitly prohibits
copying any phrase of 4+ consecutive words from the source passage. The
`check_circularity()` function validates this post-generation. Observations
failing the check are regenerated (up to 2 retries).

**Expansion from 50 → 150:**
The initial 50 cases were expanded to 150 using the same sampler with
different random seeds (43, 44). Chunk deduplication ensured no overlap
with existing cases. IDs are continuous: EVAL-PROSE-001 through EVAL-PROSE-150.

**Difficulty distribution:** Easy=45, Medium=60, Hard=45
**Observation types:** symptom_report=40, inspection_finding=40,
operational_anomaly=35, part_replacement=35
**Manual distribution:** SC10000AMM: 75, AS-AMM-01-000: 75 (exactly balanced)

## Step 4 — Image-Understanding Dataset (45 Cases)

**Generator model:** gemini-2.5-flash
**Purpose:** Test retrieval on observations where correct diagnosis requires
understanding a figure/diagram that exists only as an image in the manual.

**Process:**
1. Identified manual sections containing figures with diagnostic significance
2. For each, generated observations where the fault code or diagnostic path
   depends on figure content (exploded views, schematics, dimensional
   drawings, signal path diagrams, procedure illustrations)
3. Classified image dependency type per case

**Image dependency types:**
- `signal_path_tracing` (N=8): following electrical/fluid paths through schematics
- `spatial_location` (N=10): identifying component positions from diagrams
- `part_identification` (N=7): identifying components from exploded views
- `assembly_sequence` (N=7): understanding assembly/disassembly order
- `measurement_verification` (N=5): reading dimensional specifications from drawings
- `connection_identification` (N=6): identifying wiring/plumbing connections
- `visual_inspection_criteria` (N=2): matching visual defect patterns to figures

**Difficulty distribution:** Easy=13, Medium=20, Hard=12
**Manual distribution:** SC10000AMM: 18 (40%), AS-AMM-01-000: 27 (60%)

## Step 5 — Cross-Model Verification

**Purpose:** Validate that every fault code in the dataset actually exists in
the source manuals and that every observation maps to its assigned ground truth.

### Level 1 — Fault Code Existence (114 codes verified in initial run)

**Models:** gemini-3-flash-preview (primary) + deepseek-ai/deepseek-v3.2-maas
(secondary, via Vertex AI Model Garden)

**What was verified:** Whether each fault code string exists verbatim in
the cited manual's troubleshooting table.

**Critical domain framing:** Both verifier models initially rejected valid
fault codes because they expected alphanumeric MSG-3/ATA iSpec 2200 format.
The verifier prompt was updated with explicit LSA domain context
(see `methodology/prompts/verifier_prompt.txt`).

A retrieval-confirmation step was added: if the fault code substring exists
in the indexed manual chunks in the database, the code is automatically
marked as `retrieval_confirmed` without needing LLM verification.

**Results (combined run, with retrieval confirmation):**

| Category | Count | % |
|---|---|---|
| Retrieval confirmed (DB substring match) | 111 | 97.4% |
| Disagree (models conflict) | 1 | 0.9% |
| Partial (one model errored) | 1 | 0.9% |
| Agree invalid | 1 | 0.9% |

The 3 non-confirmed cases were manually reviewed and all resolved as valid
(see `verification/adjudication_log.md`).

**Earlier run (before domain-grounded prompt fix):**
113 codes verified with: agree_valid=31, agree_invalid=7, disagree=40,
partial=35. The high disagreement rate was caused by both models expecting
alphanumeric codes and rejecting valid English-sentence fault identifiers.

### Level 2 — Case-Level Mapping (N=300)

**Models:** gemini-2.5-pro (primary) + deepseek-ai/deepseek-v3.2-maas (secondary)

**What was verified:** Whether each observation correctly maps to its assigned
ground truth (fault code for table cases, chunk for prose cases).

**Process:** Each case was evaluated with: observation text, ground truth,
AND the actual ground truth chunk content from the database. Two prompt
templates were used depending on case origin:
- Table cases: "Does this observation plausibly describe this fault?"
- Prose cases: "Should a retrieval system return this passage for this observation?"

**Results:**

| Agreement | Count |
|---|---|
| AGREE (both validate) | 275 |
| DISAGREE (at least one rejects) | 25 |

Of the 25 DISAGREE cases:
- 15 were "critical" (both models reject) → all corrected
- 10 were "high" priority (models disagree) → individually adjudicated

See `verification/adjudication_log.md` for the full adjudication record.

### Level 3 — Prose Ground Truth Audit (150 prose cases)

**Model:** gemini-2.5-flash (independent pass)

**What was verified:** Quality of the 150 prose case ground truth mappings
across five checks: rationale content verification, observation-to-section
alignment, tense and intent match, manual content accuracy, aircraft type
consistency.

**Results:**

| Verdict | Count | % |
|---|---|---|
| VALID | 108 | 72.0% |
| DEFECTIVE | 32 | 21.3% |
| AMBIGUOUS | 10 | 6.7% |

**Defect patterns found and corrected:**
- FABRICATED_CONTENT: Rationale quotes terms literally absent from the observation
- CHUNK_IRRELEVANT: GT chunk is topically unrelated to observation
- TENSE_MISMATCH: Observation describes completed repair; GT expects diagnostic context
- SYSTEM_MISMATCH: Observation about one system mapped to a different system's passage

All 32 DEFECTIVE cases were corrected before final scoring.

## Verification Architecture Summary

```
gemini-2.5-flash (generator)
    ↓ generates
Synthetic Evaluation Dataset (300 + 45 cases)
    ↓ verified by
┌─────────────────────────────────────────────────────────┐
│ Level 1: Fault Code Existence                           │
│   gemini-3-flash-preview + deepseek-v3.2-maas           │
│   114 codes verified in initial run, 0 fabricated        │
├─────────────────────────────────────────────────────────┤
│ Level 2: Case-Level Mapping                             │
│   gemini-2.5-pro + deepseek-v3.2-maas                   │
│   300 cases → 275 AGREE, 25 DISAGREE (adjudicated)      │
├─────────────────────────────────────────────────────────┤
│ Level 3: Prose Ground Truth Audit                       │
│   gemini-2.5-flash (independent pass)                   │
│   150 cases → 32 DEFECTIVE corrected                    │
├─────────────────────────────────────────────────────────┤
│ Level 4: Manual Human Adjudication                      │
│   15 critical + 10 high-priority cases reviewed         │
│   All resolved with documented reasoning                │
└─────────────────────────────────────────────────────────┘
```

## Note on Chunk UUIDs

The `ground_truth_chunk_ids` and `ground_truth_chunk_id` fields contain
PostgreSQL UUIDs specific to our database instance. These are meaningful
only for reproduction against the same chunked database. For external use,
the n-gram text overlap scoring method in `scoring/retrieval_scorer.py`
is the recommended approach — it compares the text content of retrieved
chunks against the ground truth chunk text, independent of chunk IDs.
