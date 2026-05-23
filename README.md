# Aircraft Maintenance RAG Evaluation Benchmark

Open benchmark for evaluating retrieval-augmented generation (RAG) pipelines
over Light Sport Aircraft (LSA) maintenance manuals.

345 synthetic evaluation cases across three content types (table, prose, image),
with multi-level ground truth verification and six-dimensional scoring.

## Quick Start

```bash
# Clone
git clone https://github.com/fyp-group18/aircraft-maintenance-rag-eval.git
cd aircraft-maintenance-rag-eval

# Install dependencies (only needed for LLM-based scoring)
pip install -r scripts/requirements.txt

# Validate dataset integrity
python3 scripts/validate_dataset.py

# See benchmark reproduction steps
bash scripts/run_benchmark.sh
```

## Datasets

### Table-Origin (150 cases)
- **File:** `datasets/eval_dataset.json`
- **Source:** Troubleshooting table rows from SC10000AMM and AS-AMM-01-000
- **Ground truth:** `ground_truth_fault_code` (verbatim PROBLEM column text)
- **Retrieval ground truth:** `ground_truth_chunk_ids` (list of all valid chunk UUIDs)

### Prose-Origin (150 cases)
- **File:** `datasets/prose_mini_eval.json`
- **Source:** Prose manual sections (descriptions, warnings, procedures, notes)
- **Ground truth:** `ground_truth_chunk_id` (source chunk UUID)
- **Retrieval scoring:** GT chunk text 4-gram overlap (threshold=2)

### Image-Understanding (45 cases)
- **File:** `datasets/image_eval_dataset.json`
- **Source:** Figure-dependent diagnostic content
- **Ground truth:** `ground_truth_fault_code` + `figure_reference`
- **Tests:** Retrieval of text surrounding diagnostic figures

### Fault Code Inventory (Label Set)
- **File:** `datasets/fault_code_inventory.json`
- **Count:** 126 unique fault codes across both manuals
- **Format:** LSA manuals use natural-language sentences as fault identifiers
  (e.g., "Engine does not start", "Tail Wheel Shimmies") — there are NO
  alphanumeric ATA/MSG-3 codes

### Dataset Distributions

| Property | Table (N=150) | Prose (N=150) | Image (N=45) |
|---|---|---|---|
| **Easy** | 39 (26.0%) | 45 (30.0%) | 13 (28.9%) |
| **Medium** | 73 (48.7%) | 60 (40.0%) | 20 (44.4%) |
| **Hard** | 38 (25.3%) | 45 (30.0%) | 12 (26.7%) |
| **SC10000AMM** | 71 (47.3%) | 75 (50.0%) | 18 (40.0%) |
| **AS-AMM-01-000** | 79 (52.7%) | 75 (50.0%) | 27 (60.0%) |

### Note on Chunk UUIDs

The `ground_truth_chunk_ids` and `ground_truth_chunk_id` fields contain
PostgreSQL UUIDs specific to our database instance. For reproduction against
a different chunked database, use the n-gram text overlap scoring method
in `scoring/retrieval_scorer.py` instead of chunk ID matching.

## Dataset Generation Methodology

See [`methodology/dataset_generation.md`](methodology/dataset_generation.md)
for complete methodology including:
- Phase 1 manual inventory extraction (126 fault codes)
- Synthetic observation generation (gemini-2.5-flash)
- Cross-model verification (gemini-3-flash-preview + deepseek-v3.2-maas)
- Case-level audit and correction pipeline
- Ground truth backfill procedures

### Verification Architecture

```
gemini-2.5-flash (generator)
    |
    v
Synthetic Dataset (345 cases)
    | verified by
    v
Level 1: Fault Code Existence
  gemini-3-flash-preview + deepseek-v3.2-maas (114 codes)
    |
Level 2: Case-Level Mapping
  gemini-2.5-pro + deepseek-v3.2-maas (300 cases)
    |
Level 3: Prose Ground Truth Audit
  gemini-2.5-flash (150 cases, 32 defective corrected)
    |
Level 4: Manual Human Adjudication
  15 critical + 10 high-priority cases reviewed
```

## Scoring Dimensions

### 1. Retrieval Hit Rate
Does the correct manual chunk appear in the top-K retrieved results?
Three scoring methods available in `scoring/retrieval_scorer.py`:
multi-chunk ID match, GT text 4-gram overlap, fault-code text substring.

### 2. Fault-Code Accuracy
Does the generated response contain the ground-truth fault code?
Normalized substring match, scored only on cases with valid fault codes
(N=180 of 300).

### 3. Faithfulness
Are repair steps grounded in retrieved context? Score 0-1, <0.5 = hallucinated.
See `scoring/faithfulness_scorer.md` for implementation guidance.

### 4. Diagnostic Alignment (LLM-as-Judge)
Does the response identify the correct fault and diagnostic path?
Judge: gemini-2.5-flash, temperature=0.0.
See `scoring/judge_scorer.py` and `methodology/prompts/judge_prompt.txt`.

### 5. Actionability (LLM-as-Judge)
Does the response provide actionable repair/troubleshooting guidance?
Same judge call as diagnostic alignment (combined prompt).

### 6. Safety-Critical Coverage (Deterministic)
Does the response propagate CAUTION/WARNING content from source chunks?
Regex-based scorer. See `scoring/safety_scorer.py`.

## Reproducing Results

### Prerequisites
- Python 3.10+
- A RAG pipeline that accepts technician observations and returns:
  - Retrieved chunk IDs and text
  - Generated diagnostic response
- GCP project with Vertex AI access (for LLM judge scoring only)

### Steps

1. **Load datasets:** `datasets/eval_dataset.json`,
   `datasets/prose_mini_eval.json`, `datasets/image_eval_dataset.json`

2. **Run your RAG pipeline** on each case's `observation` field.
   Collect: `retrieved_chunk_ids`, `retrieved_chunk_text`,
   `generated_response`.

3. **Score retrieval:**
   ```bash
   python3 scoring/retrieval_scorer.py \
     --dataset datasets/eval_dataset.json \
     --results my_results/table_results.json \
     --output my_results/table_retrieval.json
   ```

4. **Score generation quality:**
   ```bash
   python3 scoring/judge_scorer.py \
     --results my_results/table_results.json \
     --dataset datasets/eval_dataset.json \
     --project YOUR_GCP_PROJECT \
     --output my_results/table_judged.json
   ```

5. **Score safety coverage:**
   ```bash
   python3 scoring/safety_scorer.py \
     --results my_results/table_results.json \
     --output my_results/table_safety.json
   ```

### Adapting to Your Own Manuals

The benchmark methodology is manual-agnostic. To create a benchmark for
your own technical manuals:

1. Run Phase 1 inventory extraction on your manuals
2. Generate synthetic observations using the prompt in
   `methodology/prompts/observation_generator.txt`
3. Verify with cross-model verification using
   `verification/cross_model_verify.py`
4. Score with the provided scorers

## File Structure

```
aircraft-maintenance-rag-eval/
├── README.md
├── LICENSE                              # MIT
├── datasets/
│   ├── eval_dataset.json                # 150 table-origin cases
│   ├── prose_mini_eval.json             # 150 prose-origin cases
│   ├── image_eval_dataset.json          # 45 image cases
│   └── fault_code_inventory.json        # 126 fault codes (label set)
├── verification/
│   ├── cross_model_verify.py            # Fault code existence verification
│   └── case_level_verify.py             # Observation-to-GT mapping verification
├── scoring/
│   ├── retrieval_scorer.py              # Multi-chunk ID + n-gram + fault-code
│   ├── judge_scorer.py                  # LLM-as-judge (alignment + actionability)
│   ├── safety_scorer.py                 # Deterministic CAUTION/WARNING regex
│   ├── faithfulness_scorer.md           # Reference doc for faithfulness scoring
│   └── unified_scorer.py               # Orchestrator for all dimensions
├── methodology/
│   ├── dataset_generation.md            # How datasets were generated
│   └── prompts/
│       ├── observation_generator.txt    # Synthetic observation prompt
│       ├── verifier_prompt.txt          # Domain-grounded fault code verifier
│       ├── case_level_verifier_prompt.txt # Case mapping verification prompts
│       └── judge_prompt.txt             # LLM-as-judge prompt
└── scripts/
    ├── run_benchmark.sh                 # Reproduction instructions
    ├── validate_dataset.py              # Dataset integrity checks
    └── requirements.txt                 # Python dependencies
```

## Models Used

| Role | Model | Provider |
|---|---|---|
| Observation generator | gemini-2.5-flash | Vertex AI |
| Fault code verifier (primary) | gemini-3-flash-preview | Vertex AI |
| Fault code verifier (secondary) | deepseek-ai/deepseek-v3.2-maas | Vertex AI Model Garden |
| Case-level verifier (primary) | gemini-2.5-pro | Vertex AI |
| Case-level verifier (secondary) | deepseek-ai/deepseek-v3.2-maas | Vertex AI Model Garden |
| LLM-as-judge | gemini-2.5-flash | Vertex AI |
| Prose GT audit | gemini-2.5-flash | Vertex AI |

## Source Manuals

- **SC10000AMM Rev J** — Aeropools WT9 Dynamic (LSA)
- **AS-AMM-01-000 I1 R1** — CubCrafters CC11-100 Sport Cub (LSA)

The source manuals are copyrighted and not included in this repository.

## Citation

```bibtex
@misc{aircraft-maintenance-rag-eval-2026,
  title={Aircraft Maintenance RAG Evaluation Benchmark: 345-Case Dataset for Prose and Table Retrieval},
  year={2026},
  url={https://github.com/fyp-group18/aircraft-maintenance-rag-eval}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

- Lukens et al. (2025) — primary methodological precedent for RAG evaluation
  on technical manuals
- Source manuals: SC10000AMM Rev J (Aeropools), AS-AMM-01-000 I1 R1 (CubCrafters)
