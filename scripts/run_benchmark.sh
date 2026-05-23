#!/bin/bash
set -euo pipefail

echo "HITL-DSS Evaluation Benchmark"
echo "============================="
echo ""

# Step 1: Validate datasets
echo "Step 1: Validating datasets..."
python3 scripts/validate_dataset.py
if [ $? -ne 0 ]; then
    echo "Dataset validation failed. Aborting."
    exit 1
fi

echo ""
echo "Step 2: Run your RAG pipeline"
echo "  Feed each case's 'observation' field to your system."
echo "  Collect per case:"
echo "    - retrieved_chunk_ids: list of chunk IDs your retriever returned"
echo "    - retrieved_chunk_text: concatenated text of retrieved chunks"
echo "    - generated_response: the full diagnostic response"
echo ""
echo "  Save results as JSON arrays with this schema per case:"
echo '  {'
echo '    "case_id": "EVAL-001",'
echo '    "retrieved_chunk_ids": ["uuid1", "uuid2", ...],'
echo '    "retrieved_chunk_text": "concatenated text of all retrieved chunks",'
echo '    "generated_response": "the full system response text"'
echo '  }'
echo ""
echo "  Save to:"
echo "    my_results/table_results.json   (150 cases)"
echo "    my_results/prose_results.json   (150 cases)"
echo "    my_results/image_results.json   (45 cases)"
echo ""
echo "Step 3: Score retrieval"
echo "  python3 scoring/retrieval_scorer.py \\"
echo "    --dataset datasets/eval_dataset.json \\"
echo "    --results my_results/table_results.json \\"
echo "    --output my_results/table_retrieval_scored.json"
echo ""
echo "  Repeat for prose and image datasets."
echo ""
echo "Step 4: Score generation quality (requires Vertex AI API access)"
echo "  python3 scoring/judge_scorer.py \\"
echo "    --results my_results/table_results.json \\"
echo "    --dataset datasets/eval_dataset.json \\"
echo "    --project YOUR_GCP_PROJECT \\"
echo "    --output my_results/table_judge_scored.json"
echo ""
echo "Step 5: Score safety coverage"
echo "  python3 scoring/safety_scorer.py \\"
echo "    --results my_results/table_results.json \\"
echo "    --output my_results/table_safety_scored.json"
echo ""
echo "Step 6: Compare against reference results in results/"
echo "  Reference reports: results/combined_300_report.md"
echo "                     results/unified_retrieval_report.md"
echo "                     results/image_45_report.md"
