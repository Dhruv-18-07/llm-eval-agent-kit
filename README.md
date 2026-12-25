# llm-eval-agent-kit

A compact, dependency-light Python toolkit for **LLM dataset quality control (QC)**, **RAG + tool-calling agent execution**, **automated evaluation with Cohen's kappa judge calibration**, and a **Flask REST API**. Everything runs locally with zero API keys via a deterministic offline provider, with drop-in support for OpenAI-compatible HTTP endpoints.

## Why This Exists

Production AI engineering teams need more than prompt scripts:
- **Evaluation Data QC**: Catch malformed JSONL lines, missing labels, near-duplicate prompt leakage, and class imbalance before a benchmark run starts.
- **Auditable Agent Harness**: Combine local lexical retrieval (Okapi BM25 or TF-IDF), sandboxed AST math calculation, structured key-value lookup, abstention on unanswerable queries, and step-by-step trace logging.
- **Calibrated Automated Grading**: Support exact, numeric, and rubric-based grading; measure Accuracy, Precision, Recall, F1, Cohen's kappa against human annotations, and mean/p95 latency; persist SHA-256 fingerprinted JSON run artifacts.
- **Service Interface**: Expose QC, agent querying, and batch evaluation through a validated Flask REST API.

## Architecture

```text
                       +------------------------------+
                       |  CLI (src/cli.py)            |
                       |  Flask API (src/api.py)      |
                       +--------------+---------------+
                                      |
          +---------------------------+---------------------------+
          |                           |                           |
          v                           v                           v
+--------------------+    +------------------------+    +----------------------+
| Dataset QC         |    | RAG + Tool Agent       |    | Evaluation Runner    |
| (src/qc.py)        |    | (src/agent.py)         |    | (src/evaluator.py)   |
|                    |    |                        |    |                      |
| - JSONL parser     |    | - BM25 / TF-IDF index  |    | - Exact / Numeric /  |
| - Missing labels   |    | - AST safe calculator  |    |   Rubric graders     |
| - Dedup prompts    |    | - KV policy lookup     |    | - Accuracy / F1      |
| - Class imbalance  |    | - Step trace logger    |    | - Cohen's kappa      |
+---------+----------+    +-----------+------------+    | - Mean / p95 latency |
          |                           |                 | - JSON run artifacts |
          |                           v                 +----------+-----------+
          |               +------------------------+               |
          |               | LLM Providers          |               |
          |               | (src/providers.py)     |               |
          |               | - OfflineProvider      |               |
          |               | - OpenAICompatibleHTTP |               |
          |               +------------------------+               |
          |                                                        |
          +------------------> runs/<run_id>.json <----------------+
```

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the end-to-end QC + evaluation demo

```bash
python -m src.cli
```

### 3. Run a single RAG or tool-calling agent query

```bash
python -m src.cli query "How does BM25 prevent long documents from dominating retrieval scores?"
python -m src.cli query "Calculate the F1 score: 2 * (0.85 * 0.80) / (0.85 + 0.80)"
python -m src.cli query "Look up eval_api_p95_sla_ms"
```

### 4. Run standalone dataset QC

```bash
python -m src.cli qc --dataset data/sample_eval.jsonl
```

### 5. Run the test suite

```bash
pytest -v
```

### 6. Start the Flask REST API

```bash
python -m src.cli serve --host 127.0.0.1 --port 5000
```

### Optional: Use an OpenAI-compatible endpoint

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4o-mini"
python -m src.cli --provider openai
```

## Sample CLI Output

> **Benchmark Data Disclosure**: `data/sample_eval.jsonl` and `data/kb_docs.json` are synthetic benchmark fixtures created for deterministic local verification, QC testing, and judge calibration demos rather than production user logs. In `data/sample_eval.jsonl`, `human_verdict` labels are strictly bound to fixed `candidate_response` entries (`cal_001` through `cal_012`) so Cohen's kappa always measures automated-judge vs. human agreement on identical responses.

Running `python -m src.cli` against `data/sample_eval.jsonl` (28 lines: 12 live agent cases + 12 fixed-candidate judge calibration cases + 4 intentional QC anomalies) and `data/kb_docs.json`:

```text
====================================================================
LLM Eval Agent Kit | Run ID: eval_20261225T205228Z_seed42_03b3dcad_52b38c29
====================================================================
Provider: offline (offline-deterministic-v1) | Retrieval: bm25 | Seed: 42
Dataset SHA-256: 03b3dcad9be4b7de...
KB SHA-256     : ecb7e3c85a9d69e6...

[1] Dataset Quality Control (QC)
  Lines: 28 | Valid: 24 | Invalid: 4 | QC Passed: False
  Label Distribution: {'rag_qa': 9, 'tool_lookup': 7, 'tool_math': 8} (imbalance ratio: 1.286)
  Flagged Anomalies : {'malformed_json': 1, 'missing_label': 1, 'duplicate_prompt': 1, 'invalid_value': 1}
    - Line 25 [duplicate_prompt]: Duplicate prompt detected (first seen at line 1).
    - Line 26 [missing_label]: Record is missing a non-empty 'label' field.
    - Line 27 [invalid_value]: Field 'id' must be a non-empty string, got int.
    - Line 28 [malformed_json]: Malformed JSON: Expecting ',' delimiter (column 73).

[2] Evaluation Metrics (Valid Records)
  Evaluated: 24 (live_agent=12, judge_calibration=12)
  Live Agent Pass : 83.33% (10/12)
  Judge vs Human (12 fixed candidates): Accuracy=0.9167 | Precision=0.8750 | Recall=1.0000 | F1=0.9333 | Cohen's kappa=0.8235
  Confusion Matrix: TP=7 FP=1 FN=0 TN=4
  Live Latency(ms): mean=0.079 | median=0.035 | p95=0.288 | max=0.406
  Retrieval Hit@k : 100.00%
  Tool Calls      : 5/7 succeeded (71.43%)

[3] Per-Label Breakdown
  - rag_qa       count=9   pass_rate= 88.89%  mean_live_latency=0.117 ms
  - tool_lookup  count=7   pass_rate= 71.43%  mean_live_latency=0.022 ms
  - tool_math    count=8   pass_rate= 62.50%  mean_live_latency=0.075 ms

Saved reproducible run artifact -> runs/eval_20261225T205228Z_seed42_03b3dcad_52b38c29.json
====================================================================
```

## REST API Examples

### Health check

```bash
curl -s http://127.0.0.1:5000/health
```

### Validate a JSONL payload (`/qc`)

```bash
curl -s -X POST http://127.0.0.1:5000/qc \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {"id": "1", "prompt": "How does BM25 work?", "expected_answer": "Length normalization", "label": "rag_qa"},
      {"id": "2", "prompt": "Missing label sample", "expected_answer": "42"}
    ]
  }'
```

### Query the RAG + tool-calling agent (`/agent/query`)

```bash
curl -s -X POST http://127.0.0.1:5000/agent/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Compute retention: (180 - 15) / 180 * 100", "top_k": 3}'
```

### Run batch evaluation (`/evaluate`)

```bash
curl -s -X POST http://127.0.0.1:5000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"use_sample": true, "seed": 42, "save_artifact": false}'
```

## Project Structure

```text
llm-eval-agent-kit/
|-- README.md
|-- ARCHITECTURE.md
|-- pyproject.toml
|-- requirements.txt
|-- data/
|   |-- kb_docs.json          # Synthetic knowledge base + operational lookup table
|   `-- sample_eval.jsonl     # Synthetic benchmark: 12 live + 12 calibration + 4 QC anomalies
|-- runs/                     # Reproducible JSON evaluation run artifacts
|-- src/
|   |-- __init__.py
|   |-- providers.py          # Offline deterministic + OpenAI-compatible HTTP provider
|   |-- qc.py                 # JSONL validator, dedup, missing labels, class imbalance
|   |-- agent.py              # BM25/TF-IDF retriever, AST calculator, kv_lookup, trace
|   |-- evaluator.py          # Graders, Accuracy/F1, Cohen's kappa, latency, artifacts
|   |-- api.py                # Flask REST API (/health, /qc, /agent/query, /evaluate)
|   `-- cli.py                # CLI entrypoint (run, qc, query, serve)
`-- tests/
    `-- test_pipeline.py      # End-to-end pytest suite
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for design tradeoffs, failure modes, reproducibility guarantees, and extension points.
