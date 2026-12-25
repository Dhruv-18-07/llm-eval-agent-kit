# Architecture and Design Notes

This document describes the design tradeoffs, failure modes, reproducibility controls, and extension points of `llm-eval-agent-kit`.

## 1. Module Responsibilities

| Module | Responsibility | External Dependencies |
| --- | --- | --- |
| `src/providers.py` | Uniform `BaseLLMProvider` interface, `OfflineProvider` (deterministic local synthesis), and `OpenAICompatibleProvider` (`urllib.request` HTTP client). | Standard library only |
| `src/qc.py` | Streaming JSONL validation, schema enforcement, normalized prompt deduplication, missing label detection, and class imbalance checks. | Standard library only |
| `src/agent.py` | Pure-Python Okapi BM25 / TF-IDF retrieval, AST-sandboxed calculator, structured `kv_lookup` tool registry, and per-step execution traces. | Standard library only |
| `src/evaluator.py` | Exact, numeric, and rubric grading; Accuracy/Precision/Recall/F1; Cohen's kappa; mean/p95 latency; SHA-256 fingerprinted JSON artifacts. | Standard library only |
| `src/api.py` | Stateless Flask REST API (`/health`, `/qc`, `/agent/query`, `/evaluate`) with strict request schema validation and structured JSON errors. | Flask |
| `src/cli.py` | Subcommand CLI (`run`, `qc`, `query`, `serve`) for local workflows and CI automation. | Standard library + Flask |

## 2. Key Design Tradeoffs

### Lexical Retrieval (BM25 / TF-IDF) vs. Dense Vector Databases
- **Choice**: Pure-Python Okapi BM25 (`k1=1.5, b=0.75`) with optional TF-IDF cosine scoring.
- **Why**: Zero model downloads, deterministic ranking across machines, sub-millisecond query latency, and strong precision on domain terminology (acronyms, metric keys, parameter names).
- **Tradeoff**: Lexical matching does not capture deep semantic paraphrases without overlapping tokens. When scaling to heterogeneous corpora, a hybrid BM25 + dense embedding retriever can replace `LocalRetriever.retrieve()` without modifying downstream agent or evaluator contracts.

### AST-Whitelisted Calculator vs. `eval()`
- **Choice**: Explicit `ast.parse(..., mode="eval")` walker permitting only numeric literals, safe arithmetic operators, and five whitelisted math functions (`abs`, `round`, `min`, `max`, `sqrt`).
- **Why**: Prevents arbitrary code execution (such as `__import__('os')`, attribute traversal, or memory-exhaustion exponents like `2 ** 10000`) when handling untrusted model or user input.
- **Tradeoff**: Does not support symbolic algebra or multi-statement scripts; those belong in an isolated container sandbox if needed.

### Deterministic Offline Provider vs. External LLM APIs
- **Choice**: `OfflineProvider` is the default backend, paired with `OpenAICompatibleProvider` using `urllib.request`.
- **Why**: Enables instant local runs, zero-cost CI regression tests, and reproducible debugging without secret keys or SDK bloat. Switching to a hosted or local OpenAI-compatible server (OpenAI, vLLM, LiteLLM, Ollama) requires only environment variables and `--provider openai`.
- **Tradeoff**: Offline synthesis is extractive (top-ranked sentences + tool output formatting) rather than generative, so subtle paraphrased reasoning requires an LLM backend.

### Hybrid Rubric Grading vs. Pure LLM-as-a-Judge
- **Choice**: Deterministic rubric criterion matching by default, blended 50/50 with JSON-constrained LLM judging when `OpenAICompatibleProvider` is active.
- **Why**: Pure LLM judges exhibit position bias, verbosity bias, and prompt sensitivity. Anchoring rubric evaluation in explicit required facts makes verdicts transparent, cheap, and auditable against human annotations via Cohen's kappa.

## 3. Failure Modes and Mitigations

| Failure Mode | How It Manifests | Mitigation in Kit |
| --- | --- | --- |
| Malformed, non-string IDs, or leaked JSONL benchmarks | Crashes mid-run (e.g., numeric `id: 123`), raises `AssertionError`/HTTP 500, or inflates accuracy via duplicate prompts. | `src/qc.py` parses line-by-line, enforces strict string types on `id`/`prompt`/`label` as structured `invalid_value` issues, normalizes whitespace/casing for deduplication, and filters clean records before evaluation. |
| Class imbalance distorting accuracy | High raw accuracy while failing minority task categories. | `src/qc.py` computes majority-to-minority class ratio and flags imbalance above threshold; `src/evaluator.py` reports per-label breakdown and Cohen's kappa. |
| Unbound human verdicts during model swaps | Comparing a newly generated live response against a stale `human_verdict` annotated on a different response corrupts Cohen's kappa. | `evaluate_records()` strictly restricts `judge_vs_human` metrics to records where `human_verdict` is bound to a fixed `candidate_response`, and tracks `unbound_human_verdicts_ignored`. |
| Cohen's kappa degenerate prevalence | `1 - p_e == 0` when both raters assign the exact same single label to every row. | `compute_cohens_kappa()` explicitly returns `None` (undefined) when `1 - p_e ~= 0`, avoiding misleading `1.0` scores or `ZeroDivisionError`. |
| Tool-call runtime failures | Division by zero, unknown lookup keys, or malformed tool args crashing the agent loop. | `ToolRegistry.execute()` captures exceptions into structured `{"status": "error", "error": ...}` trace entries so synthesis degrades gracefully. |
| Negated answers or stray numbers fooling graders | `"The SLA is not 250 ms"` or `"Using a 0.15 weight, final result is 0.42"` falsely pass naive substring/number checks. | `grade_exact()` and `grade_numeric()` inspect clause-local negation cues (`not`, `!=`, `incorrect`, etc.), strip echoed `(expression: ...)` metadata, extract primary answer cues, and reject ambiguous multi-number outputs. |
| Valid abstentions penalized as failures | Grounded RAG agents abstaining on unanswerable queries get scored `0.0` alongside hallucinations. | `grade_prediction()` checks `expect_abstention` / `"ABSTAIN"` markers, awarding `1.0` for valid abstention on unanswerable queries and `0.0` for hallucinations or unwarranted abstentions on answerable queries. |
| Invalid API client payloads | Unhandled `KeyError` or `TypeError` returning HTTP 500 HTML pages. | `src/api.py` validates every field type and bound (including rejecting booleans masquerading as ints) and returns structured JSON `400` errors. |

## 4. Reproducibility Guarantees

Every evaluation run produced by `src/evaluator.py` captures:
1. **Explicit RNG seed**: Stored in `config.seed` and applied via `random.seed(seed)` plus forwarded to OpenAI-compatible requests.
2. **Full content fingerprints**: Full SHA-256 hashes of both the evaluation dataset (`fingerprints.dataset_sha256`) and full knowledge base document contents plus lookup table (`fingerprints.kb_sha256`, via `compute_kb_fingerprint()` for in-memory/API runs and `compute_sha256_file()` for file runs), guaranteeing detection of silent data or KB text edits.
3. **Resolved execution config**: Provider name, concrete model identifier, retrieval mode (`bm25` or `tfidf`), `top_k`, and `pass_threshold`.
4. **Unique non-overwriting JSON run artifact**: Written to `runs/eval_<utc_timestamp>_seed<seed>_<short_hash>_<uuid8>.json` so back-to-back runs within the same second never overwrite earlier artifacts.

Two runs with the same dataset, KB, config, and `OfflineProvider` produce identical verdicts, scores, Cohen's kappa, and fingerprints while saving separate immutable artifacts.

## 5. Extensibility

### Adding a New Agent Tool
Register a `ToolSpec` on `agent.tool_registry`:

```python
from src.agent import ToolSpec

agent.tool_registry.register(
    ToolSpec(
        name="unit_converter",
        description="Convert latency between seconds and milliseconds.",
        handler=lambda args: {"ms": float(args["seconds"]) * 1000.0},
    )
)
```

### Adding a Custom LLM Provider
Subclass `BaseLLMProvider` in `src/providers.py`, implement `complete(...) -> ProviderResponse`, and wire it into `build_provider()`.

### Adding a Custom Grader
Add a grading function returning `GradeResult` in `src/evaluator.py`, add its mode name to `VALID_GRADING_MODES` in `src/qc.py`, and dispatch it inside `grade_prediction()`.

### Adding Judge Calibration Records
Include both `"candidate_response"` and `"human_verdict"` in any JSONL record. `evaluate_records()` automatically skips agent inference for that row (avoiding zero-latency dilution in live latency stats) and evaluates the automated judge strictly on the fixed response to compute valid Cohen's kappa agreement. Note that the bundled `data/sample_eval.jsonl` and `data/kb_docs.json` files are synthetic benchmark fixtures for local verification and tests.
