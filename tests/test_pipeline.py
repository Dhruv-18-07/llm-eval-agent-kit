"""Focused pytest suite covering QC, RAG + tool agent, metrics/kappa, artifacts, and Flask API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agent import KBDocument, LocalRetriever, RAGToolAgent, load_knowledge_base, safe_calculate
from src.api import create_app
from src.cli import main as cli_main
from src.evaluator import (
    EvalConfig,
    compute_classification_metrics,
    compute_cohens_kappa,
    compute_kb_fingerprint,
    compute_latency_stats,
    evaluate_in_memory,
    grade_exact,
    grade_numeric,
    grade_prediction,
    grade_rubric,
    run_evaluation_pipeline,
)
from src.providers import OpenAICompatibleProvider, ProviderError
from src.qc import run_qc_file, run_qc_lines, run_qc_records

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATASET = PROJECT_ROOT / "data" / "sample_eval.jsonl"
SAMPLE_KB = PROJECT_ROOT / "data" / "kb_docs.json"


# ---------------------------------------------------------------------------
# 1. Dataset QC Anomaly Detection
# ---------------------------------------------------------------------------


def test_qc_flags_malformed_missing_label_and_duplicate_prompt():
    lines = [
        json.dumps(
            {
                "id": "r1",
                "prompt": "How does BM25 normalize length?",
                "expected_answer": "Using parameter b.",
                "label": "rag_qa",
            }
        ),
        json.dumps(
            {
                "id": "r2",
                "prompt": "  how does bm25   normalize length? ",
                "expected_answer": "Duplicate prompt.",
                "label": "rag_qa",
            }
        ),
        json.dumps(
            {
                "id": "r3",
                "prompt": "Missing label example",
                "expected_answer": "42",
            }
        ),
        '{"id": "r4", "prompt": "unterminated json',
        json.dumps(["not", "a", "dict"]),
    ]

    report = run_qc_lines(lines)
    assert report.passed is False
    assert report.total_lines == 5
    assert report.valid_count == 1
    assert report.invalid_count == 4
    assert report.summary["malformed_json"] == 2
    assert report.summary["missing_label"] == 1
    assert report.summary["duplicate_prompt"] == 1


def test_qc_flags_class_imbalance_and_passes_balanced():
    imbalanced_records = [
        {"id": f"a{i}", "prompt": f"Query A {i}", "expected_answer": "yes", "label": "majority"}
        for i in range(7)
    ] + [
        {"id": "b1", "prompt": "Query B 1", "expected_answer": "no", "label": "minority"},
    ]
    imbalanced_report = run_qc_records(imbalanced_records, max_imbalance_ratio=3.0)
    assert imbalanced_report.passed is False
    assert imbalanced_report.imbalance_ratio == 7.0
    assert imbalanced_report.summary["class_imbalance"] == 1

    balanced_records = [
        {"id": "a1", "prompt": "Query A 1", "expected_answer": "yes", "label": "rag_qa"},
        {"id": "a2", "prompt": "Query A 2", "expected_answer": "yes", "label": "rag_qa"},
        {"id": "b1", "prompt": "Query B 1", "expected_answer": "no", "label": "tool_math"},
        {"id": "b2", "prompt": "Query B 2", "expected_answer": "no", "label": "tool_math"},
    ]
    balanced_report = run_qc_records(balanced_records, max_imbalance_ratio=3.0)
    assert balanced_report.passed is True
    assert balanced_report.imbalance_ratio == 1.0
    assert balanced_report.summary["class_imbalance"] == 0


def test_qc_flags_non_string_and_numeric_ids_without_crashing():
    bad_records = [
        {"id": 123, "prompt": "Numeric int ID", "expected_answer": "42", "label": "tool_math"},
        {"id": 4.5, "prompt": "Numeric float ID", "expected_answer": "42", "label": "tool_math"},
        {"id": True, "prompt": "Boolean ID", "expected_answer": "42", "label": "tool_math"},
        {"id": ["list_id"], "prompt": "List ID", "expected_answer": "42", "label": "tool_math"},
        {"id": "ok_1", "prompt": 999, "expected_answer": "42", "label": "tool_math"},
        {"id": "ok_2", "prompt": "Valid prompt", "expected_answer": "42", "label": 7},
    ]

    report = run_qc_records(bad_records)
    assert report.passed is False
    assert report.valid_count == 0
    assert report.invalid_count == 6
    assert report.summary["invalid_value"] == 6


def test_qc_on_bundled_sample_dataset():
    report = run_qc_file(SAMPLE_DATASET)
    assert report.total_lines == 28
    assert report.valid_count == 24
    assert report.invalid_count == 4
    assert report.passed is False
    assert report.summary["duplicate_prompt"] == 1
    assert report.summary["missing_label"] == 1
    assert report.summary["invalid_value"] == 1
    assert report.summary["malformed_json"] == 1
    assert report.summary["class_imbalance"] == 0


# ---------------------------------------------------------------------------
# 2. RAG + Tool-Calling Agent Execution
# ---------------------------------------------------------------------------


def test_local_retriever_bm25_and_tfidf_rank_relevant_doc_first():
    docs, _ = load_knowledge_base(SAMPLE_KB)
    query = "How does BM25 prevent long documents from dominating retrieval scores?"

    bm25_hits = LocalRetriever(docs, mode="bm25").retrieve(query, top_k=2)
    tfidf_hits = LocalRetriever(docs, mode="tfidf").retrieve(query, top_k=2)

    assert bm25_hits and bm25_hits[0].doc_id == "doc_bm25"
    assert tfidf_hits and tfidf_hits[0].doc_id == "doc_bm25"


def test_safe_calculator_handles_valid_and_blocks_unsafe_expressions():
    res = safe_calculate("2 * (0.85 * 0.80) / (0.85 + 0.80)")
    assert pytest.approx(res["value"], abs=1e-4) == 0.824242

    res_fn = safe_calculate("round(sqrt(16) + abs(-3.5), 1)")
    assert res_fn["formatted"] == "7.5"

    with pytest.raises(ZeroDivisionError):
        safe_calculate("100 / 0")

    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo unsafe')")

    with pytest.raises(ValueError):
        safe_calculate("2 ** 10000")


def test_agent_rag_tool_calls_trace_and_abstention():
    agent = RAGToolAgent.from_kb_file(SAMPLE_KB)

    # RAG query with citations and step trace
    rag_res = agent.run("Why is raw percent agreement insufficient compared to Cohen's kappa?")
    assert "doc_eval_metrics" in rag_res.citations
    assert rag_res.retrieved_docs[0]["doc_id"] == "doc_eval_metrics"
    assert [step.action for step in rag_res.steps] == ["retrieve:bm25", "synthesize"]

    # Calculator tool call
    calc_res = agent.run("Calculate inference cost in USD: (250000 / 1000) * 0.002")
    assert len(calc_res.tool_calls) == 1
    assert calc_res.tool_calls[0]["tool"] == "calculator"
    assert calc_res.tool_calls[0]["status"] == "ok"
    assert "0.5" in calc_res.answer
    assert calc_res.steps[0].action == "tool:calculator"

    # Lookup tool call
    lookup_res = agent.run("Look up eval_api_p95_sla_ms")
    assert len(lookup_res.tool_calls) == 1
    assert lookup_res.tool_calls[0]["tool"] == "kv_lookup"
    assert lookup_res.tool_calls[0]["status"] == "ok"
    assert "250 ms" in lookup_res.answer

    # Out-of-domain abstention
    abstain_res = agent.run("What was the average rainfall in Crater Jezero on Mars last week?")
    assert abstain_res.retrieved_docs == []
    assert "insufficient context" in abstain_res.answer.lower()


# ---------------------------------------------------------------------------
# 3. Cohen's Kappa, Classification Metrics, Latency, and Grading
# ---------------------------------------------------------------------------


def test_cohens_kappa_exact_values_and_edge_cases():
    # Perfect agreement across both classes
    assert compute_cohens_kappa(["pass", "fail", "pass", "fail"], ["pass", "fail", "pass", "fail"]) == 1.0

    # Chance-level agreement (p_o = 0.5, p_e = 0.5 -> kappa = 0.0)
    assert compute_cohens_kappa(["pass", "pass", "fail", "fail"], ["pass", "fail", "pass", "fail"]) == 0.0

    # Known partial agreement: 8 TP, 1 FP, 0 FN, 3 TN -> p_o=11/12, p_e=7/12 -> kappa = 0.8
    auto = ["pass"] * 9 + ["fail"] * 3
    human = ["pass"] * 8 + ["fail"] * 4
    assert compute_cohens_kappa(auto, human) == 0.8

    # Complete disagreement on balanced binary labels -> kappa = -1.0
    assert compute_cohens_kappa(["pass", "fail"], ["fail", "pass"]) == -1.0

    # Degenerate single-class marginals -> undefined (None), never 1.0
    assert compute_cohens_kappa(["pass", "pass"], ["pass", "pass"]) is None
    assert compute_cohens_kappa(["fail", "fail", "fail"], ["fail", "fail", "fail"]) is None

    # Empty input
    assert compute_cohens_kappa([], []) is None


def test_classification_latency_and_hardened_graders():
    cls = compute_classification_metrics(
        y_true=["pass", "pass", "fail", "fail"],
        y_pred=["pass", "fail", "fail", "pass"],
    )
    assert cls["accuracy"] == 0.5
    assert cls["precision"] == 0.5
    assert cls["recall"] == 0.5
    assert cls["f1"] == 0.5
    assert cls["confusion_matrix"] == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}

    lat = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert lat["mean_ms"] == 40.0
    assert lat["median_ms"] == 30.0
    assert lat["p95_ms"] == 88.0
    assert lat["max_ms"] == 100.0

    # Exact grader: positive match, partial-number rejection, negation & contrast handling
    assert grade_exact("eval_api_p95_sla_ms = 250 ms (SLA)", "250 ms").verdict == "pass"
    assert grade_exact("Value is 0.755", "0.75").verdict == "fail"
    assert grade_exact("The p95 SLA is not 250 ms.", "250 ms").verdict == "fail"
    assert grade_exact("250 ms is incorrect; the real SLA is 500 ms.", "250 ms").verdict == "fail"
    assert grade_exact("min_judge_kappa != 0.75", "0.75").verdict == "fail"
    assert grade_exact("The SLA is 500 ms, not 250 ms.", "250 ms").verdict == "fail"
    assert grade_exact("The SLA is not 500 ms, it is 250 ms.", "250 ms").verdict == "pass"

    # Numeric grader: expression stripping, stray numbers, and negation rejection
    assert (
        grade_numeric("Calculated result: 5 (expression: 100 / 20).", "100").verdict
        == "fail"
    )
    assert (
        grade_numeric(
            "Calculated result: 0.824242 (expression: 2*0.85*0.8/(0.85+0.8)).", "0.8242"
        ).verdict
        == "pass"
    )
    assert (
        grade_numeric("For 625000 tokens, the total cost is $1.25.", "1.25").verdict
        == "pass"
    )
    assert (
        grade_numeric(
            "Using a 0.15 baseline weight, the final result is 0.42.", "0.15"
        ).verdict
        == "fail"
    )
    assert grade_numeric("Could be 0.5 or 9.0 or 15.0.", "0.5").verdict == "fail"
    assert grade_numeric("The pass rate is not 80.", "80").verdict == "fail"
    assert grade_numeric("The pass rate is not 80; it is 65.", "80").verdict == "fail"
    assert grade_numeric("min_judge_kappa != 0.75", "0.75").verdict == "fail"

    # Reference-only ("expected result: ...") and conflicting multi-value cues rejected
    assert grade_numeric("Actual result: 5. Expected result: 100.", "100").verdict == "fail"
    assert grade_numeric("Actual result: 5. Expected result: 100.", "5").verdict == "pass"
    assert grade_numeric("Expected result: 100.", "100").verdict == "fail"
    assert grade_numeric("Expected: 100.", "100").verdict == "fail"
    assert grade_numeric("Result: 5. Answer: 100.", "100").verdict == "fail"
    assert grade_numeric("Result: 100. Final answer: 100.", "100").verdict == "pass"

    # Rubric grader
    assert (
        grade_rubric(
            "BM25 uses length normalization with b=0.75 and term-frequency saturation.",
            "BM25 uses length normalization.",
            rubric=["length normalization", "0.75", "saturation"],
        ).verdict
        == "pass"
    )


def test_valid_abstention_scoring_and_hallucination_penalties():
    abstain_msg = "Insufficient context in the knowledge base or tools to answer reliably."
    abstain_with_id = "Insufficient context in the knowledge base to verify the SLA for billing_v3."
    hallucinated_msg = "The rainfall in Crater Jezero was 12.5 mm."
    mixed_responses = [
        "I cannot answer reliably, but it was 12.5 mm",
        "I cannot answer reliably, but it was Paris.",
        "Insufficient context. The rainfall was 12.5 mm.",
        "I do not know, probably 42.",
    ]

    # Unanswerable items expecting abstention pass only on clean abstentions
    for mode in ("rubric", "exact", "numeric"):
        rec = {
            "id": f"abs_{mode}",
            "prompt": "Unanswerable question",
            "expected_answer": "ABSTAIN",
            "expect_abstention": True,
            "grading_mode": mode,
        }
        assert grade_prediction(rec, abstain_msg).verdict == "pass"
        assert grade_prediction(rec, abstain_msg).score == 1.0
        assert grade_prediction(rec, abstain_with_id).verdict == "pass"
        assert grade_prediction(rec, hallucinated_msg).verdict == "fail"
        assert grade_prediction(rec, hallucinated_msg).score == 0.0
        for mixed in mixed_responses:
            res = grade_prediction(rec, mixed)
            assert res.verdict == "fail", f"Mixed abstention should fail ({mode}): {mixed}"
            assert res.score == 0.0

    # Answerable items fail if the model abstains or hedges with abstention language
    assert grade_exact(abstain_msg, "250 ms").verdict == "fail"
    assert grade_numeric(abstain_msg, "0.5").verdict == "fail"
    assert grade_numeric("I cannot answer reliably, but it was 12.5 mm", "12.5").verdict == "fail"
    assert (
        grade_rubric(
            abstain_msg,
            "BM25 uses length normalization.",
            rubric=["length normalization"],
        ).verdict
        == "fail"
    )


def test_human_verdict_requires_bound_candidate_response():
    agent = RAGToolAgent.from_kb_file(SAMPLE_KB)
    records = [
        {
            "id": "unbound_1",
            "prompt": "Look up eval_api_p95_sla_ms",
            "expected_answer": "250 ms",
            "label": "tool_lookup",
            "grading_mode": "exact",
            "human_verdict": "pass",
        }
    ]
    report = evaluate_in_memory(records, agent=agent, save_artifact=False)
    jvh = report["metrics"]["judge_vs_human"]
    assert jvh["count"] == 0
    assert jvh["cohens_kappa"] is None
    assert jvh["unbound_human_verdicts_ignored"] == 1
    assert report["results"][0]["human_verdict"] is None


def test_kb_fingerprint_hashes_full_document_contents(tmp_path: Path):
    doc_v1 = [KBDocument(doc_id="doc_1", title="Policy", content="SLA is 250 ms", tags=["sla"])]
    doc_v2 = [KBDocument(doc_id="doc_1", title="Policy", content="SLA is 100 ms", tags=["sla"])]
    agent_v1 = RAGToolAgent(documents=doc_v1, lookup_table={"sla": {"value": "250 ms"}})
    agent_v2 = RAGToolAgent(documents=doc_v2, lookup_table={"sla": {"value": "250 ms"}})
    agent_v3 = RAGToolAgent(documents=doc_v1, lookup_table={"sla": {"value": "100 ms"}})

    fp1 = compute_kb_fingerprint(agent_v1)
    fp2 = compute_kb_fingerprint(agent_v2)
    fp3 = compute_kb_fingerprint(agent_v3)
    assert fp1 != fp2
    assert fp1 != fp3

    # Also verify /evaluate API inline payload hashes full KB contents, not just doc IDs
    kb_a = tmp_path / "kb_a.json"
    kb_b = tmp_path / "kb_b.json"
    kb_a.write_text(
        json.dumps({"documents": [{"doc_id": "doc_1", "title": "T", "content": "Version A", "tags": []}]}),
        encoding="utf-8",
    )
    kb_b.write_text(
        json.dumps({"documents": [{"doc_id": "doc_1", "title": "T", "content": "Version B", "tags": []}]}),
        encoding="utf-8",
    )
    sample_rec = [{"id": "r1", "prompt": "Version", "expected_answer": "Version A", "label": "rag_qa"}]
    client_a = create_app(kb_path=kb_a, run_dir=tmp_path).test_client()
    client_b = create_app(kb_path=kb_b, run_dir=tmp_path).test_client()
    resp_a = client_a.post("/evaluate", json={"records": sample_rec, "save_artifact": False}).get_json()
    resp_b = client_b.post("/evaluate", json={"records": sample_rec, "save_artifact": False}).get_json()
    assert resp_a["fingerprints"]["kb_sha256"] != resp_b["fingerprints"]["kb_sha256"]


# ---------------------------------------------------------------------------
# 4. Reproducible Run Logging & Artifacts
# ---------------------------------------------------------------------------


def test_reproducible_evaluation_runs_and_unique_artifacts(tmp_path: Path):
    cfg = EvalConfig(
        dataset_path=str(SAMPLE_DATASET),
        kb_path=str(SAMPLE_KB),
        provider="offline",
        retrieval_mode="bm25",
        top_k=3,
        seed=42,
        run_dir=str(tmp_path),
    )

    run_a = run_evaluation_pipeline(cfg, save_artifact=True)
    run_b = run_evaluation_pipeline(cfg, save_artifact=True)

    # Identical deterministic outputs and fingerprints across runs
    assert run_a["fingerprints"] == run_b["fingerprints"]
    assert run_a["metrics"]["auto_pass_rate"] == run_b["metrics"]["auto_pass_rate"]
    assert run_a["metrics"]["live_agent_pass_rate"] == run_b["metrics"]["live_agent_pass_rate"]
    assert run_a["metrics"]["judge_vs_human"] == run_b["metrics"]["judge_vs_human"]
    assert [r["auto_verdict"] for r in run_a["results"]] == [
        r["auto_verdict"] for r in run_b["results"]
    ]

    # Unique non-overwriting run IDs and artifact files even within the same second
    assert run_a["run_id"] != run_b["run_id"]
    path_a = Path(run_a["artifact_path"])
    path_b = Path(run_b["artifact_path"])
    assert path_a != path_b
    assert path_a.exists() and path_b.exists()

    # Verify expected exact numbers on synthetic sample dataset
    jvh = run_a["metrics"]["judge_vs_human"]
    assert run_a["metrics"]["total_evaluated"] == 24
    assert run_a["metrics"]["live_agent_evaluated"] == 12
    assert run_a["metrics"]["calibration_evaluated"] == 12
    assert run_a["metrics"]["live_agent_pass_count"] == 10
    assert jvh["count"] == 12
    assert jvh["cohens_kappa"] == 0.8235
    assert jvh["accuracy"] == 0.9167
    assert jvh["f1"] == 0.9333

    # Verify persisted JSON run artifact
    persisted = json.loads(path_a.read_text(encoding="utf-8"))
    assert persisted["config"]["seed"] == 42
    assert "dataset_sha256" in persisted["fingerprints"]
    assert "qc_summary" in persisted
    assert "metrics" in persisted
    assert len(persisted["results"]) == 24


# ---------------------------------------------------------------------------
# 5. Flask REST API Endpoints
# ---------------------------------------------------------------------------


@pytest.fixture()
def api_client(tmp_path: Path):
    app = create_app(
        kb_path=SAMPLE_KB,
        default_dataset_path=SAMPLE_DATASET,
        provider_name="offline",
        run_dir=tmp_path,
    )
    app.config["TESTING"] = True
    return app.test_client()


def test_api_health(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["kb_docs_loaded"] == 8
    tool_names = {t["name"] for t in data["tools"]}
    assert tool_names == {"calculator", "kv_lookup"}


def test_api_qc_endpoint_valid_dirty_and_validation(api_client):
    dirty_jsonl = "\n".join(
        [
            json.dumps({"id": "1", "prompt": "Test prompt", "expected_answer": "ok", "label": "rag_qa"}),
            json.dumps({"id": "2", "prompt": "Missing label", "expected_answer": "ok"}),
            json.dumps({"id": 123, "prompt": "Numeric id", "expected_answer": "ok", "label": "rag_qa"}),
            '{"id": "3", broken',
        ]
    )
    resp = api_client.post("/qc", json={"jsonl": dirty_jsonl})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["passed"] is False
    assert body["summary"]["missing_label"] == 1
    assert body["summary"]["invalid_value"] == 1
    assert body["summary"]["malformed_json"] == 1

    bad = api_client.post("/qc", json={"wrong_key": []})
    assert bad.status_code == 400


def test_api_agent_query_endpoint(api_client):
    resp = api_client.post(
        "/agent/query",
        json={"query": "Compute the percentage: (180 - 15) / 180 * 100", "top_k": 2},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["tool_calls"][0]["tool"] == "calculator"
    assert "91.666667" in body["answer"]
    assert len(body["steps"]) >= 3

    rag_resp = api_client.post(
        "/agent/query",
        json={"query": "How does BM25 prevent long documents from dominating?", "retrieval_mode": "tfidf"},
    )
    assert rag_resp.status_code == 200
    assert "doc_bm25" in rag_resp.get_json()["citations"]

    bad_empty = api_client.post("/agent/query", json={"query": "   "})
    assert bad_empty.status_code == 400

    bad_topk = api_client.post("/agent/query", json={"query": "hi", "top_k": 99})
    assert bad_topk.status_code == 400


def test_api_evaluate_endpoint(api_client):
    resp = api_client.post(
        "/evaluate",
        json={"use_sample": True, "seed": 42, "save_artifact": False},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["metrics"]["total_evaluated"] == 24
    assert body["metrics"]["judge_vs_human"]["cohens_kappa"] == 0.8235
    assert body["metrics"]["latency_ms"]["p95_ms"] >= 0.0
    assert "artifact_path" not in body

    # Numeric record IDs in /evaluate return structured QC issues instead of HTTP 500
    num_id_resp = api_client.post(
        "/evaluate",
        json={
            "records": [
                {"id": 404, "prompt": "Test numeric id", "expected_answer": "ok", "label": "rag_qa"}
            ],
            "save_artifact": False,
        },
    )
    assert num_id_resp.status_code == 200
    num_body = num_id_resp.get_json()
    assert num_body["qc_summary"]["summary"]["invalid_value"] == 1
    assert num_body["metrics"]["total_evaluated"] == 0

    bad = api_client.post("/evaluate", json={"pass_threshold": 1.5})
    assert bad.status_code == 400


def test_cli_entrypoint_and_openai_provider_key_guard(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = OpenAICompatibleProvider(api_key="")
    with pytest.raises(ProviderError):
        provider.complete("hello")

    exit_code = cli_main(["run", "--output-dir", str(tmp_path), "--seed", "42"])
    assert exit_code == 0
    saved_artifacts = list(tmp_path.glob("eval_*_seed42_*.json"))
    assert len(saved_artifacts) == 1
    artifact = json.loads(saved_artifacts[0].read_text(encoding="utf-8"))
    assert artifact["config"]["model"] == "offline-deterministic-v1"
    assert artifact["metrics"]["judge_vs_human"]["cohens_kappa"] == 0.8235

