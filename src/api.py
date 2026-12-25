"""Flask REST API exposing dataset QC, RAG + tool-calling agent, and evaluation endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request

from src.agent import RAGToolAgent
from src.evaluator import EvalConfig, evaluate_records, run_evaluation_pipeline
from src.providers import build_provider
from src.qc import run_qc_lines, run_qc_records

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KB_PATH = PROJECT_ROOT / "data" / "kb_docs.json"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "sample_eval.jsonl"
DEFAULT_RUN_DIR = PROJECT_ROOT / "runs"


def _error_response(message: str, status_code: int = 400):
    return jsonify({"error": message}), status_code


def create_app(
    kb_path: str | Path = DEFAULT_KB_PATH,
    default_dataset_path: str | Path = DEFAULT_DATASET_PATH,
    provider_name: str = "offline",
    model: str | None = None,
    retrieval_mode: str = "bm25",
    run_dir: str | Path = DEFAULT_RUN_DIR,
) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    provider = build_provider(provider_name, model=model)
    agent = RAGToolAgent.from_kb_file(
        kb_path=kb_path,
        provider=provider,
        retrieval_mode=retrieval_mode,
    )

    @app.errorhandler(404)
    def handle_not_found(_exc):
        return _error_response("Endpoint not found.", 404)

    @app.errorhandler(405)
    def handle_method_not_allowed(_exc):
        return _error_response("HTTP method not allowed for this endpoint.", 405)

    @app.get("/health")
    def health():
        return (
            jsonify(
                {
                    "status": "ok",
                    "provider": agent.provider.name,
                    "model": agent.provider.model,
                    "retrieval_mode": agent.retriever.mode,
                    "kb_docs_loaded": len(agent.documents),
                    "tools": agent.tool_registry.list_tools(),
                }
            ),
            200,
        )

    @app.post("/qc")
    def qc_endpoint():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _error_response("Request body must be a JSON object.")

        max_imbalance = payload.get("max_imbalance_ratio", 3.0)
        if not isinstance(max_imbalance, (int, float)) or isinstance(max_imbalance, bool) or max_imbalance < 1.0:
            return _error_response("'max_imbalance_ratio' must be a number >= 1.0.")

        if "jsonl" in payload:
            jsonl_text = payload["jsonl"]
            if not isinstance(jsonl_text, str) or not jsonl_text.strip():
                return _error_response("'jsonl' must be a non-empty string.")
            report = run_qc_lines(jsonl_text.splitlines(), max_imbalance_ratio=float(max_imbalance))
        elif "records" in payload:
            records = payload["records"]
            if not isinstance(records, list) or len(records) == 0:
                return _error_response("'records' must be a non-empty JSON list.")
            report = run_qc_records(records, max_imbalance_ratio=float(max_imbalance))
        else:
            return _error_response("Provide either 'jsonl' (string) or 'records' (list).")

        return jsonify(report.to_dict(include_records=False)), 200

    @app.post("/agent/query")
    def agent_query_endpoint():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _error_response("Request body must be a JSON object.")

        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            return _error_response("'query' must be a non-empty string.")

        top_k = payload.get("top_k", 3)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not (1 <= top_k <= 20):
            return _error_response("'top_k' must be an integer between 1 and 20.")

        req_mode = payload.get("retrieval_mode", agent.retriever.mode)
        if not isinstance(req_mode, str) or req_mode.strip().lower() not in {"bm25", "tfidf"}:
            return _error_response("'retrieval_mode' must be 'bm25' or 'tfidf'.")

        seed = payload.get("seed", 42)
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            return _error_response("'seed' must be an integer when provided.")

        active_agent = agent
        if req_mode.strip().lower() != agent.retriever.mode:
            active_agent = RAGToolAgent(
                documents=agent.documents,
                lookup_table=agent.lookup_table,
                provider=agent.provider,
                retrieval_mode=req_mode.strip().lower(),
                tool_registry=agent.tool_registry,
            )

        result = active_agent.run(query=query.strip(), top_k=top_k, seed=seed)
        return jsonify(result.to_dict()), 200

    @app.post("/evaluate")
    def evaluate_endpoint():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _error_response("Request body must be a JSON object.")

        seed = payload.get("seed", 42)
        if not isinstance(seed, int) or isinstance(seed, bool):
            return _error_response("'seed' must be an integer.")

        top_k = payload.get("top_k", 3)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not (1 <= top_k <= 20):
            return _error_response("'top_k' must be an integer between 1 and 20.")

        pass_threshold = payload.get("pass_threshold", 0.65)
        if (
            not isinstance(pass_threshold, (int, float))
            or isinstance(pass_threshold, bool)
            or not (0.0 <= float(pass_threshold) <= 1.0)
        ):
            return _error_response("'pass_threshold' must be a number between 0.0 and 1.0.")

        save_artifact = payload.get("save_artifact", False)
        if not isinstance(save_artifact, bool):
            return _error_response("'save_artifact' must be a boolean.")

        if payload.get("use_sample") is True:
            config = EvalConfig(
                dataset_path=str(default_dataset_path),
                kb_path=str(kb_path),
                provider=agent.provider.name,
                model=agent.provider.model,
                retrieval_mode=agent.retriever.mode,
                top_k=top_k,
                seed=seed,
                pass_threshold=float(pass_threshold),
                run_dir=str(run_dir),
            )
            artifact = run_evaluation_pipeline(config, save_artifact=save_artifact)
            return jsonify(artifact), 200

        if "jsonl" in payload:
            jsonl_text = payload["jsonl"]
            if not isinstance(jsonl_text, str) or not jsonl_text.strip():
                return _error_response("'jsonl' must be a non-empty string.")
            qc_report = run_qc_lines(jsonl_text.splitlines())
        elif "records" in payload:
            records = payload["records"]
            if not isinstance(records, list) or len(records) == 0:
                return _error_response("'records' must be a non-empty JSON list.")
            qc_report = run_qc_records(records)
        else:
            return _error_response(
                "Provide 'records' (list), 'jsonl' (string), or 'use_sample': true."
            )

        config = EvalConfig(
            dataset_path="<api-payload>",
            kb_path=str(kb_path),
            provider=agent.provider.name,
            model=agent.provider.model,
            retrieval_mode=agent.retriever.mode,
            top_k=top_k,
            seed=seed,
            pass_threshold=float(pass_threshold),
            run_dir=str(run_dir),
        )
        artifact = evaluate_records(
            records=qc_report.valid_records,
            agent=agent,
            config=config,
            qc_report=qc_report,
            save_artifact=save_artifact,
        )
        return jsonify(artifact), 200

    return app
