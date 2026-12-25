"""Command-line entrypoint for running dataset QC, RAG agent queries, evaluations, and API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from src.agent import RAGToolAgent
from src.api import create_app
from src.evaluator import EvalConfig, run_evaluation_pipeline
from src.providers import build_provider
from src.qc import run_qc_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "sample_eval.jsonl"
DEFAULT_KB = PROJECT_ROOT / "data" / "kb_docs.json"
DEFAULT_RUN_DIR = PROJECT_ROOT / "runs"


def _print_eval_summary(artifact: dict) -> None:
    qc = artifact["qc_summary"]
    metrics = artifact["metrics"]
    jvh = metrics["judge_vs_human"]
    lat = metrics["latency_ms"]
    tools = metrics["tool_calls"]

    print("=" * 68)
    print(f"LLM Eval Agent Kit | Run ID: {artifact['run_id']}")
    print("=" * 68)
    print(
        f"Provider: {artifact['config']['provider']} ({artifact['config']['model'] or 'default'}) | "
        f"Retrieval: {artifact['config']['retrieval_mode']} | Seed: {artifact['config']['seed']}"
    )
    print(f"Dataset SHA-256: {artifact['fingerprints']['dataset_sha256'][:16]}...")
    print(f"KB SHA-256     : {artifact['fingerprints']['kb_sha256'][:16]}...")
    print()

    if qc:
        print("[1] Dataset Quality Control (QC)")
        print(
            f"  Lines: {qc['total_lines']} | Valid: {qc['valid_count']} | "
            f"Invalid: {qc['invalid_count']} | QC Passed: {qc['passed']}"
        )
        print(f"  Label Distribution: {qc['label_distribution']} (imbalance ratio: {qc['imbalance_ratio']})")
        flagged = {k: v for k, v in qc["summary"].items() if v > 0}
        print(f"  Flagged Anomalies : {flagged if flagged else 'none'}")
        for issue in qc["issues"]:
            print(f"    - Line {issue['line_number']} [{issue['issue_type']}]: {issue['message']}")
        print()

    print("[2] Evaluation Metrics (Valid Records)")
    print(
        f"  Evaluated: {metrics['total_evaluated']} "
        f"(live_agent={metrics['live_agent_evaluated']}, "
        f"judge_calibration={metrics['calibration_evaluated']})"
    )
    if metrics["live_agent_evaluated"] > 0:
        print(
            f"  Live Agent Pass : {metrics['live_agent_pass_rate'] * 100:.2f}% "
            f"({metrics['live_agent_pass_count']}/{metrics['live_agent_evaluated']})"
        )
    if jvh["count"] > 0:
        kappa_str = (
            f"{jvh['cohens_kappa']:.4f}"
            if jvh["cohens_kappa"] is not None
            else "undefined (single-class marginals)"
        )
        print(
            f"  Judge vs Human ({jvh['count']} fixed candidates): "
            f"Accuracy={jvh['accuracy']:.4f} | Precision={jvh['precision']:.4f} | "
            f"Recall={jvh['recall']:.4f} | F1={jvh['f1']:.4f} | "
            f"Cohen's kappa={kappa_str}"
        )
        cm = jvh["confusion_matrix"]
        print(f"  Confusion Matrix: TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']}")
    if lat["count"] > 0:
        print(
            f"  Live Latency(ms): mean={lat['mean_ms']:.3f} | median={lat['median_ms']:.3f} | "
            f"p95={lat['p95_ms']:.3f} | max={lat['max_ms']:.3f}"
        )
    if metrics["retrieval_hit_rate"] is not None:
        print(f"  Retrieval Hit@k : {metrics['retrieval_hit_rate'] * 100:.2f}%")
    if tools["total"] > 0:
        print(
            f"  Tool Calls      : {tools['succeeded']}/{tools['total']} succeeded "
            f"({tools['success_rate'] * 100:.2f}%)"
        )
    print()

    print("[3] Per-Label Breakdown")
    for label, stats in metrics["by_label"].items():
        lat_text = (
            f"{stats['mean_latency_ms']:.3f} ms"
            if stats["mean_latency_ms"] is not None
            else "n/a"
        )
        print(
            f"  - {label:<12} count={stats['count']:<3} "
            f"pass_rate={stats['auto_pass_rate'] * 100:6.2f}%  "
            f"mean_live_latency={lat_text}"
        )
    print()

    if "artifact_path" in artifact:
        print(f"Saved reproducible run artifact -> {artifact['artifact_path']}")
    print("=" * 68)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-eval-agent-kit",
        description="Run dataset QC, RAG + tool-calling agent queries, or reproducible evaluations.",
    )
    subparsers = parser.add_subparsers(dest="command")

    def add_common_eval_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET), help="Path to JSONL eval dataset.")
        sub.add_argument("--kb", type=str, default=str(DEFAULT_KB), help="Path to KB JSON file.")
        sub.add_argument("--provider", choices=["offline", "openai"], default="offline")
        sub.add_argument("--model", type=str, default=None)
        sub.add_argument("--retrieval", choices=["bm25", "tfidf"], default="bm25")
        sub.add_argument("--top-k", type=int, default=3)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--pass-threshold", type=float, default=0.65)
        sub.add_argument("--output-dir", type=str, default=str(DEFAULT_RUN_DIR))
        sub.add_argument("--no-save", action="store_true", help="Skip saving JSON run artifact.")
        sub.add_argument("--json", action="store_true", help="Print full JSON report instead of summary.")

    # Default run subcommand (also supported when no subcommand is passed)
    run_cmd = subparsers.add_parser("run", help="Run QC + evaluation pipeline on a dataset.")
    add_common_eval_args(run_cmd)
    add_common_eval_args(parser)

    qc_cmd = subparsers.add_parser("qc", help="Run dataset quality control checks only.")
    qc_cmd.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    qc_cmd.add_argument("--max-imbalance-ratio", type=float, default=3.0)
    qc_cmd.add_argument("--strict", action="store_true", help="Exit with code 1 if QC fails.")

    query_cmd = subparsers.add_parser("query", help="Run a single RAG + tool-calling agent query.")
    query_cmd.add_argument("prompt", type=str, help="Question or tool command for the agent.")
    query_cmd.add_argument("--kb", type=str, default=str(DEFAULT_KB))
    query_cmd.add_argument("--provider", choices=["offline", "openai"], default="offline")
    query_cmd.add_argument("--model", type=str, default=None)
    query_cmd.add_argument("--retrieval", choices=["bm25", "tfidf"], default="bm25")
    query_cmd.add_argument("--top-k", type=int, default=3)

    serve_cmd = subparsers.add_parser("serve", help="Start the Flask REST API server.")
    serve_cmd.add_argument("--host", type=str, default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=5000)
    serve_cmd.add_argument("--kb", type=str, default=str(DEFAULT_KB))
    serve_cmd.add_argument("--provider", choices=["offline", "openai"], default="offline")
    serve_cmd.add_argument("--model", type=str, default=None)
    serve_cmd.add_argument("--retrieval", choices=["bm25", "tfidf"], default="bm25")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "run"

    if command == "qc":
        report = run_qc_file(args.dataset, max_imbalance_ratio=args.max_imbalance_ratio)
        print(json.dumps(report.to_dict(include_records=False), indent=2))
        if args.strict and not report.passed:
            return 1
        return 0

    if command == "query":
        provider = build_provider(args.provider, model=args.model)
        agent = RAGToolAgent.from_kb_file(
            kb_path=args.kb,
            provider=provider,
            retrieval_mode=args.retrieval,
        )
        result = agent.run(query=args.prompt, top_k=args.top_k)
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if command == "serve":
        app = create_app(
            kb_path=args.kb,
            provider_name=args.provider,
            model=args.model,
            retrieval_mode=args.retrieval,
        )
        app.run(host=args.host, port=args.port, debug=False)
        return 0

    config = EvalConfig(
        dataset_path=args.dataset,
        kb_path=args.kb,
        provider=args.provider,
        model=args.model,
        retrieval_mode=args.retrieval,
        top_k=args.top_k,
        seed=args.seed,
        pass_threshold=args.pass_threshold,
        run_dir=args.output_dir,
    )
    artifact = run_evaluation_pipeline(config, save_artifact=not args.no_save)
    if args.json:
        print(json.dumps(artifact, indent=2))
    else:
        _print_eval_summary(artifact)
    return 0


if __name__ == "__main__":
    sys.exit(main())
