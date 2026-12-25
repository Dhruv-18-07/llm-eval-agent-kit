"""Evaluation runner with deterministic & rubric grading, Cohen's kappa, and run artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.agent import RAGToolAgent
from src.providers import BaseLLMProvider, OpenAICompatibleProvider, build_provider
from src.qc import QCReport, run_qc_file, run_qc_records

_ABSTENTION_PATTERNS = (
    r"\binsufficient context\b",
    r"\bcannot answer\b",
    r"\bcan't answer\b",
    r"\bunable to answer\b",
    r"\bnot enough information\b",
    r"\bnot in the knowledge base\b",
    r"\bno relevant information\b",
    r"\bi do not know\b",
    r"\bi don't know\b",
    r"\bunanswerable\b",
    r"\babstain\b",
    r"\bcannot verify\b",
)

_EXPECTED_ABSTENTION_MARKERS = {
    "abstain",
    "unanswerable",
    "insufficient context",
    "unknown",
}

_PRE_NEGATION_RE = re.compile(
    r"(?:!=|<>|\b(?:not|no|never|neither|nor|without|cannot|can't|cant|"
    r"isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|"
    r"doesn't|doesnt|didn't|didnt|don't|dont|won't|wont|"
    r"incorrect|wrong|false|unlike|failed)\b|"
    r"\b(?:other than|instead of|rather than|not equal to)\b)",
    flags=re.IGNORECASE,
)

_POST_NEGATION_RE = re.compile(
    r"^\s*(?:is|was|are|were)?\s*(?:not\b|incorrect\b|wrong\b|false\b|invalid\b)",
    flags=re.IGNORECASE,
)

_REFERENCE_QUALIFIER_RE = re.compile(
    r"\b(?:expected|reference|ground\s+truth|gold|benchmark|baseline|example|sample)\b",
    flags=re.IGNORECASE,
)

_CONTRAST_PIVOT_RE = re.compile(
    r"\b(?:but|however|though|although|yet|still|nevertheless|nonetheless)\b",
    flags=re.IGNORECASE,
)

_GUESS_PHRASE_RE = re.compile(
    r"\b(?:guess|probably|likely|maybe|perhaps|might\s+be|could\s+be|may\s+be|"
    r"appears\s+to\s+be|seems\s+to\s+be|roughly|approximately|around|"
    r"estimate|estimated|i\s+think|i\s+believe)\b",
    flags=re.IGNORECASE,
)

_AFFIRMATIVE_FACT_RE = re.compile(
    r"\b(?:it|this|that|answer|result|value|score|cost|rate|sla|rainfall|"
    r"the\s+[a-z0-9_]+)\s+(?:is|was|are|were|equals|=|:)\s+"
    r"(?!not\b|no\b|none\b|unknown\b|unavailable\b|unanswerable\b|"
    r"missing\b|unclear\b|insufficient\b)",
    flags=re.IGNORECASE,
)

_LACK_OF_CONTEXT_RE = re.compile(
    r"\b(?:no|not|none|never|without|missing|unavailable|unknown|"
    r"unanswerable|insufficient|cannot|can't|unable|abstain)\b",
    flags=re.IGNORECASE,
)

_EXPLICIT_NUM_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:final\s+answer|calculated\s+result|final\s+result|final\s+cost|"
    r"total\s+cost|answer|result|total|value|score|cost|percentage|rate)\b"
    r"\s*(?:is|was|equals|=|:)\s*\$?\s*(-?\d+(?:\.\d+)?)"
    r"|"
    r"(?<![!<>])=\s*\$?\s*(-?\d+(?:\.\d+)?)"
    r")",
    flags=re.IGNORECASE,
)

_STANDALONE_NUM_RE = re.compile(
    r"(?<![a-z0-9_])(?<![a-z]-)(-?\d+(?:\.\d+)?)(?![a-z0-9_])",
    flags=re.IGNORECASE,
)


@dataclass
class EvalConfig:
    """Reproducible evaluation run configuration."""

    dataset_path: str
    kb_path: str
    provider: str = "offline"
    model: str | None = None
    retrieval_mode: str = "bm25"
    top_k: int = 3
    seed: int = 42
    pass_threshold: float = 0.65
    run_dir: str = "runs"


@dataclass
class GradeResult:
    """Outcome of grading a single predicted answer."""

    verdict: str
    score: float
    grading_mode: str
    matched_criteria: list[str]
    missing_criteria: list[str]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_sha256_file(path: str | Path) -> str:
    """Return hex SHA-256 fingerprint for a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_sha256_json(payload: Any) -> str:
    """Return deterministic SHA-256 hash for an in-memory JSON-serializable object."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_kb_fingerprint(agent: RAGToolAgent) -> str:
    """Return deterministic SHA-256 hash over full KB document contents and lookup table."""
    kb_payload = {
        "documents": [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "content": doc.content,
                "tags": list(doc.tags),
            }
            for doc in sorted(agent.documents, key=lambda d: d.doc_id)
        ],
        "lookup_table": agent.lookup_table,
    }
    return compute_sha256_json(kb_payload)


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def contains_abstention_cue(text: str) -> bool:
    """Return True when the response contains any abstention phrase."""
    norm = _normalize_text(text)
    if not norm:
        return False
    return any(re.search(pattern, norm) for pattern in _ABSTENTION_PATTERNS)


def has_mixed_abstention_claim(text: str) -> bool:
    """Return True when an abstention response also makes a numeric, hedged, or factual claim."""
    norm = _normalize_text(text)
    if not norm or not contains_abstention_cue(norm):
        return False

    # Any standalone numeric value (ignoring embedded IDs like billing_v3) signals a factual guess.
    if _STANDALONE_NUM_RE.search(norm):
        return True

    # Hedged guessing language alongside an abstention cue invalidates a clean abstention.
    if _GUESS_PHRASE_RE.search(norm):
        return True

    # Check text following contrastive pivots ("but", "however", "though", etc.).
    for pivot in _CONTRAST_PIVOT_RE.finditer(norm):
        trailing = norm[pivot.end() :].strip(" ,;:-")
        if trailing and not contains_abstention_cue(trailing) and not _LACK_OF_CONTEXT_RE.search(trailing):
            return True

    # Check each clause for an affirmative factual assertion outside abstention wording.
    clauses = [
        chunk.strip()
        for chunk in re.split(r"(?<!\d)\.(?!\d)|[;,\?\n!]", norm)
        if chunk.strip()
    ]
    for clause in clauses:
        if contains_abstention_cue(clause) or _LACK_OF_CONTEXT_RE.search(clause):
            continue
        if _AFFIRMATIVE_FACT_RE.search(clause):
            return True

    return False


def is_abstention_response(text: str) -> bool:
    """Return True only when the response is a clean abstention without factual/numeric claims."""
    return contains_abstention_cue(text) and not has_mixed_abstention_claim(text)


def expects_abstention(expected: str, expect_abstention: bool = False) -> bool:
    """Return True when an evaluation item expects the model to abstain."""
    if expect_abstention:
        return True
    norm = _normalize_text(expected)
    if norm in _EXPECTED_ABSTENTION_MARKERS:
        return True
    return norm.startswith("abstain") or norm.startswith("insufficient context")


def _grade_expected_abstention(prediction: str, grading_mode: str) -> GradeResult:
    if is_abstention_response(prediction):
        return GradeResult(
            verdict="pass",
            score=1.0,
            grading_mode=grading_mode,
            matched_criteria=["valid_abstention"],
            missing_criteria=[],
            rationale="Model appropriately abstained on an unanswerable query.",
        )
    if has_mixed_abstention_claim(prediction):
        return GradeResult(
            verdict="fail",
            score=0.0,
            grading_mode=grading_mode,
            matched_criteria=[],
            missing_criteria=["valid_abstention"],
            rationale=(
                "Response mixed abstention language with a substantive or numeric claim "
                "instead of cleanly abstaining."
            ),
        )
    return GradeResult(
        verdict="fail",
        score=0.0,
        grading_mode=grading_mode,
        matched_criteria=[],
        missing_criteria=["valid_abstention"],
        rationale=(
            "Expected abstention on an unanswerable query, "
            "but model produced a substantive claim."
        ),
    )


_CLAUSE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)|[;,\?\n]|!(?!=)")


def _clause_bounds(text: str, start: int, end: int) -> tuple[str, str]:
    """Return local clause prefix before start and suffix after end."""
    prefix_chunk = text[:start]
    prev_splits = list(_CLAUSE_SPLIT_RE.finditer(prefix_chunk))
    clause_start = prev_splits[-1].end() if prev_splits else 0
    prefix = text[clause_start:start]

    suffix_chunk = text[end:]
    next_split = _CLAUSE_SPLIT_RE.search(suffix_chunk)
    clause_end = next_split.start() if next_split else len(suffix_chunk)
    suffix = suffix_chunk[:clause_end]
    return prefix, suffix


def _is_negated_match(text: str, start: int, end: int) -> bool:
    """Detect negation immediately preceding or following a matched value in its clause."""
    prefix, suffix = _clause_bounds(text, start, end)
    prefix_tokens = prefix.split()
    near_prefix = " ".join(prefix_tokens[-8:])
    if _PRE_NEGATION_RE.search(near_prefix):
        return True
    if _POST_NEGATION_RE.search(suffix):
        return True
    return False


def _is_reference_only_match(text: str, start: int, end: int) -> bool:
    """Detect reference/expected-value qualifiers (e.g., 'expected result: 100')."""
    prefix, _ = _clause_bounds(text, start, end)
    near_prefix = " ".join(prefix.split()[-4:])
    return _REFERENCE_QUALIFIER_RE.search(near_prefix) is not None


def _dedupe_floats(values: Sequence[float]) -> list[float]:
    distinct: list[float] = []
    for val in values:
        if not any(math.isclose(val, existing, rel_tol=1e-9, abs_tol=1e-9) for existing in distinct):
            distinct.append(val)
    return distinct


def grade_exact(
    prediction: str,
    expected: str,
    expect_abstention: bool = False,
) -> GradeResult:
    """Deterministic exact/bounded-phrase grader hardened against negation and abstention."""
    if expects_abstention(expected, expect_abstention=expect_abstention):
        return _grade_expected_abstention(prediction, grading_mode="exact")

    norm_pred = _normalize_text(prediction)
    norm_exp = _normalize_text(expected)
    if not norm_exp:
        return GradeResult("fail", 0.0, "exact", [], [], "Expected answer is empty.")

    if not norm_pred or contains_abstention_cue(norm_pred):
        return GradeResult(
            verdict="fail",
            score=0.0,
            grading_mode="exact",
            matched_criteria=[],
            missing_criteria=[expected],
            rationale="Model abstained or returned an empty response on an answerable query.",
        )

    if norm_pred == norm_exp:
        return GradeResult(
            verdict="pass",
            score=1.0,
            grading_mode="exact",
            matched_criteria=[expected],
            missing_criteria=[],
            rationale=f"Prediction exactly matched expected value '{expected}'.",
        )

    pattern = r"(?<![a-z0-9_])(?<!\d\.)" + re.escape(norm_exp) + r"(?![a-z0-9_])(?!\.\d)"
    matches = list(re.finditer(pattern, norm_pred))
    if not matches:
        return GradeResult(
            verdict="fail",
            score=0.0,
            grading_mode="exact",
            matched_criteria=[],
            missing_criteria=[expected],
            rationale=f"Prediction did not match expected value '{expected}'.",
        )

    saw_negated = False
    for match in matches:
        if _is_negated_match(norm_pred, match.start(), match.end()):
            saw_negated = True
            continue
        return GradeResult(
            verdict="pass",
            score=1.0,
            grading_mode="exact",
            matched_criteria=[expected],
            missing_criteria=[],
            rationale=f"Prediction matched expected value '{expected}'.",
        )

    reason = (
        f"Expected value '{expected}' appeared only in a negated context."
        if saw_negated
        else f"Prediction did not match expected value '{expected}'."
    )
    return GradeResult(
        verdict="fail",
        score=0.0,
        grading_mode="exact",
        matched_criteria=[],
        missing_criteria=[expected],
        rationale=reason,
    )


def grade_numeric(
    prediction: str,
    expected: str,
    abs_tol: float = 0.01,
    rel_tol: float = 0.01,
    expect_abstention: bool = False,
) -> GradeResult:
    """Deterministic numeric grader hardened against stray numbers, negation, and abstention."""
    if expects_abstention(expected, expect_abstention=expect_abstention):
        return _grade_expected_abstention(prediction, grading_mode="numeric")

    exp_numbers = re.findall(r"-?\d+(?:\.\d+)?", expected)
    if not exp_numbers:
        return grade_exact(prediction, expected, expect_abstention=expect_abstention)

    norm_pred = _normalize_text(prediction)
    if not norm_pred or contains_abstention_cue(norm_pred):
        return GradeResult(
            verdict="fail",
            score=0.0,
            grading_mode="numeric",
            matched_criteria=[],
            missing_criteria=[expected],
            rationale="Model abstained or returned an empty response on an answerable query.",
        )

    if re.search(r"\btool\s+`?[a-z0-9_]+`?\s+failed\b", norm_pred):
        return GradeResult(
            verdict="fail",
            score=0.0,
            grading_mode="numeric",
            matched_criteria=[],
            missing_criteria=[expected],
            rationale="Tool execution failed before producing a numeric answer.",
        )

    expected_val = float(exp_numbers[0])
    # Strip echoed tool expression metadata so operands are not mistaken for the result.
    cleaned_pred = re.sub(r"\(expression:.*?\)", "", norm_pred, flags=re.IGNORECASE)

    # 1. Inspect explicit answer/result cues; exclude reference-only and negated cues,
    #    and reject conflicting multi-value answers.
    cue_matches = list(_EXPLICIT_NUM_CUE_RE.finditer(cleaned_pred))
    if cue_matches:
        valid_cue_vals: list[float] = []
        saw_reference_only = False
        saw_negated_cue = False

        for cue in cue_matches:
            group_idx = 1 if cue.group(1) is not None else 2
            num_str = cue.group(group_idx)
            num_start, num_end = cue.span(group_idx)
            if _is_reference_only_match(cleaned_pred, cue.start(), num_end):
                saw_reference_only = True
                continue
            if _is_negated_match(cleaned_pred, num_start, num_end):
                saw_negated_cue = True
                continue
            valid_cue_vals.append(float(num_str))

        if not valid_cue_vals:
            if saw_negated_cue:
                reason = "Primary numeric cue value appeared only in a negated context."
            elif saw_reference_only:
                reason = "Prediction contained only reference/expected values without a predicted result."
            else:
                reason = "No valid numeric answer cue found in prediction."
            return GradeResult(
                verdict="fail",
                score=0.0,
                grading_mode="numeric",
                matched_criteria=[],
                missing_criteria=[expected],
                rationale=reason,
            )

        distinct_cue_vals = _dedupe_floats(valid_cue_vals)
        if len(distinct_cue_vals) > 1:
            return GradeResult(
                verdict="fail",
                score=0.0,
                grading_mode="numeric",
                matched_criteria=[],
                missing_criteria=[expected],
                rationale=(
                    f"Prediction contained multiple conflicting numeric answer values "
                    f"{distinct_cue_vals}."
                ),
            )

        val = distinct_cue_vals[0]
        if math.isclose(val, expected_val, rel_tol=rel_tol, abs_tol=abs_tol):
            return GradeResult(
                verdict="pass",
                score=1.0,
                grading_mode="numeric",
                matched_criteria=[expected],
                missing_criteria=[],
                rationale=f"Primary numeric value {val} matched expected {expected_val}.",
            )
        return GradeResult(
            verdict="fail",
            score=0.0,
            grading_mode="numeric",
            matched_criteria=[],
            missing_criteria=[expected],
            rationale=f"Primary numeric value {val} did not match expected {expected_val}.",
        )

    # 2. Without an explicit answer cue, require a single unambiguous non-negated,
    #    non-reference numeric value.
    standalone_matches = list(_STANDALONE_NUM_RE.finditer(cleaned_pred))
    if not standalone_matches:
        return GradeResult(
            verdict="fail",
            score=0.0,
            grading_mode="numeric",
            matched_criteria=[],
            missing_criteria=[expected],
            rationale="No numeric value found in prediction.",
        )

    non_negated: list[float] = []
    saw_negated_expected = False
    saw_reference_only = False
    for match in standalone_matches:
        val = float(match.group(1))
        if _is_reference_only_match(cleaned_pred, match.start(1), match.end(1)):
            saw_reference_only = True
            continue
        if _is_negated_match(cleaned_pred, match.start(1), match.end(1)):
            if math.isclose(val, expected_val, rel_tol=rel_tol, abs_tol=abs_tol):
                saw_negated_expected = True
            continue
        non_negated.append(val)

    if not non_negated:
        if saw_negated_expected:
            reason = f"Expected value {expected_val} appeared only in a negated context."
        elif saw_reference_only:
            reason = "Prediction contained only reference/expected values without a predicted result."
        else:
            reason = "All numeric values in prediction appeared in negated contexts."
        return GradeResult(
            verdict="fail",
            score=0.0,
            grading_mode="numeric",
            matched_criteria=[],
            missing_criteria=[expected],
            rationale=reason,
        )

    distinct_vals = _dedupe_floats(non_negated)

    if len(distinct_vals) > 1:
        return GradeResult(
            verdict="fail",
            score=0.0,
            grading_mode="numeric",
            matched_criteria=[],
            missing_criteria=[expected],
            rationale=(
                f"Prediction contained multiple ambiguous numbers {distinct_vals} "
                "without an explicit answer marker."
            ),
        )

    primary_val = distinct_vals[0]
    if math.isclose(primary_val, expected_val, rel_tol=rel_tol, abs_tol=abs_tol):
        return GradeResult(
            verdict="pass",
            score=1.0,
            grading_mode="numeric",
            matched_criteria=[expected],
            missing_criteria=[],
            rationale=f"Extracted numeric value {primary_val} matched expected {expected_val}.",
        )

    return GradeResult(
        verdict="fail",
        score=0.0,
        grading_mode="numeric",
        matched_criteria=[],
        missing_criteria=[expected],
        rationale=f"Extracted numeric value {primary_val} did not match expected {expected_val}.",
    )


def grade_rubric(
    prediction: str,
    expected: str,
    rubric: Sequence[str] | None = None,
    pass_threshold: float = 0.65,
    provider: BaseLLMProvider | None = None,
    seed: int | None = None,
    expect_abstention: bool = False,
) -> GradeResult:
    """Rubric-based grader supporting valid abstentions, criteria checks, and optional LLM judging."""
    if expects_abstention(expected, expect_abstention=expect_abstention):
        return _grade_expected_abstention(prediction, grading_mode="rubric")

    norm_pred = _normalize_text(prediction)
    if not norm_pred or contains_abstention_cue(norm_pred):
        criteria = list(rubric) if rubric else [expected]
        return GradeResult(
            verdict="fail",
            score=0.0,
            grading_mode="rubric",
            matched_criteria=[],
            missing_criteria=criteria,
            rationale="Model abstained or returned an empty response on an answerable query.",
        )

    criteria = [c.strip() for c in (rubric or []) if c.strip()]
    if not criteria:
        criteria = [
            tok
            for tok in re.findall(r"[a-z0-9_.]{3,}", expected.lower())
            if tok not in {"the", "and", "for", "with", "that", "from", "this"}
        ][:5] or [expected]

    matched: list[str] = []
    missing: list[str] = []
    for item in criteria:
        if _normalize_text(item) in norm_pred:
            matched.append(item)
        else:
            missing.append(item)

    det_score = len(matched) / len(criteria) if criteria else 0.0
    final_score = det_score
    rationale = (
        f"Matched {len(matched)}/{len(criteria)} rubric criteria "
        f"(score={det_score:.3f}, threshold={pass_threshold:.2f})."
    )

    if isinstance(provider, OpenAICompatibleProvider):
        judge_prompt = (
            f"Expected answer: {expected}\n"
            f"Rubric criteria: {json.dumps(criteria)}\n"
            f"Candidate answer: {prediction}\n"
            'Return JSON only: {"score": <float 0.0..1.0>, "rationale": "<short reason>"}'
        )
        try:
            resp = provider.complete(
                prompt=judge_prompt,
                system_prompt="You are a strict rubric evaluator. Output valid JSON only.",
                temperature=0.0,
                seed=seed,
            )
            parsed = json.loads(resp.text)
            llm_score = max(0.0, min(1.0, float(parsed["score"])))
            final_score = round((det_score + llm_score) / 2.0, 4)
            rationale = (
                f"Hybrid rubric score={final_score:.3f} "
                f"(deterministic={det_score:.3f}, llm_judge={llm_score:.3f}): "
                f"{parsed.get('rationale', '')}"
            ).strip()
        except Exception:  # noqa: BLE001
            pass

    verdict = "pass" if final_score >= pass_threshold else "fail"
    return GradeResult(
        verdict=verdict,
        score=round(final_score, 4),
        grading_mode="rubric",
        matched_criteria=matched,
        missing_criteria=missing,
        rationale=rationale,
    )


def grade_prediction(
    record: dict[str, Any],
    prediction: str,
    pass_threshold: float = 0.65,
    provider: BaseLLMProvider | None = None,
    seed: int | None = None,
) -> GradeResult:
    """Dispatch to the configured grading mode for a single evaluation record."""
    mode = str(record.get("grading_mode", "rubric")).strip().lower()
    expected = str(record.get("expected_answer", ""))
    exp_abstain = bool(record.get("expect_abstention", False))
    if mode == "exact":
        return grade_exact(prediction, expected, expect_abstention=exp_abstain)
    if mode == "numeric":
        return grade_numeric(prediction, expected, expect_abstention=exp_abstain)
    return grade_rubric(
        prediction=prediction,
        expected=expected,
        rubric=record.get("rubric"),
        pass_threshold=pass_threshold,
        provider=provider,
        seed=seed,
        expect_abstention=exp_abstain,
    )


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    positive_label: str = "pass",
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, and confusion matrix counts."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    total = len(y_true)
    if total == 0:
        return {
            "count": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "confusion_matrix": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        }

    tp = fp = tn = fn = 0
    correct = 0
    for truth, pred in zip(y_true, y_pred):
        if truth == pred:
            correct += 1
        if truth == positive_label and pred == positive_label:
            tp += 1
        elif truth != positive_label and pred == positive_label:
            fp += 1
        elif truth == positive_label and pred != positive_label:
            fn += 1
        else:
            tn += 1

    accuracy = correct / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "count": total,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def compute_cohens_kappa(
    rater_a: Sequence[str],
    rater_b: Sequence[str],
) -> float | None:
    """Compute Cohen's kappa agreement between two label sequences.

    Returns None when the input is empty or when expected chance agreement p_e equals 1.0
    (single-class degenerate marginals where 1 - p_e == 0 makes kappa undefined).
    """
    if len(rater_a) != len(rater_b):
        raise ValueError("Rater sequences must have equal length.")
    n = len(rater_a)
    if n == 0:
        return None

    observed_agreement = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n
    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    labels = set(counts_a) | set(counts_b)
    expected_agreement = sum(
        (counts_a[label] / n) * (counts_b[label] / n) for label in labels
    )

    denom = 1.0 - expected_agreement
    if math.isclose(denom, 0.0, abs_tol=1e-12):
        return None

    kappa = (observed_agreement - expected_agreement) / denom
    return round(kappa, 4)


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[low])
    weight = rank - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


def compute_latency_stats(latencies_ms: Sequence[float]) -> dict[str, float | int]:
    """Compute min, mean, median, p95, and max latency statistics in milliseconds."""
    if not latencies_ms:
        return {
            "count": 0,
            "min_ms": 0.0,
            "mean_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
        }

    ordered = sorted(float(v) for v in latencies_ms)
    return {
        "count": len(ordered),
        "min_ms": round(ordered[0], 3),
        "mean_ms": round(sum(ordered) / len(ordered), 3),
        "median_ms": round(_percentile(ordered, 50.0), 3),
        "p95_ms": round(_percentile(ordered, 95.0), 3),
        "max_ms": round(ordered[-1], 3),
    }


def evaluate_records(
    records: Sequence[dict[str, Any]],
    agent: RAGToolAgent,
    config: EvalConfig,
    qc_report: QCReport | None = None,
    dataset_sha256: str | None = None,
    kb_sha256: str | None = None,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Run live agent inference and/or fixed-candidate judge calibration and emit a run report."""
    random.seed(config.seed)

    sample_results: list[dict[str, Any]] = []
    latencies: list[float] = []
    human_labels: list[str] = []
    auto_labels_for_human: list[str] = []
    by_label_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)

    live_count = 0
    live_pass_count = 0
    calibration_count = 0
    unbound_human_verdicts = 0

    retrieval_checked = 0
    retrieval_hits = 0
    tool_total = 0
    tool_succeeded = 0

    for record in records:
        raw_candidate = record.get("candidate_response")
        has_fixed_candidate = isinstance(raw_candidate, str) and bool(raw_candidate.strip())

        if has_fixed_candidate:
            evaluation_type = "judge_calibration"
            calibration_count += 1
            prediction = raw_candidate.strip()
            agent_latency_ms: float | None = None
            retrieved_doc_ids: list[str] = []
            citations: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            steps: list[dict[str, Any]] = []
        else:
            evaluation_type = "live_agent"
            live_count += 1
            agent_res = agent.run(
                query=record["prompt"],
                top_k=config.top_k,
                seed=config.seed,
            )
            prediction = agent_res.answer
            agent_latency_ms = agent_res.total_latency_ms
            latencies.append(agent_latency_ms)
            retrieved_doc_ids = [d["doc_id"] for d in agent_res.retrieved_docs]
            citations = agent_res.citations
            tool_calls = agent_res.tool_calls
            steps = [s.to_dict() for s in agent_res.steps]

        grade = grade_prediction(
            record=record,
            prediction=prediction,
            pass_threshold=config.pass_threshold,
            provider=agent.provider,
            seed=config.seed,
        )

        if evaluation_type == "live_agent" and grade.verdict == "pass":
            live_pass_count += 1

        expected_docs = record.get("expected_doc_ids") or []
        retrieval_hit: bool | None = None
        if evaluation_type == "live_agent" and expected_docs:
            retrieval_checked += 1
            retrieval_hit = any(doc_id in retrieved_doc_ids for doc_id in expected_docs)
            if retrieval_hit:
                retrieval_hits += 1

        for call in tool_calls:
            tool_total += 1
            if call.get("status") == "ok":
                tool_succeeded += 1

        # Strictly bind human_verdict comparisons to fixed candidate responses.
        human_verdict = record.get("human_verdict")
        if human_verdict in {"pass", "fail"}:
            if has_fixed_candidate:
                human_labels.append(human_verdict)
                auto_labels_for_human.append(grade.verdict)
            else:
                unbound_human_verdicts += 1

        entry = {
            "id": record["id"],
            "evaluation_type": evaluation_type,
            "label": record["label"],
            "prompt": record["prompt"],
            "expected_answer": record["expected_answer"],
            "expect_abstention": bool(record.get("expect_abstention", False)),
            "prediction": prediction,
            "grading_mode": grade.grading_mode,
            "auto_verdict": grade.verdict,
            "auto_score": grade.score,
            "human_verdict": human_verdict if has_fixed_candidate else None,
            "rationale": grade.rationale,
            "matched_criteria": grade.matched_criteria,
            "missing_criteria": grade.missing_criteria,
            "retrieved_doc_ids": retrieved_doc_ids,
            "retrieval_hit": retrieval_hit,
            "citations": citations,
            "tool_calls": tool_calls,
            "latency_ms": round(agent_latency_ms, 3) if agent_latency_ms is not None else None,
            "steps": steps,
        }
        sample_results.append(entry)
        by_label_bucket[record["label"]].append(entry)

    total_evaluated = len(sample_results)
    auto_pass_count = sum(1 for item in sample_results if item["auto_verdict"] == "pass")
    auto_pass_rate = round(auto_pass_count / total_evaluated, 4) if total_evaluated else 0.0
    live_pass_rate = round(live_pass_count / live_count, 4) if live_count else None

    cls_metrics = compute_classification_metrics(
        y_true=human_labels,
        y_pred=auto_labels_for_human,
        positive_label="pass",
    )
    kappa = compute_cohens_kappa(auto_labels_for_human, human_labels)

    by_label_summary: dict[str, dict[str, Any]] = {}
    for label, items in sorted(by_label_bucket.items()):
        passed_in_label = sum(1 for x in items if x["auto_verdict"] == "pass")
        live_latencies = [x["latency_ms"] for x in items if x["latency_ms"] is not None]
        by_label_summary[label] = {
            "count": len(items),
            "auto_pass_rate": round(passed_in_label / len(items), 4),
            "mean_latency_ms": (
                round(sum(live_latencies) / len(live_latencies), 3)
                if live_latencies
                else None
            ),
        }

    ds_hash = dataset_sha256 or compute_sha256_json(list(records))
    kb_hash = kb_sha256 or compute_kb_fingerprint(agent)

    now = datetime.now(timezone.utc)
    short_hash = ds_hash[:8]
    run_uid = uuid.uuid4().hex[:8]
    run_id = f"eval_{now.strftime('%Y%m%dT%H%M%SZ')}_seed{config.seed}_{short_hash}_{run_uid}"

    artifact: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": now.isoformat(),
        "config": asdict(config),
        "fingerprints": {
            "dataset_sha256": ds_hash,
            "kb_sha256": kb_hash,
        },
        "qc_summary": qc_report.to_dict(include_records=False) if qc_report else None,
        "metrics": {
            "total_evaluated": total_evaluated,
            "live_agent_evaluated": live_count,
            "calibration_evaluated": calibration_count,
            "auto_pass_count": auto_pass_count,
            "auto_pass_rate": auto_pass_rate,
            "live_agent_pass_count": live_pass_count,
            "live_agent_pass_rate": live_pass_rate,
            "judge_vs_human": {
                **cls_metrics,
                "cohens_kappa": kappa,
                "unbound_human_verdicts_ignored": unbound_human_verdicts,
            },
            "latency_ms": compute_latency_stats(latencies),
            "retrieval_hit_rate": (
                round(retrieval_hits / retrieval_checked, 4)
                if retrieval_checked > 0
                else None
            ),
            "tool_calls": {
                "total": tool_total,
                "succeeded": tool_succeeded,
                "success_rate": (
                    round(tool_succeeded / tool_total, 4) if tool_total > 0 else None
                ),
            },
            "by_label": by_label_summary,
        },
        "results": sample_results,
    }

    if save_artifact:
        run_dir = Path(config.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        out_path = run_dir / f"{run_id}.json"
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(artifact, handle, indent=2)
        artifact["artifact_path"] = str(out_path)

    return artifact


def run_evaluation_pipeline(
    config: EvalConfig,
    save_artifact: bool = True,
    max_imbalance_ratio: float = 3.0,
) -> dict[str, Any]:
    """End-to-end helper: run dataset QC, initialize RAG agent, evaluate, and save artifact."""
    qc_report = run_qc_file(config.dataset_path, max_imbalance_ratio=max_imbalance_ratio)
    provider = build_provider(config.provider, model=config.model)
    effective_config = EvalConfig(
        dataset_path=config.dataset_path,
        kb_path=config.kb_path,
        provider=provider.name,
        model=provider.model,
        retrieval_mode=config.retrieval_mode,
        top_k=config.top_k,
        seed=config.seed,
        pass_threshold=config.pass_threshold,
        run_dir=config.run_dir,
    )
    agent = RAGToolAgent.from_kb_file(
        kb_path=effective_config.kb_path,
        provider=provider,
        retrieval_mode=effective_config.retrieval_mode,
    )
    return evaluate_records(
        records=qc_report.valid_records,
        agent=agent,
        config=effective_config,
        qc_report=qc_report,
        dataset_sha256=compute_sha256_file(effective_config.dataset_path),
        kb_sha256=compute_sha256_file(effective_config.kb_path),
        save_artifact=save_artifact,
    )


def evaluate_in_memory(
    records: Sequence[Any],
    agent: RAGToolAgent,
    seed: int = 42,
    top_k: int = 3,
    pass_threshold: float = 0.65,
    max_imbalance_ratio: float = 3.0,
    save_artifact: bool = False,
    run_dir: str = "runs",
) -> dict[str, Any]:
    """Run QC + evaluation on an in-memory sequence of record objects (used by the REST API)."""
    qc_report = run_qc_records(records, max_imbalance_ratio=max_imbalance_ratio)
    config = EvalConfig(
        dataset_path="<in-memory>",
        kb_path="<loaded>",
        provider=agent.provider.name,
        model=agent.provider.model,
        retrieval_mode=agent.retriever.mode,
        top_k=top_k,
        seed=seed,
        pass_threshold=pass_threshold,
        run_dir=run_dir,
    )
    return evaluate_records(
        records=qc_report.valid_records,
        agent=agent,
        config=config,
        qc_report=qc_report,
        save_artifact=save_artifact,
    )
