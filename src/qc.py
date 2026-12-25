"""JSONL dataset validator and quality-control pipeline for LLM evaluations."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

VALID_GRADING_MODES = {"exact", "numeric", "rubric"}
VALID_HUMAN_VERDICTS = {"pass", "fail"}
REQUIRED_FIELDS = ("id", "prompt", "expected_answer", "label")


@dataclass
class QCIssue:
    """Single quality-control anomaly discovered during dataset validation."""

    line_number: int
    record_id: str | None
    issue_type: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_number": self.line_number,
            "record_id": self.record_id,
            "issue_type": self.issue_type,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass
class QCReport:
    """Structured dataset quality-control summary and valid record payload."""

    total_lines: int
    valid_count: int
    invalid_count: int
    passed: bool
    summary: dict[str, int]
    label_distribution: dict[str, int]
    imbalance_ratio: float | None
    issues: list[QCIssue] = field(default_factory=list)
    valid_records: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self, include_records: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "total_lines": self.total_lines,
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "passed": self.passed,
            "summary": dict(self.summary),
            "label_distribution": dict(self.label_distribution),
            "imbalance_ratio": self.imbalance_ratio,
            "issues": [issue.to_dict() for issue in self.issues],
        }
        if include_records:
            payload["valid_records"] = list(self.valid_records)
        return payload


def normalize_prompt(prompt: str) -> str:
    """Normalize prompt text to detect exact and whitespace/case near-duplicates."""
    return " ".join(prompt.strip().lower().split())


def _validate_parsed_record(
    record: Any,
    line_number: int,
    seen_ids: dict[str, int],
    seen_prompts: dict[str, int],
) -> tuple[dict[str, Any] | None, list[QCIssue]]:
    issues: list[QCIssue] = []

    if not isinstance(record, dict):
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=None,
                issue_type="malformed_json",
                severity="error",
                message=f"Expected JSON object, got {type(record).__name__}.",
            )
        )
        return None, issues

    # Validate 'id' strictly as a non-empty string; flag non-string/numeric IDs cleanly.
    raw_id = record.get("id")
    record_id: str | None = None
    if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=None,
                issue_type="missing_field",
                severity="error",
                message="Record is missing required field 'id'.",
            )
        )
    elif not isinstance(raw_id, str):
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=None,
                issue_type="invalid_value",
                severity="error",
                message=(
                    f"Field 'id' must be a non-empty string, got {type(raw_id).__name__}."
                ),
            )
        )
    else:
        record_id = raw_id.strip()

    # Validate 'label' as a non-empty string.
    raw_label = record.get("label")
    label_val: str | None = None
    if raw_label is None or (isinstance(raw_label, str) and not raw_label.strip()):
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=record_id,
                issue_type="missing_label",
                severity="error",
                message="Record is missing a non-empty 'label' field.",
            )
        )
    elif not isinstance(raw_label, str):
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=record_id,
                issue_type="invalid_value",
                severity="error",
                message=(
                    f"Field 'label' must be a non-empty string, got {type(raw_label).__name__}."
                ),
            )
        )
    else:
        label_val = raw_label.strip()

    # Validate 'prompt' as a non-empty string.
    raw_prompt = record.get("prompt")
    prompt_val: str | None = None
    if raw_prompt is None or (isinstance(raw_prompt, str) and not raw_prompt.strip()):
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=record_id,
                issue_type="missing_field",
                severity="error",
                message="Record is missing required field 'prompt'.",
            )
        )
    elif not isinstance(raw_prompt, str):
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=record_id,
                issue_type="invalid_value",
                severity="error",
                message=(
                    f"Field 'prompt' must be a non-empty string, got {type(raw_prompt).__name__}."
                ),
            )
        )
    else:
        prompt_val = raw_prompt.strip()

    # Validate 'expected_answer' as a non-empty string or numeric value (excluding bool).
    raw_expected = record.get("expected_answer")
    expected_val: str | None = None
    if raw_expected is None or (isinstance(raw_expected, str) and not raw_expected.strip()):
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=record_id,
                issue_type="missing_field",
                severity="error",
                message="Record is missing required field 'expected_answer'.",
            )
        )
    elif isinstance(raw_expected, bool) or not isinstance(raw_expected, (str, int, float)):
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=record_id,
                issue_type="invalid_value",
                severity="error",
                message=(
                    "Field 'expected_answer' must be a string or number, "
                    f"got {type(raw_expected).__name__}."
                ),
            )
        )
    else:
        expected_val = str(raw_expected).strip()

    grading_mode = record.get("grading_mode", "rubric")
    if not isinstance(grading_mode, str) or grading_mode.strip().lower() not in VALID_GRADING_MODES:
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=record_id,
                issue_type="invalid_value",
                severity="error",
                message=(
                    f"Invalid grading_mode '{grading_mode}'. "
                    f"Expected one of {sorted(VALID_GRADING_MODES)}."
                ),
            )
        )

    if "human_verdict" in record and record["human_verdict"] is not None:
        hv = record["human_verdict"]
        if not isinstance(hv, str) or hv.strip().lower() not in VALID_HUMAN_VERDICTS:
            issues.append(
                QCIssue(
                    line_number=line_number,
                    record_id=record_id,
                    issue_type="invalid_value",
                    severity="error",
                    message=(
                        f"Invalid human_verdict '{hv}'. "
                        f"Expected one of {sorted(VALID_HUMAN_VERDICTS)}."
                    ),
                )
            )

    if "candidate_response" in record and record["candidate_response"] is not None:
        cand = record["candidate_response"]
        if not isinstance(cand, str) or not cand.strip():
            issues.append(
                QCIssue(
                    line_number=line_number,
                    record_id=record_id,
                    issue_type="invalid_value",
                    severity="error",
                    message="Field 'candidate_response' must be a non-empty string when provided.",
                )
            )

    if "expect_abstention" in record and record["expect_abstention"] is not None:
        if not isinstance(record["expect_abstention"], bool):
            issues.append(
                QCIssue(
                    line_number=line_number,
                    record_id=record_id,
                    issue_type="invalid_value",
                    severity="error",
                    message="Field 'expect_abstention' must be a boolean when provided.",
                )
            )

    if "rubric" in record and record["rubric"] is not None:
        rubric = record["rubric"]
        if not isinstance(rubric, list) or not all(isinstance(item, str) for item in rubric):
            issues.append(
                QCIssue(
                    line_number=line_number,
                    record_id=record_id,
                    issue_type="invalid_value",
                    severity="error",
                    message="Field 'rubric' must be a list of strings when provided.",
                )
            )

    if "expected_doc_ids" in record and record["expected_doc_ids"] is not None:
        doc_ids = record["expected_doc_ids"]
        if not isinstance(doc_ids, list) or not all(isinstance(item, str) for item in doc_ids):
            issues.append(
                QCIssue(
                    line_number=line_number,
                    record_id=record_id,
                    issue_type="invalid_value",
                    severity="error",
                    message="Field 'expected_doc_ids' must be a list of strings when provided.",
                )
            )

    if record_id is not None and record_id in seen_ids:
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=record_id,
                issue_type="duplicate_id",
                severity="error",
                message=f"Duplicate id '{record_id}' (first seen at line {seen_ids[record_id]}).",
            )
        )

    norm_prompt = normalize_prompt(prompt_val) if prompt_val else ""
    if norm_prompt and norm_prompt in seen_prompts:
        issues.append(
            QCIssue(
                line_number=line_number,
                record_id=record_id,
                issue_type="duplicate_prompt",
                severity="error",
                message=(
                    f"Duplicate prompt detected (first seen at line {seen_prompts[norm_prompt]})."
                ),
            )
        )

    if issues or record_id is None or prompt_val is None or expected_val is None or label_val is None:
        return None, issues

    seen_ids[record_id] = line_number
    seen_prompts[norm_prompt] = line_number

    cleaned = dict(record)
    cleaned["id"] = record_id
    cleaned["prompt"] = prompt_val
    cleaned["expected_answer"] = expected_val
    cleaned["label"] = label_val
    cleaned["grading_mode"] = str(record.get("grading_mode", "rubric")).strip().lower()
    if "human_verdict" in cleaned and cleaned["human_verdict"] is not None:
        cleaned["human_verdict"] = str(cleaned["human_verdict"]).strip().lower()
    if "candidate_response" in cleaned and cleaned["candidate_response"] is not None:
        cleaned["candidate_response"] = str(cleaned["candidate_response"]).strip()
    return cleaned, []


def _finalize_report(
    total_lines: int,
    valid_records: list[dict[str, Any]],
    issues: list[QCIssue],
    max_imbalance_ratio: float,
) -> QCReport:
    label_counts = Counter(rec["label"] for rec in valid_records)
    imbalance_ratio: float | None = None

    if len(label_counts) >= 2:
        max_count = max(label_counts.values())
        min_count = min(label_counts.values())
        imbalance_ratio = round(max_count / min_count, 3)
        if imbalance_ratio > max_imbalance_ratio:
            issues.append(
                QCIssue(
                    line_number=0,
                    record_id=None,
                    issue_type="class_imbalance",
                    severity="warning",
                    message=(
                        f"Class imbalance ratio {imbalance_ratio:.3f} exceeds "
                        f"threshold {max_imbalance_ratio:.3f} "
                        f"(distribution: {dict(sorted(label_counts.items()))})."
                    ),
                )
            )
    elif len(label_counts) == 1:
        imbalance_ratio = 1.0

    summary_keys = (
        "malformed_json",
        "missing_label",
        "missing_field",
        "duplicate_prompt",
        "duplicate_id",
        "invalid_value",
        "class_imbalance",
    )
    issue_counts = Counter(issue.issue_type for issue in issues)
    summary = {key: issue_counts.get(key, 0) for key in summary_keys}

    valid_count = len(valid_records)
    invalid_count = total_lines - valid_count
    passed = len(issues) == 0 and valid_count > 0

    return QCReport(
        total_lines=total_lines,
        valid_count=valid_count,
        invalid_count=invalid_count,
        passed=passed,
        summary=summary,
        label_distribution=dict(sorted(label_counts.items())),
        imbalance_ratio=imbalance_ratio,
        issues=issues,
        valid_records=valid_records,
    )


def run_qc_lines(
    lines: Iterable[str],
    max_imbalance_ratio: float = 3.0,
) -> QCReport:
    """Validate an iterable of raw JSONL lines and return a structured QCReport."""
    issues: list[QCIssue] = []
    valid_records: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    seen_prompts: dict[str, int] = {}
    total_lines = 0

    for line_number, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        total_lines += 1
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            issues.append(
                QCIssue(
                    line_number=line_number,
                    record_id=None,
                    issue_type="malformed_json",
                    severity="error",
                    message=f"Malformed JSON: {exc.msg} (column {exc.colno}).",
                )
            )
            continue

        cleaned, rec_issues = _validate_parsed_record(
            parsed, line_number, seen_ids, seen_prompts
        )
        if rec_issues:
            issues.extend(rec_issues)
        elif cleaned is not None:
            valid_records.append(cleaned)

    return _finalize_report(total_lines, valid_records, issues, max_imbalance_ratio)


def run_qc_records(
    records: Sequence[Any],
    max_imbalance_ratio: float = 3.0,
) -> QCReport:
    """Validate a sequence of in-memory record dictionaries."""
    issues: list[QCIssue] = []
    valid_records: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    seen_prompts: dict[str, int] = {}

    for idx, record in enumerate(records, start=1):
        cleaned, rec_issues = _validate_parsed_record(
            record, idx, seen_ids, seen_prompts
        )
        if rec_issues:
            issues.extend(rec_issues)
        elif cleaned is not None:
            valid_records.append(cleaned)

    return _finalize_report(len(records), valid_records, issues, max_imbalance_ratio)


def run_qc_file(
    dataset_path: str | Path,
    max_imbalance_ratio: float = 3.0,
) -> QCReport:
    """Read a JSONL file from disk and run the full quality-control pipeline."""
    path = Path(dataset_path)
    with path.open("r", encoding="utf-8") as handle:
        return run_qc_lines(handle, max_imbalance_ratio=max_imbalance_ratio)
