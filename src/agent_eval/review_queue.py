"""Human review queue for uncertain grader outcomes and newly observed failures."""

from __future__ import annotations

from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

import yaml

from agent_eval.models import AgentResult, EvaluationReport, Scenario


class ReviewQueueError(ValueError):
    """Raised for invalid review queue data or operations."""


def build_review_queue(
    scenarios: list[Scenario], results: dict[str, AgentResult], report: EvaluationReport, *,
    low: float = 0.4, high: float = 0.7, existing: Path | None = None,
) -> dict[str, Any]:
    if not 0 <= low < high <= 1:
        raise ReviewQueueError("uncertainty bounds must satisfy 0 <= low < high <= 1")
    existing_doc = _read_queue(existing) if existing and existing.exists() else {"cases": []}
    cases = list(existing_doc.get("cases", []))
    seen = {case.get("id") for case in cases if isinstance(case, dict)}
    added = 0
    score_by_scenario = {score.scenario: score for score in report.scores}
    for scenario in scenarios:
        result = results.get(scenario.name)
        if result is None or not result.answer:
            continue
        score = score_by_scenario.get(scenario.name)
        if score is None:
            continue
        grades_by_name = {grade.grader: grade for grade in score.answer_grades}
        grades = [(config, grades_by_name[config.get("type")])
                  for config in scenario.answer_graders if config.get("type") in grades_by_name]
        failed = not score.passed
        uncertain = any(low <= float(grade.score) <= high for _, grade in grades)
        disagreement = len({grade.passed for _, grade in grades}) > 1
        if not (failed or uncertain or disagreement):
            continue
        for grader_config, grade in (grades or [({}, None)]):
            evidence = grader_config.get("evidence")
            rubric = grader_config.get("rubric")
            judge = grader_config.get("judge")
            # Keep failures without a grade in the queue for diagnosis, but only
            # export cases with the inputs required by the selected gold format.
            stable = json.dumps({"scenario": scenario.name, "answer": result.answer,
                                 "grader": grader_config.get("type", "scenario_failure")},
                                sort_keys=True, ensure_ascii=False)
            digest = sha256(stable.encode("utf-8")).hexdigest()[:12]
            case_id = f"{_slug(scenario.name)}-{digest}"
            if case_id in seen:
                continue
            predicted = grade.passed if grade is not None else None
            cases.append({
                "id": case_id,
                "status": "pending",
                "source_scenario": scenario.name,
                "reason": "grader_disagreement" if disagreement else
                          "borderline_score" if uncertain else "scenario_failure",
                "grader": grader_config.get("type"),
                "judge": judge,
                "rubric": rubric,
                "grader_config": grader_config,
                "input": scenario.input,
                "answer": result.answer,
                "evidence": evidence,
                "predicted_passed": predicted,
                "predicted_score": float(grade.score) if grade is not None else None,
                "predicted_feedback": grade.feedback if grade is not None else None,
                "expected_passed": None,
            })
            seen.add(case_id)
            added += 1
    return {"schema_version": 1, "cases": cases, "added": added,
            "pending": sum(case.get("status") == "pending" for case in cases),
            "reviewed": sum(case.get("status") == "reviewed" for case in cases)}


def review_queue_case(
    path: Path, case_id: str, *, expected_passed: bool, reviewed_by: str,
    reviewed_at: str | None = None, notes: str = "",
) -> dict[str, Any]:
    if not isinstance(expected_passed, bool):
        raise ReviewQueueError("review decision must be pass or fail")
    if not reviewed_by.strip():
        raise ReviewQueueError("reviewer must be a non-empty identifier")
    when = reviewed_at or date.today().isoformat()
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", when):
            raise ValueError("not an extended ISO date")
        date.fromisoformat(when)
    except ValueError as exc:
        raise ReviewQueueError("review date must use YYYY-MM-DD") from exc
    queue = _read_queue(path)
    case = next((item for item in queue["cases"] if item["id"] == case_id), None)
    if case is None:
        raise ReviewQueueError(f"unknown review case {case_id!r}")
    case.update({"status": "reviewed", "expected_passed": expected_passed,
                 "reviewed_by": reviewed_by.strip(), "reviewed_at": when, "review_notes": notes})
    _write_queue(path, queue)
    return case


def export_reviewed_gold(path: Path, output: Path, *, kind: str = "judge") -> dict[str, Any]:
    if kind not in {"judge", "evidence"}:
        raise ReviewQueueError("gold-set kind must be judge or evidence")
    queue = _read_queue(path)
    reviewed = [case for case in queue["cases"] if case.get("status") == "reviewed"]
    if kind == "judge":
        usable = [case for case in reviewed if isinstance(case.get("rubric"), (str, dict)) and case.get("rubric")]
        if not usable:
            raise ReviewQueueError("no reviewed cases with a rubric are available for judge calibration")
        rubrics = {json.dumps(case["rubric"], sort_keys=True) for case in usable}
        if len(rubrics) > 1:
            raise ReviewQueueError("reviewed cases use different rubrics; export separate judge gold sets")
        document = {
            "gold_set": output.stem,
            "reviewed_by": _reviewer_summary(usable),
            "reviewed_at": max(case["reviewed_at"] for case in usable),
            "rubric": usable[0]["rubric"],
            "cases": [{"id": case["id"], "input": case["input"], "answer": case["answer"],
                       "expected_passed": case["expected_passed"]} for case in usable],
        }
    else:
        usable = [case for case in reviewed if case.get("evidence") is not None]
        if not usable:
            raise ReviewQueueError("no reviewed cases with evidence are available for grounding calibration")
        reviewers = sorted({case["reviewed_by"] for case in usable})
        dates = sorted({case["reviewed_at"] for case in usable})
        configs = [case.get("grader_config", {}) for case in usable]
        normalized_configs = {
            json.dumps({key: value for key, value in config.items()
                        if key not in {"type", "evidence", "judge", "rubric"}}, sort_keys=True)
            for config in configs
        }
        if len(normalized_configs) > 1:
            raise ReviewQueueError("reviewed evidence cases use different grader settings; export separate gold sets")
        grader_config = {
            key: value for key, value in configs[0].items()
            if key not in {"type", "evidence", "judge", "rubric"}
        }
        document = {
            "gold_set": output.stem,
            "reviewed_by": reviewers[0] if len(reviewers) == 1 else "multiple reviewers",
            "reviewed_at": dates[-1],
            "grader": grader_config,
            "cases": [{"id": case["id"], "answer": case["answer"], "evidence": case["evidence"],
                       "expected_passed": case["expected_passed"]} for case in usable],
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {"output": str(output), "kind": kind, "exported_cases": len(usable),
            "excluded_reviewed_cases": len(reviewed) - len(usable)}


def _reviewer_summary(cases: list[dict[str, Any]]) -> str:
    reviewers = sorted({case["reviewed_by"] for case in cases})
    return reviewers[0] if len(reviewers) == 1 else "multiple reviewers"


def _read_queue(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ReviewQueueError(f"could not read review queue {path}: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1 or not isinstance(value.get("cases"), list):
        raise ReviewQueueError("review queue must use schema_version 1 and contain a cases list")
    if any(not isinstance(case, dict) or not isinstance(case.get("id"), str) for case in value["cases"]):
        raise ReviewQueueError("each review queue case must be a mapping with an id")
    return value


def _write_queue(path: Path, queue: dict[str, Any]) -> None:
    queue["pending"] = sum(case.get("status") == "pending" for case in queue["cases"])
    queue["reviewed"] = sum(case.get("status") == "reviewed" for case in queue["cases"])
    path.write_text(yaml.safe_dump(queue, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-") or "scenario"
