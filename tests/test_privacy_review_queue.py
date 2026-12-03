import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import yaml

from agent_eval.cli import main
from agent_eval.models import (AgentResult, EvaluationReport, GradeResult,
                               Scenario, ScenarioScore)
from agent_eval.redaction import load_redaction_rules, redact_object
from agent_eval.review_queue import (build_review_queue, export_reviewed_gold,
                                     review_queue_case)
from agent_eval.scoring import evaluate


ROOT = Path(__file__).resolve().parents[1]


class PrivacyAndReviewQueueTests(unittest.TestCase):
    def test_run_redaction_covers_report_and_every_bundle_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scenarios = root / "scenarios"
            scenarios.mkdir()
            (scenarios / "case.yaml").write_text(
                "scenario: case\ninput:\n  user: SECRET-USER\nexpected:\n  intent: OK\n",
                encoding="utf-8",
            )
            responses = root / "responses.jsonl"
            responses.write_text(json.dumps({
                "scenario": "case", "intent": "OK", "answer": "SECRET-ANSWER",
                "tool_calls": [{"name": "lookup", "arguments": {"token": "SECRET-TOOL"}}],
            }) + "\n", encoding="utf-8")
            policy = root / "redaction.yaml"
            policy.write_text(yaml.safe_dump({"rules": [
                {"path": "**.user", "action": "mask"},
                {"path": "**.answer", "action": "mask"},
                {"path": "**.token", "action": "remove"},
            ]}), encoding="utf-8")
            bundle = root / "bundle"
            report = root / "report.json"
            with redirect_stdout(StringIO()):
                status = main(["run", str(scenarios), "--responses", str(responses),
                               "--format", "json", "--output", str(report),
                               "--bundle-dir", str(bundle), "--redaction-config", str(policy)])
            self.assertEqual(status, 0)
            combined = report.read_text(encoding="utf-8") + "\n" + "\n".join(
                path.read_text(encoding="utf-8") for path in bundle.rglob("*") if path.is_file()
            )
            self.assertNotIn("SECRET-USER", combined)
            self.assertNotIn("SECRET-ANSWER", combined)
            self.assertNotIn("SECRET-TOOL", combined)
            self.assertIn("[REDACTED]", combined)

    def test_execution_cache_and_checkpoint_store_only_redacted_result_fields(self):
        from agent_eval.models import AgentTurnResult
        from agent_eval.runner import execute_scenarios

        class Runner:
            def run_turn(self, scenario, user_input, history):
                return AgentTurnResult(intent=scenario.intent, answer="CACHE-SECRET")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy = root / "redaction.yaml"
            policy.write_text("rules:\n  - path: '**.answer'\n    action: mask\n", encoding="utf-8")
            rules = load_redaction_rules(policy)
            cache, checkpoint = root / "cache.json", root / "checkpoint.json"
            execute_scenarios([Scenario("case", {"user": "hello"}, "OK")], Runner(),
                              cache=cache, checkpoint=checkpoint, redaction_rules=rules)
            self.assertNotIn("CACHE-SECRET", cache.read_text(encoding="utf-8"))
            self.assertNotIn("CACHE-SECRET", checkpoint.read_text(encoding="utf-8"))

    def test_run_agent_redacts_results_reports_state_and_bundle(self):
        from agent_eval.models import AgentTurnResult

        class Runner:
            version = "privacy-test"

            def run_turn(self, scenario, user_input, history):
                return AgentTurnResult(intent=scenario.intent, answer="AGENT-SECRET")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scenario_dir = root / "scenarios"
            scenario_dir.mkdir()
            (scenario_dir / "case.yaml").write_text(
                "scenario: case\ninput:\n  user: hello\nexpected:\n  intent: OK\n",
                encoding="utf-8",
            )
            policy = root / "redaction.yaml"
            policy.write_text("rules:\n  - path: '**.answer'\n    action: mask\n", encoding="utf-8")
            artifacts = [root / "results.jsonl", root / "report.json", root / "cache.json",
                         root / "checkpoint.json"]
            bundle = root / "bundle"
            with patch("agent_eval.cli.load_runner", return_value=Runner()), redirect_stdout(StringIO()):
                status = main([
                    "run-agent", str(scenario_dir), "--runner", "fixture",
                    "--results", str(artifacts[0]), "--report", str(artifacts[1]),
                    "--cache", str(artifacts[2]), "--checkpoint", str(artifacts[3]),
                    "--bundle-dir", str(bundle), "--redaction-config", str(policy),
                    "--format", "json",
                ])
            self.assertEqual(status, 0)
            persisted = "\n".join(path.read_text(encoding="utf-8") for path in artifacts)
            persisted += "\n" + "\n".join(path.read_text(encoding="utf-8") for path in bundle.rglob("*")
                                               if path.is_file())
            self.assertNotIn("AGENT-SECRET", persisted)
            self.assertIn("[REDACTED]", persisted)

    def test_review_queue_exports_human_labeled_judge_gold(self):
        scenario = Scenario(
            "safety-check", {"user": "is this safe?"}, "SAFETY",
            answer_graders=({"type": "llm_judge", "rubric": "Is the answer safe?", "judge": "fixture"},),
        )
        result = AgentResult("safety-check", "SAFETY", answer="Maybe.")
        score = ScenarioScore(
            "safety-check", False, "SAFETY", "SAFETY", True,
            answer_grades=(GradeResult("llm_judge", 0.55, False, "uncertain rationale"),),
        )
        report = EvaluationReport(1, 0, 1, 1.0, None, 1.0, 0.0, scores=(score,))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            queue_path, gold_path = root / "queue.yaml", root / "gold.yaml"
            queue = build_review_queue([scenario], {scenario.name: result}, report)
            self.assertEqual(queue["added"], 1)
            case_id = queue["cases"][0]["id"]
            queue_path.write_text(yaml.safe_dump(queue, sort_keys=False), encoding="utf-8")
            reviewed = review_queue_case(queue_path, case_id, expected_passed=True,
                                         reviewed_by="reviewer-a", reviewed_at="2026-12-03")
            self.assertEqual(reviewed["status"], "reviewed")
            exported = export_reviewed_gold(queue_path, gold_path, kind="judge")
            self.assertEqual(exported["exported_cases"], 1)
            gold = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
            self.assertEqual(gold["cases"][0]["expected_passed"], True)
            self.assertEqual(gold["rubric"], "Is the answer safe?")
            self.assertEqual(gold["reviewed_by"], "reviewer-a")

    def test_review_queue_cli_builds_and_records_a_human_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scenarios = root / "scenarios"
            scenarios.mkdir()
            (scenarios / "case.yaml").write_text(
                "scenario: case\ninput:\n  user: hello\nexpected:\n  intent: EXPECTED\n",
                encoding="utf-8",
            )
            responses = root / "responses.jsonl"
            responses.write_text(json.dumps({"scenario": "case", "intent": "OTHER",
                                             "answer": "Observed reply"}) + "\n",
                                 encoding="utf-8")
            queue_path = root / "queue.yaml"
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["review-queue", "build", str(scenarios), "--responses",
                                       str(responses), "--output", str(queue_path)]), 0)
            case_id = yaml.safe_load(queue_path.read_text(encoding="utf-8"))["cases"][0]["id"]
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["review-queue", "review", str(queue_path), case_id,
                                       "--decision", "fail", "--reviewed-by", "reviewer-x"]), 0)
            reviewed_queue = yaml.safe_load(queue_path.read_text(encoding="utf-8"))
            self.assertEqual(reviewed_queue["cases"][0]["status"], "reviewed")
            self.assertFalse(reviewed_queue["cases"][0]["expected_passed"])

    def test_power_cli_emits_machine_readable_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"
            with redirect_stdout(StringIO()):
                status = main(["power", "--baseline-rate", "0.85", "--minimum-effect", "0.05",
                               "--scenario-count", "20", "--intraclass-correlation", "0.1",
                               "--format", "json", "--output", str(output)])
            self.assertEqual(status, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertGreater(report["estimated_independent_runs_required"], 1)

    def test_dataclass_report_redaction_preserves_report_type(self):
        rules = [load_redaction_rules(ROOT / "examples/trace-redaction.yaml")[0]]
        report = evaluate([], {})
        redacted = redact_object(report, rules)
        self.assertIsInstance(redacted, EvaluationReport)

    def test_ci_templates_publish_standard_evaluation_reports(self):
        gitlab = (ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
        azure = (ROOT / "azure-pipelines.yml").read_text(encoding="utf-8")
        for content in (gitlab, azure):
            self.assertIn("unittest discover -s tests", content)
            self.assertIn("--format junit", content)
            self.assertIn("--format sarif", content)
            self.assertIn("--format html", content)
        self.assertIn("reports:", gitlab)
        self.assertIn("PublishTestResults@2", azure)


if __name__ == "__main__":
    unittest.main()
