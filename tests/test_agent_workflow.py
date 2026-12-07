from pathlib import Path
from shutil import copyfile
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts.agent_workflow import FINAL_HEADINGS, FIXED_INPUTS, Workflow, WorkflowError, write_json
from scripts import workflow_ticket_pilot as pilot


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "TASK.md").write_text(
            "- Task ID `WF-TEST`\n- Run ID `pilot`\n- Input version `" + "a" * 40
            + "`\n- Max fixes `1`\n- Wall budget seconds `300`\n", encoding="utf-8")
        (self.root / "PLAN.md").write_text("# Plan\nTest one change.\n", encoding="utf-8")
        agents = self.root / ".codex" / "agents"
        agents.mkdir(parents=True)
        for role in ("planner", "executor", "critic"):
            (agents / f"{role}.toml").write_text(
                f'name = "{role}"\ndescription = "test"\ndeveloper_instructions = "test"\n', encoding="utf-8")
        self.wf = Workflow.initialize(self.root)
        self.run = self.wf.run_dir
        (self.root / self.run).mkdir(parents=True)
        self.data = self.run / "output.txt"
        (self.root / self.data).write_text("repaired\n", encoding="utf-8")

    def review(self, filename, *, stage="run", verdict="PASS", producer="executor/E",
               reviewer="critic/C", issue="F-1"):
        subjects = ("TASK.md", "PLAN.md") if stage == "plan" else (self.data.as_posix(),)
        path = self.run / filename
        write_json(self.root / path, {**self.wf.context(), "stage": stage, "verdict": verdict,
                                     "producer": producer, "reviewer": reviewer, "feedback_id": issue,
                                     "checks": ["verify artifact"],
                                     "plan_sha256": self.wf.artifact("PLAN.md")["sha256"],
                                     "subjects": {p: self.wf.artifact(p)["sha256"] for p in subjects}})
        return path

    def plan(self):
        self.wf.approve_plan(self.review("plan.json", stage="plan", producer="planner/P"))

    def issue(self, feedback_id="F-1"):
        issue = {"feedback_id": feedback_id, "error_type": "implementation", "description": "fault",
                 "root_cause_or_hypothesis": "corrupted test output", "target": "scripts/workflow_ticket_pilot.py",
                 "reverify": "rerun the fixed-input check",
                 "evidence": self.review(f"initial-{feedback_id}.json", verdict="FAIL", issue=feedback_id)}
        self.wf.open(issue)

    def repair(self):
        self.wf.transition("F-1", "FIXING", "executor/E", "regenerate")
        self.wf.transition("F-1", "VERIFYING", "executor/E", "ready", self.data)

    def result(self, verdict):
        sections = [f"## {i}. {h}\n\n" + (verdict if i == 10 else "Evidence checked.")
                    for i, h in enumerate(FINAL_HEADINGS, 1)]
        (self.root / "RESULT.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")

    def test_fixed_recipe_requires_independent_review_and_pinned_inputs(self):
        task = self.root / "TASK.md"
        task.write_text(task.read_text() + "- Fixed recipe `ticket-pilot-v1`\n", encoding="utf-8")
        checkout = Path(__file__).resolve().parents[1]
        for name in FIXED_INPUTS:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            copyfile(checkout / name, path)
        self.wf.prepare_fixed()
        with self.assertRaisesRegex(WorkflowError, "review"):
            self.wf.packet("run")
        record = self.review("fixed.json", stage="plan", producer="orchestrator/root")
        self.wf.approve_plan(record)
        self.assertEqual(self.wf.status()["mode"], "fixed")
        self.assertEqual(self.wf.packet("run")["read"], ["PLAN.md"])
        (self.root / next(iter(FIXED_INPUTS))).write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(WorkflowError, "inputs changed"):
            self.wf.approved()

    def test_plan_record_rejects_a_new_revision_after_read(self):
        old_subjects = self.wf.packet("plan")["subjects"]
        (self.root / "PLAN.md").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(WorkflowError, "bytes have changed"):
            self.wf.plan_record("planner/P", "critic/C", "PASS", ["verified"], old_subjects)

    def test_plan_must_be_current(self):
        with self.assertRaisesRegex(WorkflowError, "review"):
            self.wf.approved()
        self.plan()
        (self.root / "PLAN.md").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(WorkflowError, "stale"):
            self.wf.approved()

    def test_closure_requires_independence_and_same_repair_digest(self):
        self.plan()
        self.issue()
        with self.assertRaisesRegex(WorkflowError, "Illegal"):
            self.wf.transition("F-1", "CLOSED", "executor/E", "closing early")
        self.repair()
        self_review = self.review("self.json", reviewer="critic/E")
        with self.assertRaisesRegex(WorkflowError, "different Critic"):
            self.wf.transition("F-1", "CLOSED", "critic/E", "self-check", self_review)
        (self.root / self.data).write_text("different output", encoding="utf-8")
        passing = self.review("wrong-artifact.json")
        with self.assertRaisesRegex(WorkflowError, "repaired artifact"):
            self.wf.transition("F-1", "CLOSED", "critic/C", "wrong output", passing)
        (self.root / self.data).write_text("repaired\n", encoding="utf-8")
        passing = self.review("pass.json")
        self.assertEqual(self.wf.transition("F-1", "CLOSED", "critic/C", "verified", passing), "CLOSED")
        self.wf.accept(passing)
        self.result("PASS")
        self.assertEqual(Workflow(self.root).check(final=True), "PASS")
        (self.root / self.data).write_text("stale result", encoding="utf-8")
        with self.assertRaisesRegex(WorkflowError, "stale"):
            self.wf.check(final=True)

    def test_retry_limit_blocks_next_repair_but_permits_review(self):
        self.plan()
        self.issue()
        self.repair()
        failed = self.review("retest.json", verdict="FAIL")
        self.assertEqual(self.wf.transition("F-1", "FIXING", "critic/C", "still failing", failed), "BLOCKED")
        self.result("BLOCKED")
        self.assertEqual(self.wf.check(final=True), "BLOCKED")

    def test_failed_verification_routes_to_the_next_repair(self):
        task = self.root / "TASK.md"
        task.write_text(task.read_text().replace("Max fixes `1`", "Max fixes `2`"), encoding="utf-8")
        self.wf.state["max_fixes"] = 2
        self.wf.save()
        self.plan()
        self.issue()
        self.repair()
        failed = self.review("first-retest.json", verdict="FAIL")
        self.assertEqual(self.wf.transition("F-1", "FIXING", "critic/C", "investigate again", failed), "FIXING")
        self.wf.transition("F-1", "VERIFYING", "executor/E", "new repair", self.data)
        self.assertEqual(self.wf.transition("F-1", "CLOSED", "critic/C", "verified", self.review("pass.json")),
                         "CLOSED")
        self.assertEqual(Workflow(self.root).check(), "ACTIVE")

    def test_fix_budget_is_shared_across_feedback(self):
        self.plan()
        self.issue()
        self.repair()
        self.wf.transition("F-1", "CLOSED", "critic/C", "verified", self.review("pass.json"))
        self.issue("F-2")
        self.assertEqual(self.wf.transition("F-2", "FIXING", "executor/E", "new issue"), "BLOCKED")
        self.assertEqual(Workflow(self.root).fixes_started(), 1)

    def test_wall_budget_and_unsubstantiated_pass(self):
        self.result("PASS")
        with self.assertRaisesRegex(WorkflowError, "independent acceptance"):
            self.wf.check(final=True)
        with patch("scripts.agent_workflow.time.time", return_value=time.time() + 301):
            with self.assertRaisesRegex(WorkflowError, "wall budget exhausted"):
                self.plan()
        self.assertEqual(Workflow(self.root).check(), "BLOCKED")

    def test_pilot_catches_the_injected_policy_output(self):
        self.plan()
        source = self.root / "scripts" / "benchmark_ticket_routing.py"
        source.parent.mkdir()
        copyfile(Path(pilot.tickets.__file__), source)
        with patch("scripts.workflow_ticket_pilot.subprocess.check_output", return_value="a" * 40):
            pilot.run(self.wf, "executor/E")
        self.assertEqual(pilot.verify(self.wf, "critic/C", None)["verdict"], "PASS")
        data = self.root / self.run / "tickets.csv"
        rows = data.read_text(encoding="utf-8").splitlines()
        cols = rows[1].split(",")
        cols[3] = next(d for d in pilot.EXPECTED_DESK.values() if d != cols[3])
        rows[1] = ",".join(cols)
        data.write_text("\n".join(rows) + "\n", encoding="utf-8")
        report = pilot.verify(self.wf, "critic/C", "F-1")
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["errors"][0]["field"], "oracle_desk")


if __name__ == "__main__":
    unittest.main()
