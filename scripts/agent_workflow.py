"""Validate and advance the repository's single-writer simulation workflow."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import tomllib


ROUTES = {
    "requirements": ("orchestrator", "TASK.md"),
    "model": ("planner", "PLAN.md"),
    "implementation": ("executor", "implementation"),
    "validation": ("critic", "tests/"),
    "workflow": ("orchestrator", "AGENTS.md"),
}
FINAL_HEADINGS = (
    "任务目标", "物理模型与假设", "最终执行方案", "仿真参数与运行环境", "仿真结果",
    "独立验证与验收证据", "错误及修正记录", "不确定性与局限性", "复现方法", "最终状态",
)
IDENT = r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}"
CONTEXT_KEYS = ("task_id", "run_id", "input_version")
FIXED_RECIPE = "ticket-pilot-v1"
FIXED_INPUTS = {
    "scripts/benchmark_ticket_routing.py": "7d924a66ae5263bdce99a47a8bda285686939b3ae17b93fe0585a814621e3807",
    "scripts/workflow_ticket_pilot.py": "be6acfc82e2f59e33e0f9ceaa85b7450080885e86190c290accc421af2bff3b6",
    "tests/test_benchmark_ticket_routing.py": "48225220acde87c1d25b500ef1bdf4029a600fe0b7f3afe2de755a3e3a78b327",
}
TRANSITIONS = {("OPEN", "FIXING"): "owner", ("FIXING", "VERIFYING"): "owner",
               ("VERIFYING", "FIXING"): "critic", ("VERIFYING", "CLOSED"): "critic"}


class WorkflowError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise WorkflowError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        pending = Path(handle.name)
        try:
            json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def task_fields(root):
    body = (root / "TASK.md").read_text(encoding="utf-8")
    parsed = {}
    fields = (
        ("task_id", "Task ID", IDENT), ("run_id", "Run ID", IDENT),
        ("input_version", "Input version", r"[0-9a-f]{40}"),
        ("max_fixes", "Max fixes", r"[1-9]\d{0,2}"),
        ("wall_budget_seconds", "Wall budget seconds", r"[1-9]\d{0,6}"),
    )
    for key, title, pattern in fields:
        values = re.findall(rf"^- {title} `({pattern})`$", body, re.MULTILINE)
        require(len(values) == 1, f"TASK.md requires one valid {title}")
        parsed[key] = int(values[0]) if key in {"max_fixes", "wall_budget_seconds"} else values[0]
    return parsed


def identity(value):
    role, _, agent = value.partition("/")
    require(role in {"orchestrator", "planner", "executor", "critic"} and re.fullmatch(IDENT, agent),
            f"Expected a role and native agent ID, got {value!r}")
    return role, agent


def check_profiles(root):
    for role in ("planner", "executor", "critic"):
        path = root / ".codex" / "agents" / f"{role}.toml"
        with path.open("rb") as file:
            contents = tomllib.load(file)
        require(contents.get("name") == role, f"Incorrect role name in {path.name}")
        require(all(isinstance(contents.get(key), str) and contents[key].strip()
                    for key in ("description", "developer_instructions")), f"Incomplete profile {path.name}")


class Workflow:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / "FEEDBACK.json"
        self.state = read_json(self.path)
        task = task_fields(self.root)
        require(all(self.state[key] == value for key, value in task.items()),
                "TASK.md identity or budget differs from the current feedback ledger")
        self.run_dir = Path("results") / "workflow" / self.state["run_id"]

    @classmethod
    def initialize(cls, root):
        root = Path(root).resolve()
        path = root / "FEEDBACK.json"
        require(not path.exists(), "Archive the previous run before initializing another")
        state = {**task_fields(root), "started_at": time.time(), "block_reason": None,
                 "plan_review": None, "feedback": [], "acceptance": None}
        write_json(path, state)
        return cls(root)

    def save(self):
        write_json(self.path, self.state)

    def context(self):
        return {key: self.state[key] for key in CONTEXT_KEYS}

    def artifact(self, name, *, in_run=False):
        relative = Path(name)
        path = (self.root / relative).resolve()
        boundary = self.root / self.run_dir if in_run else self.root
        require(not relative.is_absolute() and path.is_relative_to(boundary) and path != boundary,
                f"Evidence must be inside {boundary.relative_to(self.root)}")
        require(path.is_file() and path.stat().st_size > 0, f"Missing evidence {name}")
        return {"path": path.relative_to(self.root).as_posix(), "sha256": digest(path)}

    def settled(self):
        require(not self.state["acceptance"], "This run is already accepted")
        require(not self.state["block_reason"], "This run is blocked")

    def require_budget(self, *, record=False):
        if time.time() - self.state["started_at"] >= self.state["wall_budget_seconds"]:
            if record:
                self.state["block_reason"] = "Wall budget exhausted"
                self.save()
            raise WorkflowError("BLOCKED: wall budget exhausted")

    def fixes_started(self):
        return sum(event["state"] == "FIXING" for item in self.state["feedback"] for event in item["history"])

    def mode(self):
        task = (self.root / "TASK.md").read_text(encoding="utf-8")
        tags = re.findall(r"(?m)^- Fixed recipe[^\n]*$", task)
        if not tags:
            return "research"
        require(tags == [f"- Fixed recipe `{FIXED_RECIPE}`"], "Unknown fixed recipe")
        return "fixed"

    def fixed_plan(self):
        require(self.mode() == "fixed", "TASK.md must select the fixed recipe explicitly")
        require(all(self.artifact(file)["sha256"] == sha for file, sha in FIXED_INPUTS.items()),
                "Fixed recipe inputs changed. Use the research route.")
        return f"""# 固定办公工单试验

任务 {self.state['task_id']}，运行 {self.state['run_id']}。采用已验收的 {FIXED_RECIPE}。

用原工单生成器在种子 9101 下生成 8 个 16 步回合。完整观测使用当前类别的部门。延迟策略首步使用当前类别，此后使用同回合前一类别。

Critic 先审阅本方案和 TASK.md，再由 Executor 执行。生成后在独立结果目录仅修改 (0, 0) 的 oracle_desk。若原值为 finance 则改为 people，否则改为 finance。Critic 独立验出非零退出、准确行键和摘要差异，Executor 用原命令重新生成，Critic 按相同规则复验。

- 生成 `.venv/bin/python -B -m scripts.workflow_ticket_pilot run --producer executor/<id>`。
- 校验 `.venv/bin/python -B -m scripts.workflow_ticket_pilot verify --reviewer critic/<id> --feedback-id F-001`。逐行核对 128 个键、部门、回合边界、切换和持续计数。完整观测全对，延迟策略只在切换时错。保留失败及通过指纹。
- 执行工单和工作流单元测试。按 TASK.md 的共同预算管理验收和返工。
"""

    def prepare_fixed(self):
        self.settled()
        self.require_budget(record=True)
        require(not self.state["plan_review"], "Plan already approved")
        (self.root / "PLAN.md").write_text(self.fixed_plan(), encoding="utf-8")

    def packet(self, stage, issue=None):
        context = {**self.context(), "mode": self.mode(), "stage": stage,
                   "evidence_dir": self.run_dir.as_posix()}
        if stage == "plan":
            context["read"] = ["TASK.md", "PLAN.md"]
            context["subjects"] = {name: self.artifact(name)["sha256"] for name in context["read"]}
        else:
            context["plan_sha256"] = self.approved()
            context["read"] = ["PLAN.md"]
        if issue:
            feedback = next((item for item in self.state["feedback"] if item["feedback_id"] == issue), None)
            require(feedback is not None, "Unknown feedback ID")
            context["feedback"] = {key: feedback[key] for key in
                                   ("feedback_id", "target", "reverify", "status")}
        return context

    def plan_record(self, producer, reviewer, verdict, checks, subjects, issue=None):
        require(subjects == self.packet("plan")["subjects"], "Reviewed task or plan bytes have changed")
        return {**self.context(), "stage": "plan", "producer": producer, "reviewer": reviewer,
                "verdict": verdict, "feedback_id": issue, "checks": checks, "subjects": subjects}

    def status(self):
        return {**self.context(), "mode": self.mode(), "status": self.check(),
                "plan_approved": bool(self.state["plan_review"]),
                "fixes": [self.fixes_started(), self.state["max_fixes"]],
                "wall_seconds_remaining": max(0, round(self.state["started_at"] +
                                                       self.state["wall_budget_seconds"] - time.time())),
                "feedback": {item["feedback_id"]: item["status"] for item in self.state["feedback"]}}

    def review(self, filename, stage, *, verdict="PASS", current=True):
        artifact = self.artifact(filename, in_run=True)
        record = read_json(self.root / artifact["path"])
        require(all(record[key] == value for key, value in self.context().items()), "Review has the wrong task context")
        reviewer, reviewer_id = identity(record["reviewer"])
        producer, producer_id = identity(record["producer"])
        require(reviewer == "critic" and reviewer_id != producer_id, "Verification requires a different Critic")
        require(record["stage"] == stage and record["verdict"] == verdict, f"Expected {stage} review {verdict}")
        require(isinstance(record["checks"], list) and record["checks"] and all(record["checks"]),
                "Review must name the verification checks")
        subjects = record["subjects"]
        require(isinstance(subjects, dict) and subjects, "A review needs content hashes for its subjects")
        if stage == "plan":
            require(subjects.keys() == {"TASK.md", "PLAN.md"}, "Plan review must cover task and plan")
            if self.mode() == "fixed":
                require(record["producer"] == "orchestrator/root" and
                        (self.root / "PLAN.md").read_text(encoding="utf-8") == self.fixed_plan(),
                        "Orchestrator may submit only the exact registered fixed plan")
            else:
                require(producer == "planner", "Research plans require a Planner")
        else:
            require(all(Path(path).is_relative_to(self.run_dir) for path in subjects),
                    "Run review must cite artifacts in this run")
        if current:
            for path, sha in subjects.items():
                require(self.artifact(path, in_run=stage == "run")["sha256"] == sha,
                        f"Review evidence is stale for {path}")
        return artifact, record

    def approved(self):
        saved = self.state["plan_review"]
        require(saved, "The plan needs a passing independent review first")
        actual, review = self.review(saved["path"], "plan")
        require(actual == saved, "Plan review file changed after registration")
        return review["subjects"]["PLAN.md"]

    def approve_plan(self, path):
        self.settled()
        self.require_budget(record=True)
        reference, _ = self.review(path, "plan")
        self.state["plan_review"] = reference
        self.save()

    def open(self, record):
        self.settled()
        self.require_budget(record=True)
        feedback_id = record["feedback_id"]
        kind = record["error_type"]
        require(re.fullmatch(IDENT, feedback_id) and kind in ROUTES, "Unknown feedback ID or error type")
        require(all(item["feedback_id"] != feedback_id for item in self.state["feedback"]), "Duplicate feedback ID")
        fields = ("description", "root_cause_or_hypothesis", "reverify")
        require(all(isinstance(record[key], str) and record[key].strip() for key in fields),
                "Feedback needs a description, hypothesis and re-verification method")
        owner, route = ROUTES[kind]
        target = record["target"]
        matches_route = target == route or (route.endswith("/") and target.startswith(route))
        if route == "implementation":
            matches_route = Path(target).parts[:1] in {("scripts",), ("src",)}
        require(matches_route and ".." not in Path(target).parts, "Feedback target does not match its assigned role")
        evidence = self.artifact(record["evidence"], in_run=True)
        issue = {"feedback_id": feedback_id, **self.context(), "error_type": kind,
                 **{key: record[key] for key in fields}, "owner": owner, "target": target,
                 "evidence": evidence, "status": "OPEN", "history": [
                     {"state": "OPEN", "actor": "orchestrator/root", "note": record["description"], "evidence": evidence}
                 ]}
        self.state["feedback"].append(issue)
        self.save()

    def transition(self, feedback_id, destination, actor, note, evidence=None):
        self.settled()
        issue = next((r for r in self.state["feedback"] if r["feedback_id"] == feedback_id), None)
        require(issue is not None, f"Unknown feedback {feedback_id}")
        previous = issue["status"]
        role, actor_id = identity(actor)
        edge = previous, destination
        expected = TRANSITIONS.get(edge)
        require(note.strip() and role == (issue["owner"] if expected == "owner" else expected),
                f"Illegal transition or role for {previous} -> {destination}")
        reference = self.artifact(evidence, in_run=False) if evidence else None
        if previous == "VERIFYING":
            require(reference, "Independent review evidence is required")
            phase = "plan" if issue["error_type"] in {"requirements", "model"} else "run"
            reference, reviewed = self.review(reference["path"], phase,
                                              verdict="PASS" if destination == "CLOSED" else "FAIL")
            repaired = issue["history"][-1]
            bound = repaired["evidence"]
            require(reviewed["feedback_id"] == feedback_id and reviewed["reviewer"] == actor
                    and identity(repaired["actor"])[1] != actor_id, "Review is not independent or linked to this issue")
            require(reviewed["subjects"].get(bound["path"]) == bound["sha256"], "Review did not check the repaired artifact")
        if destination == "VERIFYING":
            require(reference, "Record the repaired artifact before verification")
        tries = self.fixes_started()
        expired = time.time() - self.state["started_at"] >= self.state["wall_budget_seconds"]
        if expired or (destination == "FIXING" and tries >= self.state["max_fixes"]):
            destination = "BLOCKED"
            self.state["block_reason"] = "Wall budget exhausted" if expired else f"Run fix limit reached at {feedback_id}"
            note = f"{note} ({self.state['block_reason']})"
        issue["status"] = destination
        issue["history"].append({"state": destination, "actor": actor, "note": note, "evidence": reference})
        self.save()
        return destination

    def accept(self, filename):
        self.settled()
        self.require_budget(record=True)
        self.check()
        require(all(item["status"] == "CLOSED" for item in self.state["feedback"]), "Unclosed feedback prevents PASS")
        current_plan = self.approved()
        reference, record = self.review(filename, "run")
        require(record["plan_sha256"] == current_plan, "Verification used a different plan revision")
        self.state["acceptance"] = reference
        self.save()

    def block(self, reason, evidence):
        require(not self.state["acceptance"], "An accepted run cannot be blocked")
        require(reason.strip(), "A block needs a concrete reason")
        self.state["block_reason"] = reason
        self.state["block_evidence"] = self.artifact(evidence, in_run=True)
        self.save()

    def check(self, *, final=False):
        check_profiles(self.root)
        require(self.fixes_started() <= self.state["max_fixes"], "Run fix limit exceeded")
        if self.state.get("block_evidence"):
            entry = self.state["block_evidence"]
            require(self.artifact(entry["path"], in_run=True) == entry, "Block evidence changed")
        if self.state["plan_review"]:
            self.approved()
        seen = set()
        for item in self.state["feedback"]:
            require(item["feedback_id"] not in seen and item["owner"] == ROUTES[item["error_type"]][0],
                    "Feedback ID or route is inconsistent")
            seen.add(item["feedback_id"])
            require(all(item[key] == value for key, value in self.context().items()), "Feedback has the wrong task context")
            require(self.artifact(item["evidence"]["path"], in_run=True) == item["evidence"], "Feedback evidence changed")
            history = item["history"]
            shape = [row["state"] for row in history]
            allowed = {*TRANSITIONS, *[(state, "BLOCKED") for state in ("OPEN", "FIXING", "VERIFYING")]}
            require(shape[0] == "OPEN" and shape[-1] == item["status"]
                    and all(edge in allowed for edge in zip(shape, shape[1:])), "Invalid feedback state history")
            require(identity(history[0]["actor"])[0] == "orchestrator", "Only Orchestrator opens feedback")
            for first, second in zip(history, history[1:]):
                if second["state"] != "BLOCKED":
                    expected = TRANSITIONS[first["state"], second["state"]]
                    actor = identity(second["actor"])[0]
                    require(actor == (item["owner"] if expected == "owner" else expected), "Invalid recorded actor")
            if item["status"] == "CLOSED":
                closing = history[-1]["evidence"]
                phase = "plan" if item["error_type"] in {"requirements", "model"} else "run"
                reference, review = self.review(closing["path"], phase, current=False)
                repaired = history[-2]
                bound = repaired["evidence"]
                require(reference == closing and review["feedback_id"] == item["feedback_id"]
                        and review["reviewer"] == history[-1]["actor"]
                        and identity(review["reviewer"])[1] != identity(repaired["actor"])[1]
                        and review["subjects"].get(bound["path"]) == bound["sha256"],
                        "Closed feedback has no matching independent review")
        acceptance = self.state["acceptance"]
        if acceptance:
            reference, review = self.review(acceptance["path"], "run")
            require(reference == acceptance and not self.state["block_reason"]
                    and all(item["status"] == "CLOSED" for item in self.state["feedback"]),
                    "Accepted run has changed or unresolved issues")
            require(review["plan_sha256"] == self.approved(), "Accepted run used a different plan")
        if final:
            body = (self.root / "RESULT.md").read_text(encoding="utf-8")
            sections = re.split(r"(?m)^## (\d+)\. ([^\n]+)\n", body)
            wanted = [(str(i), name) for i, name in enumerate(FINAL_HEADINGS, 1)]
            require(list(zip(sections[1::3], sections[2::3])) == wanted and all(s.strip() for s in sections[3::3]),
                    "RESULT.md requires the ten nonempty sections in order")
            verdict = sections[-1].strip()
            require(verdict in {"PASS", "FAIL", "BLOCKED"}, "Invalid final verdict")
            if verdict == "PASS":
                require(acceptance, "PASS requires independent acceptance")
            elif verdict == "BLOCKED":
                require(not acceptance and self.state["block_reason"], "BLOCKED requires a recorded budget or repair block")
            else:
                require(not acceptance and self.state["feedback"], "FAIL requires recorded failure evidence")
            return verdict
        return "PASS" if acceptance else "BLOCKED" if self.state["block_reason"] else "ACTIVE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    commands.add_parser("prepare-fixed")
    commands.add_parser("status")
    packet = commands.add_parser("packet")
    packet.add_argument("stage", choices=("plan", "run"))
    packet.add_argument("--feedback-id")
    review = commands.add_parser("plan-record")
    review.add_argument("--producer", required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--verdict", choices=("PASS", "FAIL"), required=True)
    review.add_argument("--check", action="append", required=True)
    review.add_argument("--feedback-id")
    review.add_argument("--task-sha256", required=True)
    review.add_argument("--plan-sha256", required=True)
    for name in ("approve-plan", "accept"):
        commands.add_parser(name).add_argument("evidence")
    commands.add_parser("open").add_argument("record", help="Feedback JSON path, or - for stdin")
    transition = commands.add_parser("transition")
    transition.add_argument("feedback_id")
    transition.add_argument("status", choices=("FIXING", "VERIFYING", "CLOSED"))
    transition.add_argument("--actor", required=True)
    transition.add_argument("--note", required=True)
    transition.add_argument("--evidence")
    block = commands.add_parser("block")
    block.add_argument("--reason", required=True)
    block.add_argument("--evidence", required=True)
    commands.add_parser("check").add_argument("--final", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    try:
        if args.command == "init":
            Workflow.initialize(root)
            return
        workflow = Workflow(root)
        if args.command == "status":
            print(json.dumps(workflow.status(), ensure_ascii=False, indent=2))
        elif args.command == "packet":
            print(json.dumps(workflow.packet(args.stage, args.feedback_id), ensure_ascii=False, indent=2))
        elif args.command == "plan-record":
            subjects = {"TASK.md": args.task_sha256, "PLAN.md": args.plan_sha256}
            result = workflow.plan_record(args.producer, args.reviewer, args.verdict, args.check,
                                          subjects, args.feedback_id)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "prepare-fixed":
            workflow.prepare_fixed()
        elif args.command == "approve-plan":
            workflow.approve_plan(args.evidence)
        elif args.command == "open":
            workflow.open(json.load(sys.stdin) if args.record == "-" else read_json(Path(args.record)))
        elif args.command == "transition":
            print(workflow.transition(args.feedback_id, args.status, args.actor, args.note, args.evidence))
        elif args.command == "accept":
            workflow.accept(args.evidence)
        elif args.command == "block":
            workflow.block(args.reason, args.evidence)
        else:
            print(workflow.check(final=args.final))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
