"""Run or independently verify the bounded office-ticket workflow pilot."""

import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from scripts import benchmark_ticket_routing as tickets
from scripts.agent_workflow import Workflow, digest, identity, read_json, require, write_json


SEED, EPISODES, LENGTH = 9101, 8, 16
FIELDS = ("episode", "step", "category", "oracle_desk", "lagged_desk")
POLICIES = ("oracle", "lagged")
STRATA = ("first", "stay", "switch")
# Kept separate from the generator's numeric table so verification can detect a misrouted category.
EXPECTED_DESK = {"expense": "finance", "leave": "people", "building access": "facilities",
                 "contract": "legal", "account": "IT"}


def run(workflow, producer):
    require(identity(producer)[0] == "executor", "Only Executor may generate pilot results")
    workflow.settled()
    workflow.require_budget()
    plan = workflow.approved()
    output = workflow.root / workflow.run_dir
    output.mkdir(parents=True, exist_ok=True)
    paths = tickets.tickets(np.random.default_rng(SEED), EPISODES)
    require(paths.shape == (EPISODES, LENGTH), "Ticket generator shape changed")
    expected = tickets.CORRECT_DESK[paths]
    lagged = expected.copy()
    lagged[:, 1:] = expected[:, :-1]
    switch, stay = tickets.position_masks(paths)
    first = np.zeros_like(switch)
    first[:, 0] = True
    strata = {"first": first, "stay": stay, "switch": switch}
    rows = [
        {"episode": e, "step": t, "category": tickets.TICKETS[paths[e, t]],
         "oracle_desk": tickets.DESKS[expected[e, t]], "lagged_desk": tickets.DESKS[lagged[e, t]]}
        for e, t in np.ndindex(paths.shape)
    ]
    tickets.write_csv(output / "tickets.csv", rows)
    counts = {}
    rates = {}
    for name, decision in zip(POLICIES, (expected, lagged), strict=True):
        correct = decision == expected
        counts[name] = {**{key: int(correct[mask].sum()) for key, mask in strata.items()},
                        "total": int(correct.sum())}
        rates[name] = tickets.score_choices(paths, decision)["greedy_hit"]
    result = {**workflow.context(), "producer": producer, "plan_sha256": plan,
              "run_version": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workflow.root, text=True).strip(),
              "generator_sha256": digest(workflow.root / "scripts/benchmark_ticket_routing.py"),
              "seed": SEED, "episodes": EPISODES, "episode_length": LENGTH,
              "python": platform.python_version(), "numpy": np.__version__,
              "counts": {key: int(mask.sum()) for key, mask in strata.items()},
              "hits": counts, "accuracy": rates}
    write_json(output / "summary.json", result)
    workflow.require_budget()
    return result


def verify(workflow, reviewer, issue):
    require(identity(reviewer)[0] == "critic", "Only a Critic may certify the pilot")
    active = not workflow.state["acceptance"]
    if active:
        workflow.settled()
        workflow.require_budget()
    source = workflow.run_dir / "tickets.csv"
    summary_path = workflow.run_dir / "summary.json"
    summary = read_json(workflow.root / summary_path)
    require(identity(reviewer)[1] != identity(summary["producer"])[1], "Verification cannot use the producer identity")
    evidence = {**workflow.context(), "stage": "run", "feedback_id": issue,
                "producer": summary["producer"], "reviewer": reviewer, "plan_sha256": workflow.approved(),
                "subjects": {p.as_posix(): workflow.artifact(p, in_run=True)["sha256"] for p in (source, summary_path)},
                "checks": ["seed and case coverage", "independent route and lag by row", "stratified hit and summary counts"]}
    errors = []
    expected_meta = {**workflow.context(), "seed": SEED, "episodes": EPISODES, "episode_length": LENGTH,
                     "plan_sha256": evidence["plan_sha256"],
                     "generator_sha256": digest(workflow.root / "scripts/benchmark_ticket_routing.py")}
    for key, expected in expected_meta.items():
        if summary.get(key) != expected:
            errors.append({"field": key, "expected": expected, "actual": summary.get(key)})
    with (workflow.root / source).open(newline="", encoding="utf-8") as file:
        parsed = csv.DictReader(file)
        if parsed.fieldnames != list(FIELDS):
            errors.append({"field": "CSV header", "expected": list(FIELDS), "actual": parsed.fieldnames})
        rows = list(parsed)
    if len(rows) != EPISODES * LENGTH:
        errors.append({"field": "row_count", "expected": EPISODES * LENGTH, "actual": len(rows)})
    paths = tickets.tickets(np.random.default_rng(SEED), EPISODES)
    strata = dict.fromkeys(STRATA, 0)
    hits = {policy: dict.fromkeys((*STRATA, "total"), 0) for policy in POLICIES}
    for row, (episode, step) in zip(rows, np.ndindex(paths.shape)):
        current = tickets.TICKETS[paths[episode, step]]
        before = tickets.TICKETS[paths[episode, max(step - 1, 0)]]
        stratum = "first" if step == 0 else "stay" if current == before else "switch"
        strata[stratum] += 1
        expected = {"episode": str(episode), "step": str(step), "category": current,
                    "oracle_desk": EXPECTED_DESK[current], "lagged_desk": EXPECTED_DESK[before]}
        for field, value in expected.items():
            if row.get(field) != value:
                errors.append({"episode": episode, "step": step, "field": field,
                               "expected": value, "actual": row.get(field)})
        for policy in POLICIES:
            hit = int(row.get(f"{policy}_desk") == EXPECTED_DESK[current])
            hits[policy][stratum] += hit
            hits[policy]["total"] += hit
    accuracy = {key: count["total"] / (EPISODES * LENGTH) for key, count in hits.items()}
    computed = {"counts": strata, "hits": hits, "accuracy": accuracy}
    for key, expected in computed.items():
        if summary.get(key) != expected:
            errors.append({"field": key, "expected": expected, "actual": summary.get(key)})
    if not (strata["first"] == EPISODES and strata["stay"] > 0 and strata["switch"] > 0
            and strata["stay"] + strata["switch"] == EPISODES * (LENGTH - 1)):
        errors.append({"field": "strata", "actual": strata})
    if hits["oracle"]["total"] != EPISODES * LENGTH or hits["lagged"]["total"] != EPISODES * LENGTH - strata["switch"]:
        errors.append({"field": "policy invariants", "actual": hits})
    if active:
        workflow.require_budget()
    return {**evidence, "verdict": "FAIL" if errors else "PASS", "observed": computed, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run").add_argument("--producer", required=True)
    check = commands.add_parser("verify")
    check.add_argument("--reviewer", required=True)
    check.add_argument("--feedback-id")
    args = parser.parse_args()
    try:
        workflow = Workflow(Path.cwd())
        result = (run(workflow, args.producer) if args.command == "run"
                  else verify(workflow, args.reviewer, args.feedback_id))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if result.get("verdict") == "FAIL":
            parser.exit(1)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
