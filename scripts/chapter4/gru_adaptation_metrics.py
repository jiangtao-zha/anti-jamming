"""Aggregate paired office-ticket step evidence with explicit group denominators."""

from collections import defaultdict
from itertools import permutations

import numpy as np

from scripts.benchmark_ticket_routing import write_csv
from scripts.chapter4 import gru_adaptation as study, observation_objective as reference, run, supplement


CASE_KEYS = ("observation", "seed", "scenario", "mode", "rate", "block")
CASE_METRICS = (*reference.METRICS, "missing_p_correct", "missing_margin")
FLIP_PAIRS = (("residual_gru", "gru"), ("gru", "locf"), ("task_gru", "gru"))
ERROR_LEVELS = ("lower", "equal", "higher")
DECISION_LEVELS = ("wrong_to_correct", "correct_to_wrong", "unchanged")
LATENCY_KEYS = ("observation", "seed", "query", "method")
LATENCY_METRICS = ("parameters", "median_us", "p90_us")
ARCHIVE_COUNTS = ("steps", "missing_steps", "missing_switch_steps", "missing_stay_steps",
                  "missing_no_prior_steps", "missing_no_history_w4_steps")
TOLERANCE = 1e-9


def group_masks(missing, transition, age, recent, categories):
    yield "coverage", "all", "all", np.ones_like(missing)
    yield "coverage", "observed", "all", ~missing
    yield "coverage", "missing", "all", missing
    for code, name in enumerate(("first", "stay", "switch")):
        yield "transition", name, "all", missing & (transition == code)
    equal = recent == categories
    for name, keep in [(str(i), age == i) for i in range(1, 5)] + [("5+", (age >= 5) & (recent >= 0))]:
        group = missing & keep
        yield "history_age", name, "all", group
        yield "history_age", name, "same", group & equal
        yield "history_age", name, "different", group & ~equal
    empty = missing & (recent < 0)
    yield "history_age", "no_history", "all", empty
    yield "history_age", "no_history", "unavailable", empty


def row_metrics(mask, correct, p_correct, margin, mse, theory):
    return {"steps": int(mask.sum()), "correct_count": int(np.count_nonzero(correct & mask)),
            "accuracy": run.masked_mean(correct, mask), "feature_mse": run.masked_mean(mse, mask),
            "p_correct": run.masked_mean(p_correct, mask), "margin": run.masked_mean(margin, mask),
            "theoretical_map_probability": run.masked_mean(theory, mask & np.isfinite(theory))}


def collect(seed, raw):
    """Recompute per-scene, slice, and paired error/decision counts from retained step fields."""
    cases, groups, flips = [], [], []
    truth = raw["correct_desk"]
    transition = raw["transition"]
    categories = raw["categories"]
    switch, stay = transition == study.SWITCH, transition == study.STAY
    for arm_index, arm in enumerate(study.ARMS):
        for scene_index, scenario in enumerate(run.SCENARIOS):
            scene_key = {"observation": arm, "seed": seed, "scenario": scenario.key, "mode": scenario.mode,
                         "rate": scenario.rate, "block": scenario.block}
            missing = raw["missing"][scene_index]
            age = raw["history_age"][scene_index]
            recent = raw["recent_category"][scene_index]
            theory = raw["theoretical_map_probability"][scene_index]
            keep_groups = list(group_masks(missing, transition, age, recent, categories))
            p_correct, p_wrong, mse, actions = (raw[name][arm_index, scene_index]
                                                 for name in ("p_correct", "p_wrong", "feature_mse", "choice"))
            hit = actions == truth
            margin = (p_correct - p_wrong).astype(np.float64)
            for m, method in enumerate(study.ALL_METHODS):
                probabilities = p_correct[m].astype(np.float64)
                row = run.collect_metrics(seed, scenario, method, truth, actions[m], p_correct[m], mse[m],
                                          missing, switch, stay, age)
                cases.append({**scene_key, **row, "correct_count": int(hit[m].sum()),
                              "missing_correct_count": int(np.count_nonzero(hit[m] & missing)),
                              "observed_steps": int((~missing).sum()),
                              "observed_correct_count": int(np.count_nonzero(hit[m] & ~missing)),
                              "missing_p_correct": run.masked_mean(probabilities, missing),
                              "missing_margin": run.masked_mean(margin[m], missing)})
                for kind, level, relation, mask in keep_groups:
                    groups.append({**scene_key, "method": method, "group": kind, "level": level,
                                   "last_category_relation": relation,
                                   **row_metrics(mask, hit[m], probabilities, margin[m], mse[m], theory)})
            for left, right in FLIP_PAIRS:
                i, j = (study.ALL_METHODS.index(method) for method in (left, right))
                delta = mse[i] - mse[j]
                error_group = np.where(delta < -TOLERANCE, 0, np.where(delta > TOLERANCE, 2, 1))
                decision_group = np.where(hit[i] & ~hit[j], 0, np.where(~hit[i] & hit[j], 1, 2))
                for kind, level, _, mask in keep_groups:
                    if kind != "transition" and (kind, level) != ("coverage", "missing"):
                        continue
                    combinations = np.bincount((3 * error_group + decision_group)[mask], minlength=9)
                    for e, error in enumerate(ERROR_LEVELS):
                        for d, decision in enumerate(DECISION_LEVELS):
                            count = int(combinations[3 * e + d])
                            flips.append({**scene_key, "method": left, "reference": right, "group": kind,
                                          "level": level, "error_change": error, "decision_change": decision,
                                          "steps": int(mask.sum()), "count": count})
    return cases, groups, flips


def check_archived(rows):
    prior = {(r["observation"], int(r["seed"]), r["scenario"], r["method"]): r
             for r in supplement.read_csv(study.PUBLISHED / "metrics_by_seed.csv")}
    maximum = 0.0
    count = 0
    for row in rows:
        if row["method"] not in reference.METHODS:
            continue
        key = tuple(row[c] for c in ("observation", "seed", "scenario", "method"))
        archived = prior[key]
        count += 1
        for metric in (*ARCHIVE_COUNTS, "actual_rate", *reference.METRICS):
            value = row[metric]
            if value is None:
                if archived[metric] != "":
                    raise ValueError(f"Archived control NA mismatch for {key}/{metric}")
            else:
                discrepancy = abs(value - float(archived[metric]))
                maximum = max(maximum, discrepancy)
                if not np.isfinite(discrepancy) or discrepancy > TOLERANCE:
                    raise ValueError(f"Archived control mismatch for {key}/{metric}: {discrepancy:g}")
    return {"rows": count, "tolerance": TOLERANCE, "maximum_absolute_difference": maximum}


def group_records(rows, fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in fields)].append(row)
    return grouped


def average_cases(rows, keys, measures, *, positive_only):
    output = []
    for key, values in group_records((r for r in rows if r["rate"] > 0 or not positive_only), keys).items():
        record = {**dict(zip(keys, key, strict=True)), "scenarios": len(values)}
        for name in measures:
            valid = [r[name] for r in values if r[name] is not None]
            record[name] = float(np.mean(valid)) if valid else None
        output.append(record)
    return output


def pairs(rows, keys, measures):
    output = []
    for records in group_records(rows, keys).values():
        by_method = {row["method"]: row for row in records}
        for left, right in permutations(study.METHODS, 2):
            a, b = by_method[left], by_method[right]
            delta = {f"{metric}_delta": a[metric] - b[metric]
                     if a[metric] is not None and b[metric] is not None else None for metric in measures}
            output.append({**{key: a[key] for key in keys}, "method": left, "reference": right, **delta})
    return output


def latency_tables(raw):
    samples = []
    for key, rows in group_records(raw, LATENCY_KEYS).items():
        duration = np.array([r["latency_ns"] for r in rows]) / 1000
        samples.append({**dict(zip(LATENCY_KEYS, key, strict=True)), "repetitions": len(duration),
                        "parameters": rows[0]["parameters"], "median_us": float(np.median(duration)),
                        "p90_us": float(np.percentile(duration, 90))})
    paired = pairs(samples, ("observation", "seed", "query"), LATENCY_METRICS)
    return {
        "latency_raw.csv": raw, "latency_by_seed.csv": samples, "latency_paired_by_seed.csv": paired,
        "latency_summary.csv": run.summarize(samples, ("observation", "query", "method"), LATENCY_METRICS),
        "latency_paired_summary.csv": run.summarize(
            paired, ("observation", "query", "method", "reference"),
            tuple(f"{metric}_delta" for metric in LATENCY_METRICS)),
    }


def build_tables(cases, groups, flips, raw_latency):
    summary_keys = ("observation", "method")
    average = average_cases(cases, ("observation", "seed", "method"), CASE_METRICS, positive_only=True)
    case_pairs = pairs(cases, CASE_KEYS, CASE_METRICS)
    delta_keys = tuple(f"{name}_delta" for name in CASE_METRICS)
    paired = average_cases(case_pairs, ("observation", "seed", "method", "reference"), delta_keys,
                           positive_only=True)
    scenario_summary = ("observation", "scenario", "mode", "rate", "block", "method")
    outcomes = {
        "metrics_by_seed.csv": cases, "group_metrics.csv": groups, "error_decision_counts.csv": flips,
        "scenario_summary.csv": run.summarize(cases, scenario_summary, CASE_METRICS),
        "overall_by_seed.csv": average, "summary.csv": run.summarize(average, summary_keys, CASE_METRICS),
        "paired_scenarios.csv": case_pairs, "paired_by_seed.csv": paired,
        "paired_scenario_summary.csv": run.summarize(case_pairs, (*scenario_summary, "reference"), delta_keys),
        "paired_summary.csv": run.summarize(paired, (*summary_keys, "reference"), delta_keys),
    }
    return {**outcomes, **latency_tables(raw_latency)}


def stability(paired):
    result = []
    for arm in study.ARMS:
        records = [r for r in paired if r["observation"] == arm and r["method"] == "residual_gru"
                   and r["reference"] in ("zero", "locf", "gru", "task_gru")]
        seed_count = len({r["seed"] for r in records})
        coverage = seed_count == len(run.SEEDS) and len(records) == 4 * len(run.SEEDS)
        result.append({"observation": arm, "seed_count": seed_count, "comparisons": len(records),
                       "stable_missing_accuracy_advantage": all(r["missing_reward_delta"] > 0
                                                                for r in records) if coverage else None,
                       "stable_overall_accuracy_advantage": all(r["reward_delta"] > 0
                                                                for r in records) if coverage else None,
                       "criterion": "Positive accuracy difference for each seed and each of four controls"})
    return result


def write_tables(root, cases, groups, flips, raw_latency):
    tables = build_tables(cases, groups, flips, raw_latency)
    for filename, records in tables.items():
        write_csv(root / filename, records)
    run.write_json(root / "stability.json", stability(tables["paired_by_seed.csv"]))
