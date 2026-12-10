"""Verify archived V7 data, paired effects, and agreement with the reported V7 evaluation."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import office_hybrid_resources as env
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.analyze_office_scheme_d_hybrid_v2 import read_arrays
from scripts.benchmark_ticket_routing import CORRECT_DESK
from scripts.office_scheme_d_hybrid_v7 import CONDITIONS, PAIRS, csv_rows, test_track


# Independently recorded results from the earlier action-table replay; used only for
# post-evaluation reproducibility checks, never to select models or parameter values.
REPORTED_MEANS = {
    "joint": 0.661956639206726, "A": 0.6444451301319684, "B": 0.6085695780702364,
    "C": 0.6757644142430557, "D": 0.5601700371484444, "E": 0.7005996777870234,
}
REPORTED_JOINT_SEEDS = {
    42: 0.6938526206502538, 43: 0.6878121386038717, 44: 0.7014848237306534,
    45: 0.5350431210366489, 46: 0.6915904920122028,
}


def check_score(raw, prefix, category, required):
    desk = raw[f"{prefix}__desk_by_case"][category]
    fraction = raw[f"{prefix}__fraction_by_case"][category]
    low, high = np.moveaxis(env.BUDGET_WINDOWS[desk], -1, 0)
    budget = low + fraction * (high - low)
    routed = desk == CORRECT_DESK[category]
    used = np.minimum(budget, required) * routed
    complete = routed & (budget >= required)
    service = env.COMPLETION_VALUE * complete + env.PROGRESS_VALUE * used / required
    cost = env.COST_PER_MINUTE * budget
    reward = service - cost
    for key, value in {"budget": budget, "routed": routed, "used": used,
                       "complete": complete, "reward": reward}.items():
        np.testing.assert_array_equal(raw[f"{prefix}__{key}"], value)
    return {"reward": reward.mean(), "route_accuracy": routed.mean(), "completion": complete.mean(),
            "budget_minutes": budget.mean(), "used_minutes": used.mean(),
            "unused_minutes": (budget - used).mean(), "service_value": service.mean(),
            "capacity_cost": cost.mean()}


def verify(run):
    protocol = read_json(run / "protocol.json")
    summary = read_json(run / "summary.json")
    require(protocol["conditions"] == [{"group": group, "bias_pct": bias} for group, bias in CONDITIONS]
            and protocol["seed_pairs"] == [list(pair) for pair in PAIRS]
            and protocol["primary_group"] == "A", "Locked conditions changed")
    require(digest(run / "protocol.json") == summary["protocol_sha256"], "Protocol fingerprint mismatch")
    for entry in (protocol["prepared_sha256"], summary["result_sha256"]):
        for file, expected_hash in entry.items():
            require(digest(run / file) == expected_hash, f"Evidence hash changed: {file}")
    models = read_json(run / "model_fingerprints.json")
    require(len(models) == 10 and all(m["forward_matches_v6_bitwise"] and
            digest(Path(m["checkpoint"])) == m["checkpoint_sha256"] for m in models),
            "Frozen model evidence incomplete")
    track = read_arrays(run / "fresh_test.npz")
    for key, value in test_track().items():
        np.testing.assert_array_equal(track[key], value)
    category, required = track["category"], track["required"]
    require(category.shape == (1024, 16), "Wrong test trajectory shape")
    raw = read_arrays(run / "test_outcomes.npz")

    metrics = csv_rows(run / "per_seed_metrics.csv")
    pairs = csv_rows(run / "paired_effects.csv")
    require(len(metrics) == 30 and len(pairs) == 25, "Incomplete result table")
    reference = check_score(raw, "category_expected_optimum", category, required)["reward"]
    np.testing.assert_allclose(reference, summary["theory"]["same_test_realized"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(reference, 0.7302746900389326, atol=1e-12, rtol=0)
    for row in metrics:
        group, seed = row["group"], int(row["seed"])
        prefix = f"cppo_{seed}" if group == "joint" else f"standard_{group}_{seed}"
        verified = check_score(raw, prefix, category, required)
        verified["theory_gap_test"] = reference - verified["reward"]
        for key, value in verified.items():
            np.testing.assert_allclose(float(row[key]), value, rtol=0, atol=1e-12)
        if group == "joint":
            np.testing.assert_allclose(verified["reward"], REPORTED_JOINT_SEEDS[seed], rtol=0, atol=1e-12)
    for group, previous in REPORTED_MEANS.items():
        group_rows = [r for r in metrics if r["group"] == group]
        require([(int(r["seed"]), int(r["path"])) for r in group_rows] == list(PAIRS), "Seed pairs changed")
        for metric, recorded in summary["scores"][group].items():
            values = np.array([float(r[metric]) for r in group_rows])
            for key, value in {"mean": values.mean(), "sd": values.std(ddof=1),
                               "min": values.min(), "max": values.max()}.items():
                np.testing.assert_allclose(recorded[key], value, rtol=0, atol=1e-12)
        np.testing.assert_allclose(summary["scores"][group]["reward"]["mean"], previous, rtol=0, atol=1e-12)
    require({(row["group"], int(row["seed"])) for row in pairs} ==
            {(group, seed) for group, _ in CONDITIONS for seed, _ in PAIRS}, "Incomplete paired evaluation")
    for row in pairs:
        group, seed = row["group"], int(row["seed"])
        require((group, int(row["bias_pct"])) in CONDITIONS, "Unexpected fixed-prior condition")
        prefix, joint = f"standard_{group}_{seed}", f"cppo_{seed}"
        old = f"standard_A_{seed}"
        desk = raw[f"{prefix}__desk_by_case"]
        np.testing.assert_array_equal(desk, raw[f"{old}__desk_by_case"])
        bias = int(row["bias_pct"]) / 100
        prior_minutes = env.DEFAULT_MINUTES[desk] * (1 + bias)
        lower, upper = np.moveaxis(env.BUDGET_WINDOWS[desk], -1, 0)
        np.testing.assert_array_equal(raw[f"{prefix}__fraction_by_case"],
                                      (prior_minutes - lower) / (upper - lower))
        joint_desk = raw[f"{joint}__desk_by_case"][category]
        minutes = env.DEFAULT_MINUTES[joint_desk] * (1 + bias)
        low, high = np.moveaxis(env.BUDGET_WINDOWS[joint_desk], -1, 0)
        minutes = low + (minutes - low) / (high - low) * (high - low)
        routed = joint_desk == CORRECT_DESK[category]
        used = np.minimum(required, minutes) * routed
        same_route = (env.COMPLETION_VALUE * (routed & (minutes >= required))
                      + env.PROGRESS_VALUE * used / required - env.COST_PER_MINUTE * minutes)
        np.testing.assert_array_equal(same_route, raw[f"{prefix}__cppo_route_fixed_reward"])
        j, s, a = (raw[f"{name}__reward"] for name in (joint, prefix, old))
        for key, values in {"cppo_minus_standard": j-s, "cppo_budget_only_gain": j-same_route,
                            "cppo_route_component": same_route-s, "standard_budget_only_vs_a": s-a}.items():
            np.testing.assert_allclose(float(row[key]), values.mean(), rtol=0, atol=1e-12)
        require((row["cppo_wins"] == "True") == (j.mean() > s.mean()), "Paired win mismatch")
    for group, _ in CONDITIONS:
        group_rows = [r for r in pairs if r["group"] == group]
        for key, recorded in summary["paired"][group].items():
            if key == "cppo_wins":
                require(recorded == sum(r[key] == "True" for r in group_rows), "Paired win total mismatch")
                continue
            values = np.array([float(r[key]) for r in group_rows])
            for stat, value in {"mean": values.mean(), "sd": values.std(ddof=1),
                                "min": values.min(), "max": values.max()}.items():
                np.testing.assert_allclose(recorded[stat], value, rtol=0, atol=1e-12)

    png = sorted((run / "figures").glob("*.png"))
    pdf = sorted((run / "figures").glob("*.pdf"))
    require(len(png) == len(pdf) == 4 and [p.stem for p in png] == [p.stem for p in pdf], "Missing figures")
    for path in png:
        with Image.open(path) as img:
            img.verify()
    for path in pdf:
        require(path.read_bytes().startswith(b"%PDF-"), f"Invalid PDF: {path}")
    write_json(run / "verification.json", {
        "status": "PASS", "checkpoint_files_verified": len(models), "frozen_evaluations_recomputed": len(metrics),
        "paired_effects_recomputed": len(pairs), "same_test_results_match_prior_report_atol": 1e-12,
        "figures_verified": {str(p.relative_to(run)): digest(p) for p in [*png, *pdf]},
    })
    print("PASS: 30 frozen evaluations and 25 paired effects recomputed, previous results matched, 8 plot files verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    verify(parser.parse_args().run)
