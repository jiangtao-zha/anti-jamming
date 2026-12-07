"""Check the observation/objective study against its archives and retained per-step evidence."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from scripts.chapter4 import baseline, observation_objective as study, run, supplement
from scripts.chapter4.verify import check_steps


def check_mask_pair(partial, complete):
    shared = ("scenario", "episode", "step", "category", "correct_desk", "missing", "age", "switch",
              "full_choice", "full_p_correct", "full_mse", "zero_mse", "locf_mse", "gru_mse")
    masked_zero_choices = set()
    with (
        gzip.open(partial, "rt", encoding="utf-8", newline="") as before,
        gzip.open(complete, "rt", encoding="utf-8", newline="") as after,
    ):
        for left, right in zip(csv.DictReader(before), csv.DictReader(after), strict=True):
            assert all(left[name] == right[name] for name in shared), left["scenario"]
            if right["missing"] == "1":
                masked_zero_choices.add(right["zero_choice"])
    assert len(masked_zero_choices) == 1, "Complete outages must give the null-input policy a constant action"


def verify(root):
    torch.set_num_threads(1)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    pairs = config["seed_pairs"]
    assert (config["ppo_episodes"], config["ppo_update_interval"]) == (study.BUDGET, study.INTERVAL)
    assert config["methods"] == list(study.METHODS)
    banks, masks, _, archived, files = study.reference_inputs(pairs)
    assert files == {int(seed): table for seed, table in config["archived_inputs_sha256"].items()}
    audits = {(a["observation"], a["seed"]): a for a in
              json.loads((root / "verification.json").read_text(encoding="utf-8"))}
    assert len(audits) == len(pairs) * len(study.OBSERVATIONS)
    metrics = {}
    for item in supplement.read_csv(root / "metrics_by_seed.csv"):
        group = metrics.setdefault((item["observation"], item["seed"]), {})
        key = item["seed"], item["scenario"], item["method"]
        assert key not in group
        group[key] = item
    logs = supplement.read_csv(root / "training.csv")
    count = 0
    for pair in pairs:
        seed = run.SEEDS[pair]
        frozen = supplement.trial_dir(study.REFERENCE, study.BUDGET, study.INTERVAL, seed)
        agent = baseline.load_frozen(frozen / "complete_cppo.pt", pair)
        digest = baseline.fingerprint(agent)
        assert digest == archived[pair]["frozen_weights_sha256"]
        study.frozen_gru(frozen / "gru.pt", study.ORIGINAL)
        raw = []
        for observation in study.OBSERVATIONS:
            audit = audits[observation, seed]
            assert digest == audit["reference_weights_sha256"]
            assert all(audit[k] for k in ("frozen_weights_unchanged", "zero_missing_bitwise_equal",
                                          "observed_bitwise_equal"))
            destination = study.trial_path(root, observation, seed)
            _, epoch = study.frozen_gru(destination / "task_gru.pt", study.TASK_AWARE)
            steps = [r for r in logs if r["seed"] == str(seed) and r["observation"] == observation
                     and r["method"] == "task_gru"]
            best = min(steps, key=lambda r: float(r["validation_loss"]))
            assert epoch == int(best["epoch"]) == audit["task_selected_epoch"]
            assert len(steps) == audit["task_epochs"] <= config["gru"]["max_epochs"]
            np.testing.assert_allclose([float(r["validation_loss"]) for r in steps],
                                       [float(r["validation_mse"]) + float(r["validation_task_loss"])
                                        for r in steps], rtol=0, atol=1e-12)
            table = metrics[observation, str(seed)]
            assert len(table) == len(run.SCENARIOS) * len(study.METHODS)
            log = destination / "test_steps.csv.gz"
            count += check_steps(log, banks[pair], masks[pair], table, pair, methods=study.METHODS)
            raw.append(log)
        check_mask_pair(*raw)
        print(f"Verified seed {seed}: matched masks and trajectory, missing-label control, frozen and selected weights",
              flush=True)
    print(f"Verified {len(audits)} study endpoints, {count:,} time rows and {count * len(study.METHODS):,} decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    verify(parser.parse_args().run_dir)
