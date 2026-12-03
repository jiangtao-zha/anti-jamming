"""Recheck the paired supplement weights, PPO prefixes and per-step evaluations."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark_ticket_routing import CORRECT_DESK, LENGTH
from scripts.chapter4 import baseline, run, supplement as study
from scripts.chapter4.missing import TicketGRU
from scripts.chapter4.verify import check_steps


def check_ppo(directory, expected, pair, interval, episodes, audit):
    with np.load(directory / "ppo_steps.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["categories"], expected[:episodes])
        action = raw["choices"]
        actual = raw["rewards"]
        np.testing.assert_array_equal(actual, action == CORRECT_DESK[expected[:episodes]])
    steps = episodes * LENGTH
    archived = min(steps, baseline.archive.STEPS)
    with np.load(baseline.ARCHIVE_DIR / f"pair-{pair}" / "actual-rewards.npz", allow_pickle=False) as old:
        np.testing.assert_array_equal(actual.ravel()[:archived], old[f"{baseline.MODE}-{interval}"][:archived])
    updates = study.read_csv(directory / "ppo_updates.csv")
    assert len(updates) == audit["ppo_updates"] == steps // interval
    assert audit["ppo_adam_updates"] == steps // baseline.archive.MINIBATCH * baseline.archive.EPOCHS
    np.testing.assert_array_equal([int(row["steps"]) for row in updates], np.arange(interval, steps + 1, interval))
    np.testing.assert_allclose([float(row["rollout_reward"]) for row in updates], actual.reshape(-1, interval).mean(axis=1))
    n = len(updates)
    assert np.isfinite([[float(row[key]) for key in ("actor_loss", "critic_loss")] for row in updates]).all()
    assert int(study.read_csv(directory / "ppo_checkpoints.csv")[-1]["updates"]) == n
    return action, actual, updates


def check_grus(directory, profile):
    for variant in study.VARIANTS_IN_STUDY:
        rows = study.read_csv(directory / f"{variant.key}_training.csv")
        seen = [float(row["validation_mse"]) for row in rows]
        best = int(np.argmin(seen)) + 1
        assert len(rows) <= study.EPOCHS[profile]
        assert all(int(row["selected_epoch"]) == best for row in rows)
        saved = torch.load(directory / f"{variant.key}.pt", weights_only=True, map_location="cpu")
        assert saved["epoch"] == best and saved["variant"] == asdict(variant)
        TicketGRU(saved["dimension"], variant, saved["hidden"]).load_state_dict(saved["weights"])


def verify(root):
    torch.set_num_threads(1)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    profile = config["profile"]
    budget = study.BUDGETS[profile]
    pairs = run.PROFILES[profile].pairs
    source = Path(config["archived_split_directory"])
    banks, masks, hashes = study.fixed_banks(source, pairs)
    assert hashes == config["archived_split_sha256"]
    paths, provenance = study.training_paths(banks, max(budget))
    assert provenance == config["training_paths"]
    audits = {(row["episodes"], row["interval"], row["pair"]): row
              for row in json.loads((root / "verification.json").read_text(encoding="utf-8"))}
    assert len(audits) == len(budget) * len(study.INTERVALS) * len(pairs)
    tables = {}
    for row in study.read_csv(root / "metrics_by_seed.csv"):
        table = tables.setdefault((int(row["episodes"]), int(row["interval"]), row["seed"]), {})
        key = row["seed"], row["scenario"], row["method"]
        assert key not in table
        table[key] = row
    assert len(tables) == len(audits)
    rows_checked = 0
    for pair in pairs:
        seed = run.SEEDS[pair]
        for interval in study.INTERVALS:
            prefixes = []
            for episodes in budget:
                audit = audits[episodes, interval, pair]
                directory = study.trial_dir(root, episodes, interval, seed)
                assert audit["pair"] == pair and audit["seed"] == seed
                assert all(audit[key] for key in ("matches_archived_step_rewards", "frozen_weights_unchanged",
                                                   "zero_missing_bitwise_equal", "observed_bitwise_equal"))
                agent = baseline.load_frozen(directory / "complete_cppo.pt", pair)
                assert baseline.fingerprint(agent) == audit["frozen_weights_sha256"]
                prefixes.append(check_ppo(directory, paths[pair], pair, interval, episodes, audit))
                check_grus(directory, profile)
                metrics = tables[episodes, interval, str(seed)]
                assert len(metrics) == len(study.METHODS) * len(run.SCENARIOS)
                rows_checked += check_steps(directory / "test_steps.csv.gz", banks[pair], masks[pair], metrics,
                                            pair, methods=study.METHODS)
            short, long = prefixes
            for a, b in zip(short[:2], long[:2], strict=True):
                np.testing.assert_array_equal(a, b[:len(a)])
            assert short[2] == long[2][:len(short[2])]
            print(f"Verified seed {seed}, update every {interval} steps: matched PPO prefix, weights and all test rows",
                  flush=True)
    print(f"Verified {len(audits)} paired endpoints, {rows_checked} time rows, "
          f"{rows_checked * len(study.METHODS)} decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    verify(parser.parse_args().run_dir)
