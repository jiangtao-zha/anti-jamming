"""Independently check saved Chapter 4 ticket evidence against the per-step logs."""

import argparse
import csv
import gzip
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch

from scripts.chapter4 import baseline
from scripts.chapter4.missing import VARIANTS, TicketGRU
from scripts.chapter4.run import METHODS, PROFILES, SCENARIOS, SEEDS, SPLITS, build_banks


def check_steps(file, banks, masks, metrics, pair, *, methods=METHODS):
    categories = banks["test"]
    indices = np.indices(categories.shape)
    spots = categories.size
    total = 0
    with gzip.open(file, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for scenario, mask in zip(SCENARIOS, masks["test"], strict=True):
            records = list(islice(reader, spots))
            assert len(records) == spots and all(row["scenario"] == scenario.key for row in records)

            def column(name, dtype=int):
                return np.array([row[name] for row in records], dtype=dtype)

            np.testing.assert_array_equal(column("episode"), indices[0].ravel())
            np.testing.assert_array_equal(column("step"), indices[1].ravel())
            np.testing.assert_array_equal(column("category"), categories.ravel())
            np.testing.assert_array_equal(column("missing"), mask.ravel())
            target = column("correct_desk")
            np.testing.assert_array_equal(target, baseline.archive.CORRECT_DESK[categories].ravel())
            observed = ~mask.ravel()
            for method in methods:
                expected = metrics[str(SEEDS[pair]), scenario.key, method]
                action = column(f"{method}_choice")
                error = column(f"{method}_mse", float)
                np.testing.assert_array_equal(action[observed], column("full_choice")[observed])
                np.testing.assert_array_equal(error[observed], 0)
                assert np.isfinite(error).all()
                reward = action == target
                assert np.isclose(reward.mean(), float(expected["reward"]), rtol=0, atol=1e-12)
                if mask.any():
                    assert np.isclose(reward[~observed].mean(), float(expected["missing_reward"]), rtol=0, atol=1e-12)
                    assert np.isclose(error[~observed].mean(), float(expected["missing_mse"]), rtol=0, atol=1e-9)
                else:
                    assert expected["missing_reward"] == expected["missing_mse"] == ""
            total += spots
        assert next(reader, None) is None
    return total


def verify(root):
    torch.set_num_threads(1)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    profile = PROFILES[config["profile"]]
    audit = {a["pair"]: a for a in json.loads((root / "verification.json").read_text(encoding="utf-8"))}
    with (root / "metrics_by_seed.csv").open(newline="", encoding="utf-8") as handle:
        metrics = {(r["seed"], r["scenario"], r["method"]): r for r in csv.DictReader(handle)}
    assert len(metrics) == len(profile.pairs) * len(SCENARIOS) * len(METHODS)
    archives = [baseline.original_holdout(), *(baseline.original_paths(pair) for pair in profile.pairs)]
    seen = {r.astype(np.uint8).tobytes() for bank in archives for r in bank}
    total = 0
    for pair in profile.pairs:
        item = audit[pair]
        assert all(item[k] for k in ("zero_missing_bitwise_equal", "observed_bitwise_equal",
                                     "matches_archived_step_rewards", "frozen_weights_unchanged"))
        directory = root / f"seed-{SEEDS[pair]}"
        ppo = baseline.load_frozen(directory / "complete_cppo.pt", pair)
        assert baseline.fingerprint(ppo) == item["frozen_weights_sha256"]
        for variant in VARIANTS:
            model = torch.load(directory / f"{variant.key}.pt", weights_only=True, map_location="cpu")
            TicketGRU(model["dimension"], variant, model["hidden"]).load_state_dict(model["weights"])
        banks, masks, provenance = build_banks(profile, pair, seen)
        assert provenance == json.loads((directory / "split.json").read_text(encoding="utf-8"))
        with np.load(directory / "trajectories_and_masks.npz", allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["scenario_ids"], [s.key for s in SCENARIOS])
            for split in SPLITS:
                np.testing.assert_array_equal(stored[split], banks[split])
                np.testing.assert_array_equal(stored[f"{split}_mask"], masks[split])
        total += check_steps(directory / "test_steps.csv.gz", banks, masks, metrics, pair)
        print(f"Verified seed {SEEDS[pair]}: split, masks, checkpoints and per-step decisions")
    print(f"Verified {len(profile.pairs)} paired seeds, {total} time rows and {total * len(METHODS)} decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    verify(parser.parse_args().run_dir)
