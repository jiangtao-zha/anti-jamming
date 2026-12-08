"""Read source metadata and check mixed-action numerics on stand-alone office examples."""

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.distributions import AffineTransform, Categorical, Normal, TanhTransform, TransformedDistribution
from torch.nn.functional import softplus


BASE = "03f9b0bb508f2d8b58cf7938d5a40093068a3602"
SOURCES = {
    "rl_framework/config.py": ("Config",),
    "rl_framework/ppo_agent.py": ("Actor", "PPOAgent", "sample_action", "evaluate_action", "update"),
    "rl_framework/environment.py": ("reset", "step"),
    "rl_framework/utils.py": ("RolloutBuffer", "decode_action"),
    "rl_framework/agent_factory.py": (),
    "rl_framework/train.py": (),
    "anti_jamming/adapters.py": (),
}
CASES = ("short request", "long request")
WORK = np.array([3.0, 7.0])
DEFAULT_FRACTION = 0.75
SEED = 20261208


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def source_inventory():
    """Record generic declarations and integrity without importing the inspected modules."""
    entries = []
    for name, expected in SOURCES.items():
        data = Path(name).read_bytes()
        pinned = subprocess.check_output(["git", "show", f"{BASE}:{name}"])
        tree = ast.parse(data, filename=name)
        declarations = {item.name for item in ast.walk(tree) if isinstance(item, (ast.ClassDef, ast.FunctionDef))}
        entries.append({"path": name, "sha256": hashlib.sha256(data).hexdigest(),
                        "byte_match_base": data == pinned, "syntax_parses": True,
                        "generic_symbols_found": [symbol for symbol in expected if symbol in declarations]})
    if not all(row["byte_match_base"] for row in entries):
        raise ValueError("Inspected source differs from the supplied office-audit branch")
    return entries


def office_example(case, route, fraction):
    """Two make-believe request types share the same budget and completion rule."""
    budget = 1 + 8 * fraction
    matching_route = case == route
    consumed = np.where(matching_route, np.minimum(WORK[case], budget), 0)
    complete = matching_route & (budget >= WORK[case])
    return budget, consumed, complete, complete.astype(float) - 0.05 * consumed


def squash_unit(latent):
    return 0.5 * (latent.tanh() + 1.0)


def log_unit_jacobian(latent):
    """Log derivative of the fixed transformation, evaluated before rounding."""
    return math.log(2) - 2 * (latent + softplus(-2 * latent))


def parameter_scan():
    rows = []
    for case, name in enumerate(CASES):
        for fraction in np.linspace(0, 1, 21):
            budget, used, complete, reward = office_example(case, case, fraction)
            rows.append({"case": name, "offered_fraction": float(fraction), "budget": float(budget),
                         "consumed": float(used), "complete": int(complete), "reward": float(reward)})
    fixed = []
    for case, name in enumerate(CASES):
        budget, used, complete, reward = office_example(case, case, DEFAULT_FRACTION)
        fixed.append({"case": name, "fraction": DEFAULT_FRACTION, "budget": float(budget),
                      "consumed": float(used), "complete": int(complete), "reward": float(reward)})
        outcomes = {r["complete"] for r in rows if r["case"] == name}
        if outcomes != {0, 1} or not complete:
            raise ValueError("Synthetic cases must have a range of outcomes and a functioning default")
    return rows, fixed


def exercise_numerics():
    """Use fixed synthetic tensors to check the likelihood and its derivatives."""
    torch.manual_seed(SEED)
    two_routes = Categorical(logits=torch.tensor([0.2, -0.2]))
    normal = Normal(torch.tensor(0.0), torch.tensor(math.exp(1)))
    z = normal.sample((8192,))
    z[:2] = torch.tensor([-20.0, 20.0])
    route = two_routes.sample((len(z),))
    normalized = squash_unit(z)
    endings = (normalized == 0) | (normalized == 1)
    if not endings.any():
        raise ValueError("Boundary probes must include rounded endpoints")

    recovered = torch.atanh((2 * normalized - 1).clamp(-1 + 1e-6, 1 - 1e-6))
    old_correction = torch.log(1 - z.tanh().square() + 1e-6)
    old_eval_correction = torch.log(1 - (2 * normalized - 1).square() + 1e-6)
    # In a same-policy ratio the categorical term is identical and cancels.
    old_log_ratio = normal.log_prob(recovered) - old_eval_correction - normal.log_prob(z) + old_correction

    # For interior actions, compare the complete density against an independent Torch distribution.
    interior = z.abs() < 2
    stable_log_jacobian = log_unit_jacobian(z)
    joint = two_routes.log_prob(route) + normal.log_prob(z) - stable_log_jacobian
    oracle = TransformedDistribution(normal, [TanhTransform(), AffineTransform(0.5, 0.5)])
    objective_check = oracle.log_prob(normalized[interior]) + two_routes.log_prob(route[interior])
    torch.testing.assert_close(joint[interior], objective_check, rtol=0, atol=3e-6)
    # Save the latent sample in the fixture. Recompute its likelihood without re-inverting the rounded action.
    retained = z.clone()
    replayed_jacobian = log_unit_jacobian(retained)
    replayed = two_routes.log_prob(route.clone()) + normal.log_prob(retained) - replayed_jacobian
    new_log_ratio = replayed - joint
    torch.testing.assert_close(new_log_ratio, torch.zeros_like(new_log_ratio), rtol=0, atol=0)
    if not torch.isfinite(joint).all():
        raise ValueError("Nonfinite score in the synthetic stress case")
    clip = lambda v: int(((v < math.log(0.8)) | (v > math.log(1.2))).sum())
    if clip(old_log_ratio) == 0:
        raise ValueError("Legacy inversion must fail at least one stress probe")

    # A disposable likelihood gradient check. No simulator or project agent participates.
    logits = torch.nn.Parameter(torch.tensor([0.1, -0.1]))
    location = torch.nn.Parameter(torch.tensor(0.0))
    log_scale = torch.nn.Parameter(torch.tensor(-0.2))
    optimizer = torch.optim.Adam((logits, location, log_scale), lr=0.01)
    observed_route = torch.tensor([0, 1, 1, 0])
    observed_latent = torch.tensor([-0.6, 0.9, -0.2, 1.2])
    weights = torch.tensor([1.0, 1.0, -0.5, -1.0])
    log_likelihood = (Categorical(logits=logits).log_prob(observed_route)
                      + Normal(location, log_scale.exp()).log_prob(observed_latent))
    loss = -(log_likelihood * weights).mean()
    loss.backward()
    gradients = {name: float(parameter.grad.norm()) for name, parameter in
                 (("route_logits", logits), ("latent_mean", location), ("latent_log_scale", log_scale))}
    if not all(math.isfinite(v) and v > 0 for v in gradients.values()):
        raise ValueError("Both synthetic score components must receive finite gradients")
    optimizer.step()
    updates = [int(optimizer.state[p]["step"].item()) for p in (logits, location, log_scale)]
    if updates != [1, 1, 1]:
        raise ValueError("Expected one disposable numerical update per parameter")
    return {
        "scope": "synthetic scalar and categorical fixtures",
        "seed": SEED, "samples": len(z), "rounded_endpoint_samples": int(endings.sum()),
        "legacy_unchanged_ratio_outside_clip": clip(old_log_ratio),
        "retained_latent_ratio_outside_clip": clip(new_log_ratio),
        "maximum_interior_log_density_error": float((joint[interior] - objective_check).abs().max()),
        "legacy_std_for_scale_4": math.sqrt(4.0),
        "explicit_std_for_scale_4": float(Normal(0.0, 4.0).stddev),
        "gradient_norms": gradients, "disposable_adam_steps": updates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("Choose an empty diagnostic directory")
    torch.set_num_threads(1)
    inventory = source_inventory()
    rows, fixed = parameter_scan()
    result = exercise_numerics()
    with (args.output / "synthetic_budget_scan.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / "source_inventory.json", {"base": BASE, "files": inventory})
    write_json(args.output / "synthetic_checks.json", {
        "synthetic_status": "PASS", "radar_restoration_status": "BLOCKED", "radar_runs": 0,
        "numeric": result, "fixed_office_defaults": fixed, "scanned_synthetic_budget_values": 21,
    })
    print(f"PASS: {len(inventory)} source files inventoried, {len(rows)} toy scan points; "
          f"unchanged-policy clip failures {result['legacy_unchanged_ratio_outside_clip']} → "
          f"{result['retained_latent_ratio_outside_clip']}. Radar execution: BLOCKED.")


if __name__ == "__main__":
    main()
