"""Read-only Scheme D archive diagnostics. Requires only Python 3.11+."""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

V7 = Path("results/workflow/office-scheme-d-hybrid-v7")
V4 = Path("results/workflow/chapter4-scheme-d-gru-cppo-v4")
V3 = V4.with_name("chapter4-scheme-d-gru-cppo-v3")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(root, files):
    errors = []
    for name, expected in files.items():
        path = root / name
        if not path.is_file():
            errors.append(f"missing {path}")
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                errors.append(f"SHA256 mismatch {path}")
    require(not errors, "\n".join(errors[:10]) + f"\n{len(errors)} file errors")


def check_rows(path, match, field, expected):
    with path.open(encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if all(r[k] == v for k, v in match.items())]
    require(sorted(int(r["seed"]) for r in rows) == list(range(42, 47)), f"seeds {match}")
    value = statistics.mean(float(r[field]) for r in rows)
    require(abs(value - expected) <= 0.000005, f"{match} {field} {value}")
    print(match, field, round(value, 7))


def check(root, chapter, listing):
    run = root / (V7 if chapter == 3 else V4)
    core = (load(run / "environment_check.json")["v6_core_source_hashes"] if chapter == 3
            else load(run / "environment/environment.json")["core"])
    require(len(core) == 18, "expected 18 core files")
    verify(root, core)
    if listing:
        for key in sorted(core):
            print(core[key], key)
    if chapter == 3:
        report = load(run / "verification.json")
        require(report["status"] == "PASS", report)
        files = {m["checkpoint"]: m["checkpoint_sha256"] for m in load(run / "model_fingerprints.json")}
        require(len(files) == 10, "expected ten checkpoints")
        verify(root, files)
        verify(run, report["figures_verified"])
        for bias, target in [(-10, .10179), (-5, .05339), (0, .01751), (5, -.01381), (10, -.03864)]:
            check_rows(run / "paired_effects.csv", {"bias_pct": str(bias)}, "cppo_minus_standard", target)
    else:
        for folder in (V3, V4):
            files = load(root / folder / "delivery_manifest.json")["files"]
            subset = {p: v["sha256"] for p, v in files.items() if folder == V4 or Path(p).parent != Path(".")}
            verify(root, subset)
            print(folder.name, len(subset), "delivery files")
        for stage in ("environment", "validation", "test", "analysis"):
            record = load(run / stage / "verification.json")
            require(record["verdict"] == "PASS", stage)
            verify(root, record["subjects"])
            if stage == "validation":
                require(record["stats"]["selected"] == "D", "unexpected selection")
        report = load(run / "scientific_acceptance.json")
        require(report["verdict"] == "PASS", "scientific acceptance")
        verify(root, report["subjects"])
        print("native_review", report["native_review"])
        for obs, field, target in [("complete", "own_zero_reward", .09937),
                                   ("complete", "own_locf_reward", .05713),
                                   ("complete", "recovery", .50678),
                                   ("partial", "own_zero_reward", -.07006)]:
            check_rows(run / "analysis/seed.csv", dict(obs=obs, scope="nonzero", subset="all", method="V1"), field, target)
    print(f"Chapter {chapter}: archive checks PASS (not an inference replay)")
    return core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ch3", type=Path)
    parser.add_argument("--ch4", type=Path)
    parser.add_argument("--list-core", action="store_true")
    args = parser.parse_args()
    if not (args.ch3 or args.ch4):
        parser.error("specify --ch3 ROOT and/or --ch4 ROOT")
    cores = [check(root, n, args.list_core) for n, root in [(3, args.ch3), (4, args.ch4)] if root]
    require(cores[0] == cores[-1], "different core source manifests")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Archive check failed: {exc}")
