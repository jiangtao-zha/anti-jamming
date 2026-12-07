"""Inject the shared office-pilot fixture and plot measured workflow overhead."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


def inject(source):
    before = source.read_bytes()
    with source.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    row = next(record for record in records if (record["episode"], record["step"]) == ("0", "0"))
    old = row["oracle_desk"]
    row["oracle_desk"] = "people" if old == "finance" else "finance"
    pending = source.with_suffix(".pending")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    pending.replace(source)
    return {"episode": 0, "step": 0, "field": "oracle_desk", "original": old,
            "injected": row["oracle_desk"], "original_sha256": sha256(before).hexdigest(),
            "injected_sha256": sha256(source.read_bytes()).hexdigest()}


def summarize(root):
    """Summarize matched trials from native phase observations and verifier receipts."""
    observations = json.loads((root / "observations.json").read_text())
    trials, quality = {}, []
    for arm, context in observations["arms"].items():
        folder = root / arm
        timing = json.loads((folder / "timing.json").read_text())
        all_reads = [read for phase in context["phases"] for read in phase["documents"]]
        # Version matters when a document was revised during the workflow.
        unique = {(entry["path"], entry["revision"]): entry["bytes"] for entry in all_reads}
        local_bytes = sum(entry["bytes"] for entry in all_reads)
        failed = json.loads((folder / "verify_failed.json").read_text())
        passed = json.loads((folder / "verify_passed.json").read_text())
        fixture = json.loads((folder / "fault.json").read_text())
        ledger = json.loads((folder / "FEEDBACK.json").read_text())
        observed = sha256((folder / "tickets.csv").read_bytes()).hexdigest()
        if (failed["verdict"], passed["verdict"], ledger["feedback"][0]["status"]) != ("FAIL", "PASS", "CLOSED"):
            raise ValueError(f"{arm} did not complete the same fail/repair/verify path")
        if not any((error.get("episode"), error.get("step"), error["field"]) ==
                   (fixture["episode"], fixture["step"], fixture["field"]) for error in failed["errors"]):
            raise ValueError(f"{arm} did not detect the fixture")
        if observed != fixture["original_sha256"] or observed not in passed["subjects"].values():
            raise ValueError(f"{arm} did not independently accept the original CSV")
        quality.append((observed, fixture["injected_sha256"], passed["observed"]))
        trials[arm] = {
            "role_activations": len(context["phases"]),
            "role_handoffs": sum(phase["handoffs"] for phase in context["phases"]),
            "document_bytes": local_bytes,
            "duplicate_document_bytes": local_bytes - sum(unique.values()),
            "observed_external_document_bytes": context["observed_external_document_bytes"],
            "wall_seconds": timing["wall_seconds"],
            "process_seconds": {path.stem: float(path.read_text().splitlines()[0].split()[1])
                                for path in sorted(folder.glob("*.time"))},
            "token_usage": None,
            "regression_tests": context["regression_tests"],
        }
    if len(quality) != 2 or quality[0] != quality[1]:
        raise ValueError("Trials disagree on the fixture or accepted scientific output")
    return {"trials": trials, "accepted_csv_sha256": quality[0][0],
            "injected_csv_sha256": quality[0][1], "scientific_output": quality[0][2]}


def plot(measurement, output):
    import matplotlib.pyplot as plt

    trials = json.loads(measurement.read_text())["trials"]
    items = [
        ("Role activations", "role_activations", 1),
        ("Initial role document reads (kB)", "document_bytes", 1000),
        ("Repeated document reads (kB)", "duplicate_document_bytes", 1000),
        ("Wall time (s)", "wall_seconds", 1),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), layout="constrained")
    fig.suptitle("Office-ticket workflow comparison", fontweight="bold")
    for ax, (label, key, unit) in zip(axes.flat, items, strict=True):
        values = [trials[arm][key] / unit for arm in ("legacy", "lean")]
        bars = ax.barh(["Legacy", "Lean"], values, color=["#52677a", "#087f73"])
        ax.set_title(label, loc="left")
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.25)
        ax.bar_label(bars, fmt="%.1f" if unit == 1000 else "%.0f", padding=4)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#dee6e9", zorder=0)
        ax.set_axisbelow(True)
    fig.text(0.5, 0.025, "One matched run per workflow. Token telemetry unavailable.",
             ha="center", fontsize=9)
    fig.get_layout_engine().set(rect=(0.012, 0.06, 0.976, 0.93), h_pad=0.13)
    fig.savefig(output, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fault = commands.add_parser("inject")
    fault.add_argument("csv", type=Path)
    summary = commands.add_parser("summarize")
    summary.add_argument("root", type=Path)
    chart = commands.add_parser("plot")
    chart.add_argument("measurement", type=Path)
    chart.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "inject":
        print(json.dumps(inject(args.csv), indent=2))
    elif args.command == "summarize":
        print(json.dumps(summarize(args.root), indent=2))
    else:
        plot(args.measurement, args.output)


if __name__ == "__main__":
    main()
