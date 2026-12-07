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
    fig.text(0.5, 0.015, "One matched run per workflow. Token telemetry unavailable.",
             ha="center", fontsize=9)
    fig.set_constrained_layout_pads(h_pad=0.16)
    fig.savefig(output, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fault = commands.add_parser("inject")
    fault.add_argument("csv", type=Path)
    chart = commands.add_parser("plot")
    chart.add_argument("measurement", type=Path)
    chart.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "inject":
        print(json.dumps(inject(args.csv), indent=2))
    else:
        plot(args.measurement, args.output)


if __name__ == "__main__":
    main()
