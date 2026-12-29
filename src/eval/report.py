"""Aggregate multi-round flywheel metrics into CSV, Markdown summary, and evolution curves."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def generate_report(rows: list[dict[str, Any]], reports_dir: Path, title: str = "Scheme B Evolution Report") -> dict[str, str]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "metrics.csv"
    md_path = reports_dir / "summary.md"
    fig_path = reports_dir / "figures" / "evolution_curves.png"

    fieldnames = [
        "run_tag",
        "mode",
        "strategy",
        "round",
        "train_images",
        "added_human",
        "added_pseudo",
        "annotation_source",
        "det_precision",
        "det_recall",
        "det_hmean",
        "rec_exact_acc",
        "rec_1_minus_ned",
        "e2e_f1",
        "e2e_1_minus_ned",
        "effort_box_change_rate",
        "effort_text_edit_rate",
    ]

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            ov = row["overall"]
            eff = row.get("effort", {})
            writer.writerow(
                {
                    "run_tag": row["run_tag"],
                    "mode": row["mode"],
                    "strategy": row["strategy"],
                    "round": row["round"],
                    "train_images": row["train_images"],
                    "added_human": row["added_human"],
                    "added_pseudo": row["added_pseudo"],
                    "annotation_source": row["annotation_source"],
                    "det_precision": ov["det_precision"],
                    "det_recall": ov["det_recall"],
                    "det_hmean": ov["det_hmean"],
                    "rec_exact_acc": ov["rec_exact_acc"],
                    "rec_1_minus_ned": ov["rec_1_minus_ned"],
                    "e2e_f1": ov["e2e_f1"],
                    "e2e_1_minus_ned": ov["e2e_1_minus_ned"],
                    "effort_box_change_rate": eff.get("box_change_rate", 0.0),
                    "effort_text_edit_rate": eff.get("text_edit_rate", 0.0),
                }
            )

    has_dry_run = any(r["mode"] == "dry-run" for r in rows)
    lines = [f"# {title}", ""]
    if has_dry_run:
        lines.extend(
            [
                "> **NOTE (`dry-run`)**: Below metrics come from the deterministic pipeline simulator for verifying data flow, leakage guards, Label Studio JSON round-trips, and active-learning plumbing. Re-run with `--mode real` on public datasets for benchmark accuracy.",
                "",
            ]
        )

    lines.extend(
        [
            "| Strategy | Round | TrainImgs | +Human/+Pseudo | Det Hmean | Rec Acc | E2E F1 | E2E 1-NED | Box Chg | Text Edit |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in rows:
        ov = row["overall"]
        eff = row.get("effort", {})
        lines.append(
            f"| `{row['strategy']}` | {row['round']} | {row['train_images']} | "
            f"{row['added_human']}/{row['added_pseudo']} | "
            f"{ov['det_hmean']:.4f} | {ov['rec_exact_acc']:.4f} | "
            f"{ov['e2e_f1']:.4f} | {ov['e2e_1_minus_ned']:.4f} | "
            f"{eff.get('box_change_rate', 0.0):.4f} | {eff.get('text_edit_rate', 0.0):.4f} |"
        )

    # Compare final round active vs random if both present
    finals = {r["strategy"]: r for r in rows if r["round"] == max(x["round"] for x in rows)}
    if "active" in finals and "random" in finals:
        df1 = finals["active"]["overall"]["e2e_f1"] - finals["random"]["overall"]["e2e_f1"]
        dned = finals["active"]["overall"]["e2e_1_minus_ned"] - finals["random"]["overall"]["e2e_1_minus_ned"]
        lines.extend(
            [
                "",
                "## Active vs Random (Final Round)",
                f"- Δ `E2E F1`: **{df1:+.4f}**",
                f"- Δ `E2E 1-NED`: **{dned:+.4f}**",
            ]
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    outputs = {"csv": str(csv_path), "markdown": str(md_path)}
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        metric_specs = [
            ("det_hmean", "Detection Hmean"),
            ("rec_exact_acc", "Rec Exact Acc (Matched)"),
            ("e2e_f1", "End-to-End F1"),
        ]
        strategies = sorted({r["strategy"] for r in rows})
        for ax, (key, label) in zip(axes, metric_specs):
            for strat in strategies:
                sub = sorted([r for r in rows if r["strategy"] == strat], key=lambda x: x["round"])
                xs = [r["round"] for r in sub]
                ys = [r["overall"][key] for r in sub]
                ax.plot(xs, ys, marker="o", label=strat)
            ax.set_title(label)
            ax.set_xlabel("Round")
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(fig_path, dpi=140)
        plt.close(fig)
        outputs["figure"] = str(fig_path)
    except ImportError:
        pass

    return outputs
