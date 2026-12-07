"""Plot per-experiment curves and summarize explicitly supplied validation runs."""
import argparse
import json
import os
from tempfile import gettempdir
from pathlib import Path

import pandas as pd


def plot_training(directory):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "finatent-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    log = pd.read_csv(directory / "training_log.csv")
    for name, columns, ylabel in (
        ("loss_curve", ["train_loss", "validation_loss"], "Huber loss"),
        ("rank_ic_curve", ["validation_rank_ic"], "Validation Mean RankIC"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        for col in columns:
            ax.plot(log["epoch"], log[col], label=col)
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", dpi=150)
        plt.close(fig)


def summarize(directories, output):
    rows, alignment = [], None
    for directory in map(Path, directories):
        metadata = json.loads((directory / "experiment_metadata.json").read_text())
        if metadata["status"] != "complete":
            raise ValueError(f"Incomplete experiment: {directory}")
        current = metadata["alignment"][metadata["model"]]
        if alignment is not None and alignment != current:
            raise ValueError(f"Sample mismatch: {directory}")
        alignment = current
        metrics = json.loads((directory / "validation_metrics.json").read_text())
        rows.append({
            "model": metadata["model"], "best_epoch": metrics["epoch"],
            "validation_rank_ic": metrics["mean_rank_ic"], "rank_ic_ir": metrics["rank_ic_ir"],
            "mae": metrics["mae"], "rmse": metrics["rmse"],
            "trainable_parameters": metadata["trainable_parameters"],
            "experiment_directory": str(directory),
        })
    frame = pd.DataFrame(rows)
    if frame["model"].duplicated().any():
        raise ValueError("Supply exactly one run per model")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(frame.to_string(index=False))
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.directories, args.output)


if __name__ == "__main__":
    main()
