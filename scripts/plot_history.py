"""Display one or more training CSVs as tables and learning curves."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_files", nargs="*", type=Path,
        default=[Path("reports/ex9_history.csv")],
        help="Training histories to compare (default: reports/ex9_history.csv).",
    )
    parser.add_argument("--save", type=Path, help="Save the figure instead of opening a window.")
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for path in args.csv_files:
        history = pd.read_csv(path)
        print(f"\n{path}")
        print(history.to_string(index=False))

        # The original Ex8 CSV used different names and one-based epochs.
        legacy = "train_loss" in history.columns
        history = history.rename(columns={
            "train_loss": "loss", "train_accuracy": "accuracy",
            "validation_loss": "val_loss", "validation_accuracy": "val_accuracy",
        })
        epochs = history["epoch"] if legacy else history["epoch"] + 1
        line, = axes[0].plot(epochs, history["loss"], label=f"{path.stem}: training")
        color = line.get_color()
        axes[0].plot(
            epochs, history["val_loss"], color=color, linestyle="--",
            label=f"{path.stem}: validation",
        )
        axes[1].plot(
            epochs, 100 * history["accuracy"], color=color,
            label=f"{path.stem}: training",
        )
        axes[1].plot(
            epochs, 100 * history["val_accuracy"], color=color, linestyle="--",
            label=f"{path.stem}: validation",
        )

    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=140)
        print("\nSaved:", args.save)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
