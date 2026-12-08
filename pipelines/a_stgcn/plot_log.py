"""Plot training curves from one or more train.py runs (log.csv) to a PNG.

    python -m pipelines.a_stgcn.plot_log a_stgcn_joint_seed0 [more runs ...] --output curves.png

Runs are folder names under TSL_DATA_ROOT/checkpoints/ or paths. Two panels (no
dual axis): validation top-1 / top-5 (%) and training loss, per epoch; the best
validation top-1 (the epoch best.pt keeps) is marked.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tsl import config as tsl_config

# Categorical slots 1-4 of the validated default palette, in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def read_log(run_dir: Path) -> dict[str, list[float]]:
    with (run_dir / "log.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def _style(ax, ylabel: str) -> None:
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def plot(runs: list[Path], output: Path) -> Path:
    fig, (acc, loss) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    single = len(runs) == 1
    for i, run in enumerate(runs):
        log = read_log(run)
        ep = log["epoch"]
        color = SERIES[i % len(SERIES)]
        name = run.name
        if single:  # one run: top-1 and top-5 are the two series
            acc.plot(ep, log["val_top5"], color=SERIES[1], lw=2, label="Val top-5")
            acc.plot(ep, log["val_top1"], color=SERIES[0], lw=2, label="Val top-1")
            acc.annotate("top-5", (ep[-1], log["val_top5"][-1]), xytext=(6, 0),
                         textcoords="offset points", va="center", color=TEXT)
            acc.annotate("top-1", (ep[-1], log["val_top1"][-1]), xytext=(6, 0),
                         textcoords="offset points", va="center", color=TEXT)
            loss.plot(ep, log["train_loss"], color=SERIES[0], lw=2)
        best = max(range(len(ep)), key=lambda j: (log["val_top1"][j], -j))
        best_text = f"best {log['val_top1'][best]:.2f}% (epoch {ep[best]:.0f})"
        if not single:  # several runs: top-1 per run, best in the legend (labels would collide)
            acc.plot(ep, log["val_top1"], color=color, lw=2, label=f"{name}: {best_text}")
            loss.plot(ep, log["train_loss"], color=color, lw=2, label=name)
        acc.plot(ep[best], log["val_top1"][best], "o", ms=8, color=color if not single
                 else SERIES[0], mec="white", mew=2, zorder=5)
        if single:
            acc.annotate(best_text, (ep[best], log["val_top1"][best]), xytext=(0, -22),
                         textcoords="offset points", ha="center", color=TEXT, fontsize=9)

    _style(acc, "Validation accuracy (%)")
    acc.set_ylim(0, 100)
    acc.legend(frameon=False, loc="lower right", labelcolor=TEXT)
    _style(loss, "Training loss")
    loss.set_xlabel("Epoch", color=MUTED)
    title = f"Pipeline A training: {runs[0].name}" if single else "Pipeline A training"
    fig.suptitle(title, x=0.125, ha="left", color=TEXT, fontsize=13)
    loss.text(0, -0.32, "Loss includes label smoothing 0.1 and MixUp on half the batches, so it "
              "stays well above 0.", transform=loss.transAxes, color=MUTED, fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", help="run folder names or paths")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    root = tsl_config.data_root() / "checkpoints"
    runs = [Path(r) if Path(r).is_dir() else root / r for r in args.runs]
    print(plot(runs, args.output))


if __name__ == "__main__":
    main()
