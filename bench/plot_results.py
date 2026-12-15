"""Plot speed-up charts from docs/results/*.csv into docs/charts/*.svg."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
CHARTS = ROOT / "docs" / "charts"

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
SERIES = ["#257de0", "#f47230"]

IMPLS = {"Triton": "triton_ms", "CUDA": "cuda_ms"}
MASKS = {"Full": "Full", "Causal": "Causal"}
KERNELS = {
    "softmax": {"x": "shape", "base": "pytorch_ms", "series": IMPLS},
    "layernorm": {"x": "shape", "base": "pytorch_ms", "series": IMPLS},
    "matmul": {"x": "shape", "base": "pytorch_ms", "series": IMPLS},
    "attention": {"x": "seq_len", "base": "sdpa_ms", "series": MASKS},
}
TITLES = {
    "softmax": "Softmax, 4096 rows",
    "layernorm": "LayerNorm, 4096 rows",
    "matmul": "Matmul, square MxKxN",
    "attention": "Flash-attention forward, Triton",
}
BASE_NAME = {"attention": "SDPA"}


def load(name):
    with open(RESULTS / f"{name}.csv") as f:
        return list(csv.DictReader(f))


def tick(name, value):
    if name == "attention":
        return value
    return value.split("x")[0] if name == "matmul" else value.split("x")[-1]


def series_points(name, rows, dtype, col):
    cfg = KERNELS[name]
    if name == "attention":
        rows = [r for r in rows if r["mask"] == col]
        col = "triton_ms"
    rows = [r for r in rows if r["dtype"] == dtype]
    return [(r[cfg["x"]], float(r[cfg["base"]]) / float(r[col])) for r in rows]


def plot(name):
    rows = load(name)
    cfg = KERNELS[name]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, facecolor=SURFACE)
    ymax = 0.0
    base = BASE_NAME.get(name, "PyTorch")
    for ax, dtype in zip(axes, ["fp16", "fp32"]):
        ax.set_facecolor(SURFACE)
        for i, (label, col) in enumerate(cfg["series"].items()):
            pts = series_points(name, rows, dtype, col)
            if not pts:
                continue
            xs = [tick(name, p[0]) for p in pts]
            ys = [p[1] for p in pts]
            ymax = max(ymax, *ys)
            ax.plot(xs, ys, color=SERIES[i], lw=2, marker="o", ms=5, label=label,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.axhline(1.0, color=TEXT_2, lw=1, ls="--", zorder=2)
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}x")
        ax.set_title(dtype, fontsize=10, color=TEXT, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel(f"Speed-up vs {base}", fontsize=9, color=TEXT)
    axes[0].set_ylim(0, max(2.0, ymax * 1.15))
    fig.text(0.01, 0.9, "Higher is faster. Dashed line: same speed as " + base + ".",
             fontsize=8, color=TEXT_2)
    xlabel = "Seq len" if name == "attention" else ("M = K = N" if name == "matmul" else "Columns")
    for ax in axes:
        ax.set_xlabel(xlabel, fontsize=9, color=TEXT_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncol=len(labels))
    fig.suptitle(f"{TITLES[name]}, Tesla T4", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    CHARTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHARTS / f"{name}.svg", facecolor=SURFACE, metadata={"Date": None})
    plt.close(fig)


def main():
    plt.rcParams["svg.hashsalt"] = "tiny-kernels"
    for name in KERNELS:
        plot(name)
        print(f"wrote docs/charts/{name}.svg")


if __name__ == "__main__":
    main()
