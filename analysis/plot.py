"""Render once from the independent diagnostic summaries."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

p = Path(__file__).resolve().parent
with (p / "summary.csv").open() as f:
    rows = list(csv.DictReader(f))
with (p / "contrasts.csv").open() as f:
    contrasts = list(csv.DictReader(f))


def get(r, a, m="cost"):
    return next(
        x for x in rows if x["method"] == a and x["regime"] == r and x["metric"] == m
    )


def contrast(c, g="stable", m="cost"):
    r = next(
        x
        for x in contrasts
        if x["policy"] == "winner"
        and x["comparator"] == c
        and x["regime"] == g
        and x["positive_favors_policy"] == m
    )
    return [float(r[k]) for k in ["mean", "low", "high"]]


ink = "#17344a"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#c3cfd5",
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)
fig = plt.figure(figsize=(11, 8.1))
fig.text(
    0.065,
    0.942,
    "CONTINUAL LEARNING     /     ONE FEATURE SLOT                                      26 DEC 2026",
    size=10,
    weight="bold",
    color="#057668",
)
fig.text(
    0.065, 0.88, "Which detector makes the next task easier?", size=22, weight="bold"
)
fig.text(
    0.065,
    0.838,
    "Eight paired runs, each with a fresh predictor and 64 new synthetic worlds. Intervals show 95% uncertainty across runs.",
    size=10,
)
ax = fig.add_axes([0.24, 0.47, 0.33, 0.29])
bx = fig.add_axes([0.665, 0.47, 0.275, 0.29])
names = {
    "current": "Current validation",
    "frequency": "Squared correlation",
    "signed": "Signed correlation",
    "reference": "Initial learned policy",
    "winner": "Selected policy",
    "oracle": "Hindsight minimum",
}
colors = {"winner": "#b2431d", "signed": "#00796a", "current": "#365bab"}


def style(a, title):
    a.set_title(title, loc="left", pad=14, fontsize=11)
    a.tick_params(length=0, pad=6)
    a.grid(axis="x", color="#dee6ed")
    a.set_axisbelow(True)


style(ax, "Future demand resembles the past")
style(bx, "Priorities change after the decision")
for i, name in enumerate(names):
    r = get("stable", name)
    x = float(r["mean"])
    ax.errorbar(
        x,
        i,
        xerr=x - float(r["low"]),
        fmt="o",
        ms=6,
        color=colors.get(name, "#758596"),
        capsize=3,
    )
    ax.text(float(r["high"]) + 0.65, i, f"{x:.1f}", va="center", fontsize=9)
ax.set_yticks(range(6), list(names.values()))
ax.set_ylim(5.5, -0.5)
ax.set_xlim(ax.get_xlim()[0] - 1, ax.get_xlim()[1] + 3.5)
ax.set_xlabel(
    "Restricted labels to reach 75%  •  lower is better", labelpad=9, fontsize=9
)
for name in ["winner", "signed", "current"]:
    y = [float(get(g, name)["mean"]) for g in ["stable", "reversed"]]
    bx.plot([0, 1], y, marker="o", color=colors[name], label=names[name], lw=2)
bx.set_xticks([0, 0.5, 1], ["Stable", "50/50", "Reversed"])
bx.set_xlabel("Mixture of the two demand distributions", labelpad=9, fontsize=9)
bx.legend(loc="best", fontsize=8, frameon=False)
fig.text(0.065, 0.348, "Labels saved by the selected policy", weight="bold", size=13)
fig.text(
    0.065,
    0.305,
    "Positive values favor the selected policy. Brackets give paired 95% t intervals.",
    size=10,
)
for x, k in zip([0.065, 0.36, 0.675], ["current", "signed", "frequency"]):
    m, l, u = contrast(k)
    fig.text(x, 0.248, "Compared with " + names[k].lower(), size=10)
    fig.text(
        x,
        0.205,
        f"{m:+.3f}   [{l:+.3f}, {u:+.3f}]",
        weight="bold",
        size=12,
        color=colors.get(k, ink),
    )
fig.text(
    0.065,
    0.129,
    "Each learner retains one of four proposed features. A miss at 64 labels costs 65. The hindsight minimum uses query\n"
    "outcomes unavailable at decision time. The right panel reweights fixed probe tasks. It does not retrain the policies.\n"
    "These are independent diagnostic runs without a native sealed-evaluation contract.",
    size=10,
    va="top",
    linespacing=1.5,
)
for suffix in ["png", "pdf"]:
    fig.savefig(p / ("slot-value." + suffix), dpi=140)
