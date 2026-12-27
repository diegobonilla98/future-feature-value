"""Regenerate means and paired 95% t intervals from released seed summaries."""

import csv
import itertools
import math
import statistics as stats
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T_CRIT_DF7 = 2.3646242515927844


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def interval(values):
    if len(values) != 8:
        raise ValueError(f"expected 8 independent seeds, got {len(values)}")
    mean = stats.mean(values)
    half = T_CRIT_DF7 * stats.stdev(values) / math.sqrt(len(values))
    return {"mean": mean, "low": mean - half, "high": mean + half}


rows = read("replicates.csv")
regimes = ["stable", "uniform", "reversed"]
methods = ["current", "frequency", "hybrid", "signed", "random", "winner", "reference", "oracle"]
metrics = ["cost", "accuracy", "miss", "retention"]
values = {
    (g, a, m): [float(r["value"]) for r in rows if (r["regime"], r["method"], r["metric"]) == (g, a, m)]
    for g, a, m in itertools.product(regimes, methods, metrics)
}
summary = [
    {"regime": g, "method": a, "metric": m, **interval(values[g, a, m])}
    for g, a, m in itertools.product(regimes, methods, metrics)
]
write("summary.csv", summary)

contrasts = []
for policy in ["winner", "reference"]:
    for regime in regimes:
        for comparator in ["current", "signed", "frequency", "hybrid", "random", "oracle"]:
            for metric in metrics:
                delta = [x - y for x, y in zip(values[regime, comparator, metric], values[regime, policy, metric])]
                if metric in ["accuracy", "retention"]:
                    delta = [-x for x in delta]
                contrasts.append({
                    "regime": regime,
                    "policy": policy,
                    "comparator": comparator,
                    "positive_favors_policy": metric,
                    **interval(delta),
                })
    for regime in ["uniform", "reversed"]:
        for comparator in ["current", "signed"]:
            delta = [
                (s_base - s_policy) - (alt_base - alt_policy)
                for s_base, s_policy, alt_base, alt_policy in zip(
                    values["stable", comparator, "cost"], values["stable", policy, "cost"],
                    values[regime, comparator, "cost"], values[regime, policy, "cost"],
                )
            ]
            contrasts.append({
                "regime": f"stable minus {regime}",
                "policy": policy,
                "comparator": comparator,
                "positive_favors_policy": "cost",
                **interval(delta),
            })
write("contrasts.csv", contrasts)
print("Regenerated summary.csv and contrasts.csv from the eight seed-level rows per condition.")
