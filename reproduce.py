"""Recompute reported local effects from public aggregate counts only."""

import argparse
import csv
from pathlib import Path
from random import Random
from statistics import quantiles

from top1 import delta_mrr

ROOT = Path(__file__).with_name("results")
EXT = ("cross-C1", "cross-C2", "outside", "replication-C1")


def read_table(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def total(rows):
    n, swaps, fixes, breaks = (
        sum(int(row[k]) for row in rows) for k in ("queries", "swaps", "fixes", "breaks")
    )
    for row in rows:
        if not (0 <= int(row["fixes"]) + int(row["breaks"]) <= int(row["swaps"])
                <= int(row.get("eligible", row["queries"])) <= int(row["queries"])):
            raise ValueError(f"Inconsistent row {row}")
    return n, swaps, fixes, breaks, delta_mrr(n, fixes, breaks)


def summarize():
    ablation = read_table("ablation.csv")
    splits = read_table("swaps.csv")
    out = {}
    for name, panels in (("NP-C2", ("NP-C2",)), ("NP-C3", ("NP-C3",)), ("external", EXT)):
        for ab in ("scores", "engines", "all"):
            rows = [r for r in ablation if r["panel"] in panels and r["features"] == ab]
            if sorted(r["panel"] for r in rows) != sorted(panels):
                raise ValueError("Expected one row per panel and feature set")
            out[f"V6/{name}/{ab}"] = total(rows)
    for c in ("C2", "C3"):
        rows = [r for r in splits if r["condition"] == c]
        if sorted(r["runner_up_led_pubchem"] for r in rows) != ["no", "yes"]:
            raise ValueError("Expected two exhaustive source groups")
        out[f"03/{c}/total"] = total(rows)
        for r in rows:
            out[f"03/{c}/PC-first={r['runner_up_led_pubchem']}"] = total([r])
    return out


def bootstrap(draws=20000, seed=20261215):
    """Resample whole scaffold groups with replacement. Keep the panel fits fixed."""
    groups = []
    for row in read_table("scaffold_histogram.csv"):
        item = tuple(int(row[k]) for k in ("queries", "fixes", "breaks"))
        groups.extend([item] * int(row["groups"]))
    n, _, good, bad, _ = summarize()["V6/external/all"]
    if tuple(map(sum, zip(*groups))) != (n, good, bad):
        raise ValueError("External totals and histogram disagree")
    rng = Random(seed)
    values = []
    for _ in range(draws):
        sample = rng.choices(groups, k=len(groups))
        values.append(delta_mrr(*map(sum, zip(*sample))))
    cuts = quantiles(values, n=1000, method="inclusive")
    return cuts[24], cuts[974]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    print(f"{'reference / panel / variant':<30} {'n':>5}  moves   fix  break    delta MRR")
    for label, (n, moves, fixes, breaks, change) in summarize().items():
        print(f"{label:<30} {n:5} {moves:6} {fixes:5} {breaks:6}  {change:+.6f}")
    if args.bootstrap:
        lo, hi = bootstrap()
        print(f"V6/external/all 95% scaffold interval [{lo:+.6f}, {hi:+.6f}]")
