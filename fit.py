"""Refit the top-two model on your own training rows. Requires NumPy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from top1 import FEATURES


def fit(x, y, identities):
    """Replicate the weighted, regularized Newton fit used by the submitted head.

    Only labeled pairs with rank 1 or 2 are meaningful. Split by molecule and
    scaffold before calling this function. All normalizers are train-only.
    """
    a = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ids = np.asarray(identities, dtype=str)
    if a.ndim != 2 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty finite matrix")
    if y.shape != (len(a),) or ids.shape != y.shape or set(y) != {0, 1} or "" in ids:
        raise ValueError("Need binary targets with both classes and nonempty identities")

    unique, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inv]
    mu = np.average(a, axis=0, weights=weights)
    sd = np.sqrt(np.average((a - mu) ** 2, axis=0, weights=weights)).clip(1e-7)
    design = np.column_stack((np.ones(len(a)), np.clip((a - mu) / sd, -4, 4)))
    beta = np.zeros(design.shape[1])
    penalty = np.eye(len(beta))
    penalty[0, 0] = 0.0

    def objective(b):
        s = design @ b
        return weights @ (np.logaddexp(0, s) - s * y) + 0.5 * b @ penalty @ b

    for _ in range(80):
        prob = 1.0 / (1.0 + np.exp(-np.clip(design @ beta, -40, 40)))
        grad = design.T @ (weights * (prob - y)) + penalty @ beta
        if np.max(np.abs(grad)) < 1e-6:
            return dict(mu=mu.tolist(), sigma=sd.tolist(), beta=beta.tolist(),
                        identities=len(unique), pairs=len(a))
        curvature = weights * prob * (1 - prob)
        hessian = design.T @ (curvature[:, None] * design) + penalty
        step = np.linalg.solve(hessian, grad)
        scale = 1.0
        while objective(beta - scale * step) > objective(beta) + 1e-11 and scale > 1e-5:
            scale *= 0.5
        beta -= scale * step
    raise RuntimeError("Newton fit failed to converge")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    with args.training_csv.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if any(r["truth_rank"] not in {"1", "2"} for r in rows):
        raise ValueError("Training rows require truth_rank 1 or 2")
    fitted = fit([[float(r[c]) for c in FEATURES] for r in rows],
                 [int(r["truth_rank"]) - 1 for r in rows], [r["identity"] for r in rows])
    with args.output_json.open("x", encoding="utf-8") as f:
        json.dump(dict(columns=FEATURES, **fitted), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
