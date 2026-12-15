# Use the head with another ranking pipeline

Start with an ordered list of 3–25 distinct canonical keys. Keep a separate lookup from each key to the original output string. Use the evaluation identity definition at every stage. For CASMI, treating raw SMILES as distinct keys can give the same answer multiple positions.

## Inputs

1. Let A and B be the leader and the runner-up **after** the protected tail sort. Recover B's one-based rank **before** that sort. The code takes its natural logarithm.
2. Pass the combined, neural and physical score differences as B minus A, before the rank penalty. Preserve the upstream score scales. Each of the two score vectors has 12 entries in matching order. The first eight vote together, the remaining four form the second vote count. Tied scores contribute no vote.
3. Pass the primary, secondary and PubChem source lists in their original order. Each pair member gets the reciprocal of its first matching position in each list, capped at rank 25. A missing candidate gets zero. A missing list causes abstention.
4. The caller must check scoring completeness, identity validity, library overrides and the remaining time budget. Only pass `protected=False` if all checks pass. The original submission reserved a cumulative 300 seconds for the additional evidence checks. The standalone head delegates timing to the host pipeline.

```python
from demo import example
from top1 import Head

head = Head.load()
order = ["A", "B", "C", "D"]
evidence = example()
assert head.rerank(order, evidence) == order  # no explicit clearance
assert head.rerank(order, evidence, protected=False) == ["B", "A", "C", "D"]
```

The score is a conditional ranking signal learned under identity weighting. Treat it as uncalibrated on a new retrieval system. Source ranks are only useful if the relationship between source coverage and relevance transfers.

## Refit

Prepare a CSV with `identity`, `truth_rank` and the 12 ordered feature names in [head.json](head.json). Use one row per eligible training pair. Pass the numeric features from `Evidence.features()`, which already applies the log and reciprocal transforms. Do not standardize the inputs yourself.

Use truth rank 1 for A and 2 for B. Drop other ranks from the fit. Keep all queries in the evaluation denominator, including queries whose truth is missing. Split identities and scaffolds before fitting, and keep an untouched test panel for the final decision.

```bash
python -m pip install numpy
python fit.py train.csv my-head.json
```

The output file must be new. Load it with `Head.load("my-head.json")`. For each identity with $k$ eligible rows, each row has weight $1/k$. The training objective is the sum of weighted binary log losses plus half the squared norm of the 12 feature coefficients. The intercept is unpenalized. The training standard deviation is floored at $10^{-7}$. Both fitting and inference clip standardized values to the interval $[-4,4]$.

## Diagnostics worth keeping

For each source and coverage condition, record the number of queries, eligible pairs, swaps, fixes, breaks and neutral swaps. Check that the two candidate sets before and after the swap match exactly. Any change in recall at 25 indicates that more than the intended top-two decision changed.
