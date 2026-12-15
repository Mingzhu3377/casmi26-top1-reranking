# When should a reranker change its first choice?

**A 13-parameter decision head for [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).**

Our last submission lost **0.016 on the public leaderboard** and gained **0.013 on the private leaderboard** relative to its parent. It made one additional decision per eligible molecule. Should the runner-up replace the leader?

The interesting part was what made the model change its mind. We gave it the ranks of both candidates **before** the retrieval lists were merged. That helped on some queries. It also exposed a weakness in how we had constructed our validation set.

![The top-two decision and a synthetic example where changing only the PubChem order changes the decision](figures/top-two.svg)

*Run [demo.py](demo.py) to reproduce the two scores in the figure. The candidates are synthetic. The coefficients are from the submitted model.*

## Why spend a model on a single swap?

We started from [Mizero's twelve-model V6 notebook](https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion?scriptVersionId=380841770). Its last fusion step protected the first prediction and reordered positions 2–25. That was a good default for strong library matches. It also meant twelve models could agree on an alternative and still leave it in second place.

The competition scored the reciprocal rank of the first correct structure in each list, with zero credit for a miss. Moving the answer from second to first gains 0.5. Moving it from 25th to 10th gains 0.06. It takes nine of those tail improvements to offset one mistaken demotion from first to second.

For a fixed pair of distinct structures, every swap has exactly three possible outcomes.

| Correct structure before the swap | Change in reciprocal rank |
|---|---:|
| Second | +0.5 |
| First | −0.5 |
| Anywhere else, including absent | 0 |

Let $S_{25}$ denote mean reciprocal rank at 25. Count promotions of the correct structure from second to first as $N_{2\to1}$ and demotions from first to second as $N_{1\to2}$. The total $N$ includes every query, even when the head abstains.

$$
\Delta S_{25} = \frac{N_{2\to1} - N_{1\to2}}{2N}
$$

That gives us a training target. Only pairs containing the answer distinguish the two actions. At inference the answer is unknown, so the model scores every eligible pair. A score above 0.5 favors the runner-up, conditional on one of the two being correct. It says nothing about the chance that either candidate is correct in absolute terms.

## What changed in the submitted pipeline

Our direct control, **03**, changed the ICEBERG weight from 1.0 to 0.625 in the same-formula PubChem reranker. GLACIER stayed at 1.0. We kept the shortlist and rejected a change of leader if it would also change the existing promotion permission. **10g** kept this upstream code and modified only the terminal ranking cell.

The new decision uses 12 features.

| Inputs | Count | Definition |
|---|---:|---|
| Position | 1 | Log of the runner-up's one-based position before the tail sort |
| Gaps | 3 | Runner-up minus leader for the combined signal, neural score and physical score |
| Votes | 2 | Strict wins for the runner-up among eight neural and four physical scores |
| Source ranks | 6 | Reciprocal ranks of both candidates in the primary engine, secondary engine and PubChem shortlist. Zero for absence from a list's first 25 |

We trained an L2-regularized logistic regression on **1,469 pairs from 943 molecular identities**. Repeated observations of one identity shared a total weight of one. We standardized each column with weighted training statistics and clipped it to ±4. The 13 fitted coefficients include the intercept. [head.json](head.json) also contains the fixed normalization statistics.

The submitted code kept the existing ranking when a direct library override had changed the leader, when required evidence was incomplete, or when the extra computation budget was exhausted. A successful intervention exchanged positions 1 and 2 and left everything else intact. The new head required no additional spectrum-model checkpoint.

## The experiment that changed our interpretation

We replayed the **same 962 natural-product proxy molecules** under two conditions. Our labels C2 and C3 denote local interventions. We do not know the hidden class assignments.

- **C2** removed matching reference spectra and left the target in the main structure pool.
- **C3** also removed the target identity from both main candidate pools. PubChem could still supply it.

First we fixed the **original V6** lists and refitted three heads with successively richer features. Each figure below is a paired change in MRR@25 relative to keeping the V6 leader.

| Features | C2 · 962 | C3 · 962 | Cross-source · 425 |
|---|---:|---:|---:|
| Position, gaps and votes | +0.004678 | +0.027547 | −0.001176 |
| Add both engine ranks | **+0.022349** | +0.014553 | −0.003529 |
| Add PubChem ranks | +0.020790 | **+0.051975** | **+0.007059** |

Then we moved the held-out head to **03**, the actual parent of 10g, and counted the interventions.

| Condition | Queries | Swaps | Fixes | Breaks | Neutral swaps | ΔMRR@25 |
|---|---:|---:|---:|---:|---:|---:|
| C2 | 962 | 69 | 42 | 8 | 19 | +0.017672 |
| C3 | 962 | 159 | 106 | 8 | 45 | +0.050936 |

**Where did those 106 C3 fixes come from?** In 101 cases the runner-up was already first on the PubChem shortlist. Splitting on that one observable fact revealed a reversal.

| Was the runner-up first on PubChem? | C2 fixes / breaks | C3 fixes / breaks |
|---|---:|---:|
| Yes | 0 / 4 | 101 / 2 |
| No | 42 / 4 | 5 / 6 |

Removing the correct structure from the main pools changed what a high PubChem rank meant. On the remaining 816 C3 queries, the head lost one more correct leader than it recovered. A rank feature can learn the validation procedure along with the chemistry.

On the separate 425-query cross-source panel the full head on V6 fixed 20 leaders and broke 14. A post-competition scaffold bootstrap gave a 95% interval of **[−0.00562, +0.02288]**. That uncertainty matters. We do not have the complete 03 replay for this panel. We also cannot identify which molecules caused the private leaderboard gain.

[Aggregate counts and evaluation protocol](results/README.md) · [Recompute the tables](reproduce.py)

## Why we kept the lower public score

| Our run | Final decision | Public | Private | Selected |
|---|---|---:|---:|---|
| 03 | Keep first after same-formula reweighting | 0.533 | 0.368 | No |
| 09f | Swap only when two hand-built rules agree | **0.533** | 0.370 | Yes |
| 10g | Learn when to swap using source ranks | 0.517 | **0.381** | Yes |

These are displayed Kaggle scores. V6's author reported 0.532 public. We did not submit the unchanged V6 ourselves, so the measured private comparison is against 03.

Before the private scores were released, we kept 09f as the conservative entry. We chose 10g for the other slot because it beat 09f in 12 of 14 source-by-condition groups on the 962-molecule replay. The seven sources recur in both conditions. Those 14 groups are dependent. Both submissions were judged as complete files, with no possibility of choosing the better answer molecule by molecule.

The private result rewarded that choice once. The more reusable finding is a test for any retrieval system. **Keep the original source ranks, then change which source can contain the answer. Does your apparent advantage survive?**

## Two experiments that helped us narrow the question

- **Stronger fingerprint prediction.** On a 1,024-query development panel, refitting an FPNet head improved its isolated MRR from 0.417700 to 0.521335. Keeping the other two components reduced the difference to 0.745108 versus 0.745251. After simulator reranking it reversed to 0.817809 versus 0.816166. We started checking the rank after each integration step.
- **Joint FPNet and DreaMS training.** On 10,290 positive-ion selection groups with the target in the mass window, a fixed blend averaged 0.841778 across three seeds. Continuing training with additive and log-product residuals gave 0.834810 and 0.832833. Both initial heads already used candidate cross-entropy and fingerprint BCE. This comparison tested specific updates to the heads and fusion layer. It cannot isolate the value of ranking supervision itself.

## Run it locally

Python 3.10 or newer is sufficient for inference, the synthetic example and the aggregate audit.

```bash
python demo.py
python reproduce.py --bootstrap
python -m unittest -v
```

For a new dataset, provide canonical candidate identities and the upstream features described in [the adapter notes](ADAPTER.md). [fit.py](fit.py) uses NumPy to refit the decision head. The example and tests run without access to Kaggle.

This repository contains our decision layer, fitted coefficients, derived counts and analysis. The upstream ensemble, competition inputs, per-molecule labels, private notebooks and server artifacts stay outside the release. The published counts reproduce the reported arithmetic and bootstrap. Running the full competition pipeline requires the upstream assets and authorized data access.

**Credits.** The [competition organizers](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) provided the task and evaluation. [Mizero's V6](https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion?scriptVersionId=380841770) provided the retrieval, scoring and protected tail reranker. Our contribution here is the decision to revisit the top pair, the source-rank features and the evaluation of when they help.
