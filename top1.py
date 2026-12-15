"""CASMI26 10g. One optional swap of an already ordered pair, in pure Python."""

from dataclasses import dataclass
import json
from math import exp, fsum, isfinite, log
from pathlib import Path

FEATURES = (
    "log_rank", "sig_gap", "neural", "physical", "v8", "v4",
    "rr_primary_a", "rr_primary_b", "rr_secondary_a", "rr_secondary_b",
    "rr_short_a", "rr_short_b",
)
DEFAULT_WEIGHTS = Path(__file__).with_name("head.json")


def reciprocal_rank(rank):
    """One-based ranks. None, zero and ranks beyond 25 get no credit."""
    return 1.0 / rank if rank is not None and 1 <= rank <= 25 else 0.0


def _source_rr(keys, key):
    return next((1.0 / r for r, candidate in enumerate(keys[:25], 1)
                 if candidate == key), 0.0)


@dataclass(frozen=True)
class Evidence:
    """a and b are the final leader and runner-up, identified by canonical keys.

    The three gaps and the 12 individual scores must be on the original
    upstream scales. Pass the runner-up's one-based rank BEFORE tail sorting.
    The two vote groups use strict wins, so ties contribute zero votes.
    """

    a: str
    b: str
    prior_rank_b: int
    signal_gap: float
    neural_gap: float
    physical_gap: float
    scores_a: tuple[float, ...]
    scores_b: tuple[float, ...]
    primary: tuple[str, ...]
    secondary: tuple[str, ...]
    shortlist: tuple[str, ...]

    def features(self):
        if not self.a or not self.b or self.a == self.b:
            raise ValueError("Expected two distinct candidate identities")
        if not 2 <= self.prior_rank_b <= 25:
            raise ValueError("Runner-up must come from positions 2 through 25")
        if len(self.scores_a) != 12 or len(self.scores_b) != 12:
            raise ValueError("Expected eight neural and four physical scores per candidate")
        sources = (self.primary, self.secondary, self.shortlist)
        if not all(sources):
            raise ValueError("All three source lists are required")
        gaps = (self.signal_gap, self.neural_gap, self.physical_gap)
        if not all(isfinite(x) for x in (*gaps, *self.scores_a, *self.scores_b)):
            raise ValueError("Missing or nonfinite evidence")
        wins = [b > a for a, b in zip(self.scores_a, self.scores_b)]
        rr = tuple(_source_rr(keys, key) for keys in sources for key in (self.a, self.b))
        return (log(self.prior_rank_b), *gaps, sum(wins[:8]), sum(wins[8:]), *rr)


@dataclass(frozen=True)
class Head:
    mu: tuple[float, ...]
    sigma: tuple[float, ...]
    beta: tuple[float, ...]

    def __post_init__(self):
        if (len(self.mu), len(self.sigma), len(self.beta)) != (12, 12, 13):
            raise ValueError("Expected 12 inputs and 13 logistic coefficients")
        if min(self.sigma) <= 0 or not all(map(isfinite, (*self.mu, *self.sigma, *self.beta))):
            raise ValueError("Invalid parameters")

    @classmethod
    def load(cls, path=DEFAULT_WEIGHTS):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if tuple(data["columns"]) != FEATURES:
            raise ValueError("Feature order mismatch")
        return cls(*(tuple(data[k]) for k in ("mu", "sigma", "beta")))

    def margin(self, row):
        """Positive log-odds favor b. Inputs follow FEATURES in order."""
        if len(row) != len(FEATURES) or not all(map(isfinite, row)):
            raise ValueError("Expected 12 finite features")
        z = (min(4.0, max(-4.0, (x - m) / sd))
             for x, m, sd in zip(row, self.mu, self.sigma))
        return self.beta[0] + fsum(w * x for w, x in zip(self.beta[1:], z))

    def probability(self, row):
        """Model score conditional on the winner being in the pair."""
        s = self.margin(row)
        return 1.0 / (1.0 + exp(-s)) if s >= 0 else exp(s) / (1.0 + exp(s))

    def rerank(self, order, evidence, *, protected=None):
        """Return a fresh list. Fail closed if the caller has not cleared the guards.

        The caller checks library overrides, input completeness, candidate
        validity and runtime limits before passing protected=False.
        """
        out = list(order)
        if protected is not False or not 3 <= len(out) <= 25 or evidence is None:
            return out
        if not all(out) or len(set(out)) != len(out) or out[:2] != [evidence.a, evidence.b]:
            return out
        if type(evidence.prior_rank_b) is not int or evidence.prior_rank_b > len(out):
            return out
        try:
            margin = self.margin(evidence.features())
        except (ValueError, TypeError, OverflowError):
            return out
        if margin > 0:
            out[0], out[1] = out[1], out[0]
        return out


def delta_mrr(n, fixes, breaks):
    """Exact MRR@25 change for a top-two swap policy on distinct identities."""
    if n <= 0 or min(fixes, breaks) < 0 or fixes + breaks > n:
        raise ValueError("Invalid query counts")
    return (fixes - breaks) / (2 * n)
