import unittest
from dataclasses import replace
from importlib.util import find_spec

from demo import example
from reproduce import bootstrap, summarize
from top1 import FEATURES, Head, delta_mrr, reciprocal_rank


class TopTwoTests(unittest.TestCase):
    def setUp(self):
        self.h = Head.load()
        self.case = example()
        self.order = list("ABCD")

    def test_scores_and_order(self):
        self.assertEqual(len(FEATURES), 12)
        other = replace(self.case, shortlist=tuple("ACDB"))
        for case, value, result in ((self.case, 0.78014968791, "BACD"), (other, 0.01802435548, "ABCD")):
            self.assertAlmostEqual(self.h.probability(case.features()), value, places=8)
            self.assertEqual(self.h.rerank(self.order, case, protected=False), list(result))
            self.assertEqual(self.order, list("ABCD"))

    def test_abstention(self):
        for bad in (None, replace(self.case, primary=()), replace(self.case, signal_gap=float("nan")),
                    replace(self.case, scores_a=(1,)), replace(self.case, prior_rank_b=5),
                    replace(self.case, a="B", b="A")):
            self.assertEqual(self.h.rerank(self.order, bad, protected=False), self.order)
        for guard in (True, None):
            self.assertEqual(self.h.rerank(self.order, self.case, protected=guard), self.order)
        for bad_order in (list("AB"), list("ABBC"), list("ABDCB")):
            self.assertEqual(self.h.rerank(bad_order, self.case, protected=False), bad_order)
        flat = replace(self.h, beta=(0.0,) * 13)
        self.assertEqual(flat.rerank(self.order, self.case, protected=False), self.order)

    def test_votes_and_first_occurrence(self):
        e = replace(self.case, primary=("B", "B", "A"), secondary=("C",) * 25 + ("A",),
                    scores_b=(0.0,) * 8 + (1.0,) * 4)
        self.assertEqual(e.features()[4:10], (0, 4, 1/3, 1.0, 0.0, 0.0))

    def test_clipping(self):
        h = Head((0,) * 12, (1,) * 12, (0, 1) + (0,) * 11)
        self.assertEqual(h.margin([150] * 12), 4)
        self.assertEqual(h.margin([-60] * 12), -4)

    def test_reciprocal_rank_identity(self):
        ranks = [1, 2, 2, 3, 25, 26, None]
        after = [2, 1, 1, 3, 25, 26, None]
        before_rr = sum(map(reciprocal_rank, ranks))
        after_rr = sum(map(reciprocal_rank, after))
        self.assertAlmostEqual((after_rr - before_rr) / len(ranks), delta_mrr(7, 2, 1))
        self.assertEqual(reciprocal_rank(26), 0)

    def test_published_counts(self):
        s = summarize()
        self.assertEqual(s["03/C2/total"][:4], (962, 69, 42, 8))
        self.assertEqual(s["03/C3/total"][:4], (962, 159, 106, 8))
        self.assertEqual(s["V6/external/all"][:4], (425, 62, 20, 14))
        self.assertAlmostEqual(s["03/C3/PC-first=no"][-1], -0.5 / 816)
        self.assertEqual(bootstrap(200), bootstrap(200))

    @unittest.skipUnless(find_spec("numpy"), "Optional NumPy refit")
    def test_repeating_an_entire_identity_does_not_add_weight(self):
        from fit import fit
        case = self.case.features()
        other = replace(self.case, shortlist=tuple("ACDB")).features()
        a = fit([case, other], [1, 0], ["x", "y"])
        b = fit([case, case, other], [1, 1, 0], ["x", "x", "y"])
        self.assertAlmostEqual(a["beta"][11], b["beta"][11])
        self.assertLess(a["beta"][11], 0)


if __name__ == "__main__":
    unittest.main()
