"""A synthetic counterfactual. No spectra or hidden labels are needed."""
from dataclasses import replace

from top1 import Evidence, Head


def example():
    return Evidence(
        a="A", b="B", prior_rank_b=2,
        signal_gap=0.60, neural_gap=0.20, physical_gap=0.65,
        scores_a=(0.0,) * 12,
        scores_b=(1.0,) * 6 + (-1.0,) * 2 + (1.0,) * 3 + (-1.0,),
        primary=("A", "B"), secondary=("B", "A"),
        shortlist=("B", "C", "D", "A"),
    )


if __name__ == "__main__":
    head = Head.load()
    first = example()
    second = replace(first, shortlist=("A", "C", "D", "B"))
    for case in (first, second):
        score = head.probability(case.features())
        result = head.rerank(["A", "B", "C", "D"], case, protected=False)
        print(f"PubChem order {''.join(case.shortlist)}   score {score:.4f}   result {result}")
