import math


def softmax(scores: list[float]) -> list[float]:
    """Turn raw scores into probabilities that add up to 1."""
    exps = [math.exp(s) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]
