import math


def softmax(scores: list[float]) -> list[float]:
    """Turn raw scores into probabilities that add up to 1."""
    largest = max(scores)
    exps = [math.exp(s - largest) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def pick_greedy(scores: list[float]) -> int:
    """Return the position of the highest score."""
    return scores.index(max(scores))
