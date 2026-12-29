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


def apply_temperature(scores: list[float], temperature: float) -> list[float]:
    """Divide every score by temperature. Below 1 is safer, above 1 is more random."""
    if temperature <= 0:
        raise ValueError("temperature must be above 0; use pick_greedy for 0")
    return [s / temperature for s in scores]
