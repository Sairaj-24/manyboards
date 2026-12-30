import math
import random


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


def pick_random(probs: list[float], rng: random.Random) -> int:
    """Pick a position at random, where a higher probability wins more often."""
    point = rng.random()
    covered = 0.0
    for position, prob in enumerate(probs):
        covered += prob
        if point < covered:
            return position
    return pick_greedy(probs)  # rounding can leave the total just below 1


def sample(scores: list[float], temperature: float, rng: random.Random) -> int:
    """Choose the next token. Temperature 0 always takes the highest score."""
    if temperature == 0:
        return pick_greedy(scores)
    probs = softmax(apply_temperature(scores, temperature))
    return pick_random(probs, rng)
