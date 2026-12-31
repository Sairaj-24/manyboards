WORDS = ["I", "live", "in", "Mumbai", "Delhi", "<end>"]

# One row per last word. Each row scores every word as the next one.
SCORES_AFTER = [
    # I    live  in   Mumbai Delhi <end>
    [0.0, 6.0, 0.0, 0.0, 0.0, 0.0],  # after "I"
    [0.0, 0.0, 6.0, 0.0, 0.0, 0.0],  # after "live"
    [0.0, 0.0, 0.0, 5.1, 3.2, 0.0],  # after "in"
    [0.0, 0.0, 0.0, 0.0, 0.0, 6.0],  # after "Mumbai"
    [0.0, 0.0, 0.0, 0.0, 0.0, 6.0],  # after "Delhi"
    [0.0, 0.0, 0.0, 0.0, 0.0, 6.0],  # after "<end>"
]


def fake_model(tokens: list[int]) -> list[float]:
    """Return a score for every word, looking only at the last one."""
    return SCORES_AFTER[tokens[-1]]
