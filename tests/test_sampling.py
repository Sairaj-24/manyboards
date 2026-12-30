import random

import pytest

from manyboards.sampling import (
    apply_temperature,
    pick_greedy,
    pick_random,
    sample,
    softmax,
)


def test_probabilities_add_up_to_one():
    probs = softmax([5.1, 3.2, 0.4])
    assert sum(probs) == pytest.approx(1.0)


def test_higher_score_gets_higher_probability():
    probs = softmax([5.1, 3.2, 0.4])
    assert probs[0] > probs[1] > probs[2]


def test_example_from_the_day_plan():
    probs = softmax([5.1, 3.2, 0.4])
    assert probs == pytest.approx([0.863, 0.129, 0.008], abs=0.001)


def test_equal_scores_give_equal_probabilities():
    assert softmax([2.0, 2.0]) == pytest.approx([0.5, 0.5])


def test_large_scores_do_not_crash():
    assert softmax([1000.0, 999.0]) == pytest.approx(softmax([10.0, 9.0]))


def test_very_negative_scores_do_not_crash():
    assert softmax([-1000.0, -1001.0]) == pytest.approx(softmax([10.0, 9.0]))


def test_empty_scores_raise_an_error():
    with pytest.raises(ValueError):
        softmax([])


def test_greedy_returns_position_of_highest_score():
    assert pick_greedy([0.4, 5.1, 3.2]) == 1


def test_greedy_works_when_all_scores_are_negative():
    assert pick_greedy([-3.0, -1.0, -2.0]) == 1


def test_greedy_gives_same_pick_with_scores_or_probabilities():
    scores = [0.4, 5.1, 3.2]
    assert pick_greedy(scores) == pick_greedy(softmax(scores))


def test_greedy_picks_the_first_one_on_a_tie():
    assert pick_greedy([1.0, 7.0, 7.0]) == 1


def test_temperature_one_changes_nothing():
    assert apply_temperature([5.1, 3.2, 0.4], 1.0) == [5.1, 3.2, 0.4]


def test_low_temperature_makes_the_top_token_more_likely():
    scores = [5.1, 3.2, 0.4]
    assert softmax(apply_temperature(scores, 0.5))[0] > softmax(scores)[0]


def test_high_temperature_makes_the_top_token_less_likely():
    scores = [5.1, 3.2, 0.4]
    assert softmax(apply_temperature(scores, 2.0))[0] < softmax(scores)[0]


def test_temperature_never_changes_the_greedy_pick():
    scores = [0.4, 5.1, 3.2]
    for temperature in (0.1, 1.0, 10.0):
        assert pick_greedy(apply_temperature(scores, temperature)) == 1


@pytest.mark.parametrize("temperature", [0.0, -1.0])
def test_zero_or_negative_temperature_raises_an_error(temperature):
    with pytest.raises(ValueError):
        apply_temperature([5.1, 3.2, 0.4], temperature)


class FixedPoint:
    """Stands in for the random generator and always returns the same point."""

    def __init__(self, point):
        self.point = point

    def random(self):
        return self.point


@pytest.mark.parametrize("point, position", [(0.50, 0), (0.90, 1), (0.995, 2)])
def test_random_pick_returns_the_owner_of_the_point(point, position):
    probs = softmax([5.1, 3.2, 0.4])
    assert pick_random(probs, FixedPoint(point)) == position


def test_random_pick_is_safe_when_rounding_leaves_a_gap():
    assert pick_random([0.6, 0.3999, 0.0], FixedPoint(0.99999)) == 0


def test_sample_at_temperature_zero_is_greedy():
    rng = random.Random(0)
    assert all(sample([0.4, 5.1, 3.2], 0, rng) == 1 for _ in range(100))


def test_sample_follows_the_probabilities():
    scores = [5.1, 3.2, 0.4]
    rng = random.Random(0)
    picks = [sample(scores, 1.0, rng) for _ in range(10_000)]
    shares = [picks.count(position) / len(picks) for position in range(3)]
    assert shares == pytest.approx(softmax(scores), abs=0.02)


def test_sample_with_the_same_seed_repeats_its_picks():
    first, second = random.Random(42), random.Random(42)
    scores = [2.0, 1.9, 1.8]
    assert [sample(scores, 1.0, first) for _ in range(50)] == [
        sample(scores, 1.0, second) for _ in range(50)
    ]


def test_sample_never_picks_a_blocked_token():
    rng = random.Random(0)
    scores = [float("-inf"), 1.0, float("-inf")]
    assert all(sample(scores, 2.0, rng) == 1 for _ in range(1000))
