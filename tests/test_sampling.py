import pytest

from manyboards.sampling import apply_temperature, pick_greedy, softmax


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
