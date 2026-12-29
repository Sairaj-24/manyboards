import pytest

from manyboards.sampling import softmax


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
