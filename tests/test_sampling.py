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


@pytest.mark.xfail(strict=True, reason="math.exp overflows for large scores; fixed in a later step")
def test_large_scores_do_not_crash():
    probs = softmax([1000.0, 1000.0])
    assert probs == pytest.approx([0.5, 0.5])
