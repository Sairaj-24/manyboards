from fake_model import SCORES_AFTER, WORDS, fake_model
from manyboards.sampling import pick_greedy


def test_every_word_has_a_row_with_one_score_per_word():
    assert len(SCORES_AFTER) == len(WORDS)
    assert all(len(row) == len(WORDS) for row in SCORES_AFTER)


def test_most_likely_word_after_i_live_in_is_mumbai():
    tokens = [WORDS.index(word) for word in ["I", "live", "in"]]
    assert WORDS[pick_greedy(fake_model(tokens))] == "Mumbai"
