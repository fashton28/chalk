import string

from chalk.pieces import all_pieces, choose_pieces, cut


def test_every_word_and_number_can_be_cut():
    for text in ["photosynthesis", "Fabian", "couldn't", "well-read", "NASA", "xqzj", "3.50", "1789", "$5", "50%", "a"]:
        parts = cut(text)
        assert "".join(parts) == text and set(parts) <= all_pieces()
    assert cut("caf\u00e9") is None


def test_longer_pieces_are_preferred():
    assert cut("abcd", frozenset({"a", "b", "c", "d", "ab", "cd", "abc"})) == ["ab", "cd"]
    assert cut("abc", frozenset({"a", "b", "c", "ab", "abc"})) == ["abc"]


def test_choice_covers_all_characters():
    chosen = choose_pieces({"Mother": 4, "other": 9})
    assert {*string.ascii_letters, *string.digits, "42", "the", "Mot"} <= set(chosen)
    assert len(chosen) == len(set(chosen)) and max(map(len, chosen)) <= 3
