import pickle
import random

import numpy as np

from chalk import brush
from chalk.remix import WordPool, build


def row(text, words, strokes):
    return {"text": text, "words": words, "scale": 1.0, "strokes": strokes}


ROWS = [
    row("ab cd", [0, 1, 0], [[[10, -5], [20, 0]], [[40, -5], [55, 0]], [[12, -9], [18, -9]]]),
    row("ef", [0], [[[100, -5], [130, 3]]]),
    row("gh ij", None, [[[0, 0], [70, 0]]]),
]


def test_words_keep_their_shape_and_height():
    pool = WordPool(ROWS)
    assert sorted(w[2] for w in pool.words) == ["ab", "cd", "ef"]
    originals = {"ab": [[[0, -5], [10, 0]], [[2, -9], [8, -9]]], "cd": [[[0, -5], [15, 0]]], "ef": [[[0, -5], [30, 3]]]}
    rng = random.Random(0)
    for _ in range(100):
        phrase = pool.phrase(rng)
        strokes, x = build(phrase).strokes, 0.0
        for i, word in enumerate(phrase["text"].split()):
            x += 20.0 if i else 0.0
            for expected in originals[word]:
                assert np.allclose(strokes.pop(0), np.add(expected, (x, 0)))
            x += max(p[0] for s in originals[word] for p in s)
        assert not strokes and x <= 70


def test_strokes_are_matched_to_words(monkeypatch):
    monkeypatch.setitem(brush._ALLOWED, ("numpy._core.multiarray", "_reconstruct"), np._core.multiarray._reconstruct)

    def saved(text, labels, ends):
        drawing = np.array([[i, 90, e] for i, e in enumerate(ends)], dtype=float)
        return pickle.dumps([text, drawing, np.eye(len(text))[labels]], protocol=4)

    assert brush.word_of_stroke(saved("a bc", [0, 2, 3, 0], [1, 0, 1, 1])) == [0, 1, 0]
    assert brush.word_of_stroke(saved("a bc", [0, 2, 3], [0, 0, 1])) is None  # one stroke runs across both words
    assert brush.word_of_stroke(saved("a bc", [0, 0], [1, 1])) is None  # the second word was never written
