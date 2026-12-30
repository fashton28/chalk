import json

import numpy as np

from chalk.hand import Piece, bend
from chalk.mine import COMPARED, COMPARED_MATH, training_rows, word_of_stroke


def line(*xs):
    return [np.array([[a, 0.0], [b, -10.0]]) for a, b in xs]


def test_words_are_split_at_the_widest_gaps():
    assert word_of_stroke(Piece("ab c", line((0, 10), (15, 25), (60, 70), (3, 8)))) == [0, 0, 1, 0]
    assert word_of_stroke(Piece("ab", line((0, 10), (15, 25)))) == [0, 0]
    assert word_of_stroke(Piece("a b", line((0, 10), (15, 25)))) is None  # too close to be sure
    assert word_of_stroke(Piece("a b?", line((0, 10), (30, 40), (60, 70)))) is None  # two equal gaps, one space


def test_held_out_samples_are_never_trained_on(tmp_path):
    for name in ("text-01", "math-01", *COMPARED, *COMPARED_MATH):
        saved = {"id": name, "text": name, "baseline": 0, "strokes": [[[0, 0, 0, 1], [50, 40, 9, 1]]]}
        (tmp_path / f"{name}.json").write_text(json.dumps(saved))
    rows, math = training_rows(tmp_path)
    assert [r["text"] for r in rows] == ["text-01"] and [latex for latex, _ in math] == ["math-01"]


def test_no_strength_means_no_bending():
    import random

    piece = Piece("ab", line((0, 10), (15, 25)))
    [same] = bend([piece], random.Random(0), 0.0)
    assert all(np.allclose(a, b) for a, b in zip(piece.strokes, same.strokes, strict=True))
