import random

import numpy as np
import pytest

from chalk.hand import BASELINE, Piece, bend, encode_piece, hand_scale
from chalk.ink import decode
from chalk.train import choose_hands


def letter(x, height):
    return np.array([[x, 0.0], [x, -height], [x + 10, -height / 2]])


def test_pieces_share_a_baseline_and_a_scale():
    small, tall = Piece("a", [letter(5, 20)]), Piece("l", [letter(90, 40)])
    scale = hand_scale([small, tall])
    a, b = (decode(encode_piece(p.strokes, scale)).strokes[0] for p in (small, tall))
    assert a[0, 1] == b[0, 1] == BASELINE
    assert BASELINE - b[:, 1].min() == pytest.approx(2 * (BASELINE - a[:, 1].min()), abs=1)
    assert a[:, 0].min() == b[:, 0].min()


def test_bend_changes_everyone_in_the_group_the_same_way_and_keeps_the_text():
    pieces = [Piece("a", [letter(0, 20)]), Piece("b", [letter(0, 20)])]
    a, b = bend(pieces, random.Random(1))
    assert (a.text, b.text) == ("a", "b")
    np.testing.assert_array_equal(a.strokes[0], b.strokes[0])
    assert not np.allclose(a.strokes[0], pieces[0].strokes[0])


def test_groups_never_mix_writers_and_use_every_piece_before_repeating():
    rows = [{"id": f"{w}/{i}", "writer": w} for w in "ab" for i in range(21)]
    groups = [g["pieces"] for _, g in choose_hands(rows, 6, seed=0)]
    assert all(len({r["writer"] for r in g}) == 1 and 3 <= len(g) <= 7 for g in groups)
    used = [r["id"] for g in groups for r in g]
    assert len(used) == len(set(used))
