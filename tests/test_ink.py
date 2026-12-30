import itertools

import numpy as np
import pytest

from chalk.ink import (
    MARGIN,
    PAGE,
    STROKE_SIZE,
    TOLERANCE,
    Frame,
    _distance_to_segment,
    decode,
    encode,
    fit_frame,
    simplify,
    writer_scale,
)
from chalk.render import render


def wave(n=200, width=300.0):
    x = np.linspace(0, width, n)
    return np.stack([x, 40 * np.sin(x / 25)], axis=1)


def test_known_text():
    line = np.array([[0.0, 0.0], [30.0, 0.0], [60.0, 0.0]])
    assert encode([line]) == "010010070010"


def test_simplify_keeps_corners_and_ends_only():
    corner = np.array([[0, 0], [5, 0], [10, 0], [10, 5], [10, 10]], dtype=float)
    assert simplify(corner).tolist() == [[0, 0], [10, 0], [10, 10]]


def test_simplify_keeps_a_line_that_doubles_back():
    # Beyond the end of the chord, but on the infinite line through it: the overshoot must survive.
    overshoot = np.array([[0, 0], [50, 0], [20, 0]], dtype=float)
    assert len(simplify(overshoot)) == 3


def test_round_trip_stays_close_to_the_original():
    strokes = [wave(), wave() + np.array([0, 150])]
    frame = fit_frame(strokes)
    decoded = decode(encode(strokes, frame))
    assert decoded.bad_lines == 0
    for original, copy in zip(frame.apply(strokes), decoded.strokes, strict=True):
        nearest = np.min([_distance_to_segment(original, a, b) for a, b in itertools.pairwise(copy)], axis=0)
        assert nearest.max() <= TOLERANCE + np.sqrt(0.5) + 1e-9


def test_reencoding_decoded_text_changes_nothing():
    text = encode([wave()])
    assert encode(decode(text).strokes, Frame((MARGIN, MARGIN), 1.0), tolerance=0) == text


def test_dot_is_one_point():
    assert encode([np.array([[5.0, 5.0], [5.0, 5.0]])]) == "010010"


@pytest.mark.parametrize("size", [1e-3, 1.0, 1e5])
def test_always_fits_the_page(size):
    points = np.concatenate(decode(encode([wave() * size, wave()[:3] * size])).strokes)
    assert points.min() >= 0 and points.max() < PAGE


def test_writer_scale_keeps_relative_size():
    small, large = [wave(width=100)], [wave(width=300)]
    scale = writer_scale([small, large])
    widths = [np.ptp(fit_frame(s, scale).apply(s)[0][:, 0]) for s in (small, large)]
    assert widths[1] == pytest.approx(3 * widths[0])
    assert np.ptp(fit_frame(small).apply(small)[0][:, 0]) == pytest.approx(STROKE_SIZE)


def test_decode_skips_and_counts_malformed_lines():
    decoded = decode("010010020020\nhello\n12345\n\n030030")
    assert [len(s) for s in decoded.strokes] == [2, 1]
    assert decoded.bad_lines == 2


def test_empty_drawing_is_an_error_and_renders_blank():
    with pytest.raises(ValueError):
        encode([])
    assert render([]).getextrema() == ((255, 255),) * 3


def test_render_draws_ink():
    assert render([wave()]).convert("L").getextrema()[0] < 100
