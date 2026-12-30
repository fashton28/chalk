import pickle

import numpy as np
import pytest

from chalk.brush import read


class Bomb:
    def __reduce__(self):
        return (print, ("code ran",))


def test_read_rejects_pickles_that_would_run_code():
    with pytest.raises(pickle.UnpicklingError):
        read(pickle.dumps(["a", Bomb(), None]))


def test_unpickler_rebuilds_arrays(monkeypatch):
    from chalk import brush

    monkeypatch.setitem(brush._ALLOWED, ("numpy._core.multiarray", "_reconstruct"), np._core.multiarray._reconstruct)
    drawing = np.array([[0, 90, 0], [5, 100, 1], [9, 100, 1]], dtype=float)
    piece, complete = read(pickle.dumps(["ab", drawing, np.array([[1, 0], [1, 0], [0, 1]])], protocol=4))
    assert complete and piece.text == "ab"
    assert [s.tolist() for s in piece.strokes] == [[[0, -10], [5, 0]], [[9, 0]]]
