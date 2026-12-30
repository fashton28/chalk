"""The stroke encoder: pen strokes <-> the text a language model reads and writes.

A stroke is everything the pen draws between touching the page and lifting off, held as an (n, 2) float array of
x, y positions with y pointing down. On the wire a stroke is one line of text, and every point on it is six digits,
``xxxyyy``, on a 1000 x 1000 page:

    010010070010    ->    a line from (10, 10) to (70, 10)

Encoding loses a little detail on purpose, in two places: near-straight runs of points are thinned out
(``simplify``), and positions are rounded to whole page units.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

PAGE = 1000  # page side, so that a coordinate always fits in three digits
MARGIN = 10  # blank border kept on every side
STROKE_SIZE = 60  # size a typical stroke is scaled to, in page units
TOLERANCE = 1.5  # how far a dropped point may lie from the simplified line, in page units

Strokes = Sequence[np.ndarray]

_STROKE_LINE = re.compile(r"(?:[0-9]{6})+")


@dataclass(frozen=True)
class Frame:
    """How raw device coordinates map onto the page: ``page = (raw - origin) * scale + MARGIN``."""

    origin: tuple[float, float]
    scale: float

    def apply(self, strokes: Strokes) -> list[np.ndarray]:
        return [(np.asarray(s, dtype=float) - self.origin) * self.scale + MARGIN for s in strokes]


def _extent(points: np.ndarray) -> float:
    """The longer side of the box around some points."""
    return float(np.ptp(points, axis=0).max())


def writer_scale(samples: Sequence[Strokes]) -> float:
    """One scale for everything a person wrote, so that how large they write is kept as part of their style."""
    sizes = [_extent(np.asarray(stroke, dtype=float)) for strokes in samples for stroke in strokes]
    if not sizes:
        raise ValueError("cannot scale a sample with no strokes")
    return STROKE_SIZE / max(float(np.median(sizes)), 1e-6)


def fit_frame(strokes: Strokes, scale: float | None = None) -> Frame:
    """The frame that puts some strokes at the top left of the page.

    Without ``scale`` a typical stroke comes out ``STROKE_SIZE`` units long. Pass ``writer_scale(...)`` to give all of
    one person's samples the same scale. Either way the ink is shrunk further if it would run off the page.
    """
    if scale is None:
        scale = writer_scale([strokes])
    points = np.concatenate([np.asarray(s, dtype=float) for s in strokes])
    largest = (PAGE - 1 - 2 * MARGIN) / max(_extent(points), 1e-6)
    x, y = points.min(axis=0)
    return Frame((float(x), float(y)), min(scale, largest))


def _distance_to_segment(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    along = end - start
    length_squared = float(along @ along)
    if length_squared == 0:
        return np.hypot(*(points - start).T)
    t = np.clip((points - start) @ along / length_squared, 0, 1)
    return np.hypot(*(points - (start + t[:, None] * along)).T)


def simplify(stroke: np.ndarray, tolerance: float = TOLERANCE) -> np.ndarray:
    """Ramer-Douglas-Peucker: keep only the points needed to stay within ``tolerance`` of the original path."""
    keep = np.zeros(len(stroke), dtype=bool)
    keep[[0, -1]] = True
    pending = [(0, len(stroke) - 1)]
    while pending:
        first, last = pending.pop()
        if last - first < 2:
            continue
        distances = _distance_to_segment(stroke[first + 1 : last], stroke[first], stroke[last])
        furthest = int(distances.argmax())
        if distances[furthest] > tolerance:
            split = first + 1 + furthest
            keep[split] = True
            pending += [(first, split), (split, last)]
    return stroke[keep]


def encode(strokes: Strokes, frame: Frame | None = None, tolerance: float = TOLERANCE) -> str:
    """Strokes as text, one line per stroke."""
    if not strokes:
        raise ValueError("cannot encode an empty drawing")
    lines = []
    for stroke in (frame or fit_frame(strokes)).apply(strokes):
        points = np.rint(simplify(stroke, tolerance)).astype(int)
        if points.min() < 0 or points.max() >= PAGE:
            raise ValueError("the strokes do not fit on the page in this frame")
        moved = np.ones(len(points), dtype=bool)
        moved[1:] = (np.diff(points, axis=0) != 0).any(axis=1)
        lines.append("".join(f"{x:03d}{y:03d}" for x, y in points[moved]))
    return "\n".join(lines)


@dataclass(frozen=True)
class Decoded:
    strokes: list[np.ndarray]
    bad_lines: int  # lines that were not whole six-digit points; a model can produce these


def decode(text: str) -> Decoded:
    """Text back to strokes. Malformed lines are skipped and counted, never guessed at."""
    strokes, bad = [], 0
    for line in filter(None, (raw.strip() for raw in text.splitlines())):
        if not _STROKE_LINE.fullmatch(line):
            bad += 1
            continue
        digits = [int(line[i : i + 3]) for i in range(0, len(line), 3)]
        strokes.append(np.array(digits, dtype=float).reshape(-1, 2))
    return Decoded(strokes, bad)
