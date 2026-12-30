"""Several pieces of writing by one person, set out so that a model can copy the hand.

Every piece is placed on the page in the same way: same scale, same baseline. So how large someone writes, and how far
their letters reach above and below the line, stay visible as part of their style.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from chalk.ink import MARGIN, PAGE, Frame, Strokes, encode, writer_scale

BASELINE = 400  # where the writing line sits on the page, in page units
TOLERANCE = 1.0  # finer than for math: whole phrases are scaled down further, and small shapes carry the style


@dataclass(frozen=True)
class Piece:
    text: str
    strokes: list[np.ndarray]  # device units, y pointing down, with the writing line at y = 0


def width(strokes: Strokes) -> float:
    return float(np.ptp(np.concatenate(strokes)[:, 0]))


def hand_scale(pieces: list[Piece]) -> float:
    """One scale for a person: typical strokes at the usual size, or smaller if their widest piece needs it."""
    widest = max(width(p.strokes) for p in pieces)
    return min(writer_scale([p.strokes for p in pieces]), (PAGE - 1 - 2 * MARGIN) / max(widest, 1e-6))


def encode_piece(strokes: Strokes, scale: float) -> str:
    left = min(float(s[:, 0].min()) for s in strokes)
    return encode(strokes, Frame((left, -(BASELINE - MARGIN) / scale), scale), TOLERANCE)


def bend(pieces: list[Piece], rng: random.Random, strength: float = 1.0) -> list[Piece]:
    """The same writing with a different slant, width and tilt. Shared by all the pieces, it makes a new "writer".

    With a low ``strength`` it stays the same writer on a slightly different day.
    """
    slant, stretch, tilt = rng.gauss(0, 0.12), rng.uniform(-0.15, 0.15), rng.gauss(0, 0.012)
    slant, stretch, tilt = slant * strength, 1 + stretch * strength, tilt * strength
    matrix = np.array([[stretch, tilt], [-slant, 1.0]])
    return [Piece(p.text, [s @ matrix for s in p.strokes]) for p in pieces]
