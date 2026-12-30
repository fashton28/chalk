"""The hands the studio can write in: yours, and some of the people from BRUSH that the model learned from.

Every hand works the same way. The model is shown samples of it and goes on in the same style, so adding one takes no
training. BRUSH writers are known only by a number, and their writing is for non-commercial use.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from chalk.brush import to_piece
from chalk.hand import Piece, encode_piece, hand_scale
from chalk.ink import decode, fit_frame
from chalk.mine import load, load_math, word_of_stroke
from chalk.model import ROOT

MINE = "mine"
PREVIEWS = ("The quick brown fox", "jumping frogs can level", "Good morning, Sam")
USUAL_GAPS = (45.0, 60.0)  # in page units, for hands with no clear spaces to measure
USUAL_MATH_SIZE = 1.2  # math next to words, for hands that come without any math


@dataclass(frozen=True)
class Hand:
    id: str
    name: str
    pieces: list[Piece]
    scale: float
    gaps: list[float]  # this person's usual spaces between words, in page units
    math: tuple[tuple[str, str], ...] = ()  # (LaTeX, ink)
    math_size: float = USUAL_MATH_SIZE

    def preview(self) -> list[list[list[float]]]:
        """A phrase this person really wrote, to choose the hand by."""
        by_text = {p.text: p for p in self.pieces}
        piece = next((by_text[t] for t in PREVIEWS if t in by_text), self.pieces[0])
        return [np.round(s, 1).tolist() for s in decode(encode_piece(piece.strokes, self.scale)).strokes]


def usual_gaps(written: list[tuple[Piece, list[int] | None]], scale: float) -> list[float]:
    """The spaces between words, without the extremes. Each piece comes with the word that each stroke belongs to."""
    gaps = []
    for piece, owners in written:
        if owners:
            words = [[s for s, o in zip(piece.strokes, owners, strict=True) if o == w] for w in range(max(owners) + 1)]
            spans = [(min(s[:, 0].min() for s in w), max(s[:, 0].max() for s in w)) for w in words]
            gaps += [float(b[0] - a[1]) * scale for a, b in pairwise(spans)]
    if not gaps:
        return list(USUAL_GAPS)
    low, high = np.percentile(gaps, [20, 80])
    return [round(g, 1) for g in gaps if low <= g <= high]


def my_hand(folder: Path) -> Hand | None:
    pieces = list(load(folder).values())
    if not pieces:
        return None
    scale = hand_scale(pieces)
    saved = [json.loads(path.read_text())["strokes"] for path in sorted(folder.glob("math-*.json"))]
    frames = [fit_frame([np.array(s, dtype=float)[:, :2] for s in strokes]) for strokes in saved]
    size = float(np.median([scale / frame.scale for frame in frames])) if frames else USUAL_MATH_SIZE
    gaps = usual_gaps([(p, word_of_stroke(p)) for p in pieces], scale)
    return Hand(MINE, "Yours", pieces, scale, gaps, tuple(load_math(folder).values()), size)


def brush_hands(data: Path, chosen: list[dict]) -> list[Hand]:
    if not data.exists():
        return []
    rows = defaultdict(list)
    for row in pq.read_table(data, filters=[("writer", "in", [c["writer"] for c in chosen])]).to_pylist():
        rows[row["writer"]].append(row)
    hands = []
    for choice in chosen:
        if written := rows.get(choice["writer"]):
            pieces, scale = [to_piece(r) for r in written], written[0]["scale"]
            gaps = usual_gaps([(p, r["words"]) for p, r in zip(pieces, written, strict=True)], scale)
            hands.append(Hand(f"brush-{choice['writer']}", choice["name"], pieces, scale, gaps))
    return hands


def load_hands(mine: Path = ROOT / "data/mine", brush: Path = ROOT / "data/brush/train.parquet") -> dict[str, Hand]:
    """Every hand by its id, yours first."""
    chosen = json.loads((ROOT / "studio/hands.json").read_text())
    hands = [*filter(None, [my_hand(mine)]), *brush_hands(brush, chosen)]
    if not hands:
        raise SystemExit("There is no handwriting to copy yet. Run chalk.collect or chalk.brush first.")
    return {hand.id: hand for hand in hands}
