"""New phrases in a real person's hand, made by putting words they wrote in a new order.

BRUSH has only about 2,500 different phrases, so a model could learn those by heart instead of learning to spell.
Every word here is still exactly as its writer wrote it; only its neighbours and the spaces between them change.
"""

from __future__ import annotations

import random
from itertools import pairwise

import numpy as np

from chalk.hand import Piece

MAX_WORDS = 4


def split_words(row: dict) -> list[list[np.ndarray]]:
    """The strokes of each word of a row whose ``words`` column is known."""
    words: list[list[np.ndarray]] = [[] for _ in row["text"].split()]
    for owner, stroke in zip(row["words"], row["strokes"], strict=True):
        words[owner].append(np.array(stroke, dtype=float))
    return words


def span(strokes: list[np.ndarray]) -> tuple[float, float]:
    xs = np.concatenate(strokes)[:, 0]
    return float(xs.min()), float(xs.max())


class WordPool:
    """Everything one writer wrote, word by word, with the spaces they left."""

    def __init__(self, rows: list[dict]):
        self.scale = rows[0]["scale"]
        self.words, self.gaps, self.widest = [], [], 0.0
        for row in rows:
            xs = [p[0] for s in row["strokes"] for p in s]
            self.widest = max(self.widest, max(xs) - min(xs))
            if row["words"] is None:
                continue
            spans = [span(w) for w in split_words(row)]
            texts = row["text"].split()
            self.words += [(row, i, texts[i], right - left) for i, (left, right) in enumerate(spans)]
            self.gaps += [b[0] - a[1] for a, b in pairwise(spans)]
        if not self.words:
            raise ValueError("no phrase by this writer can be split into words")
        # Overlapping words and huge jumps are usually slips, so keep to the writer's usual spacing.
        low, high = np.percentile(self.gaps, [10, 90]) if self.gaps else (15.0, 15.0)
        self.gaps = [g for g in self.gaps if low <= g <= high] or [15.0]

    def phrase(self, rng: random.Random) -> dict:
        """A new phrase of 1 to 4 words, never wider than the writer's widest real one. ``build`` draws it."""
        parts, texts, gaps, used = [], [], [], 0.0
        for _ in range(rng.randint(1, MAX_WORDS)):
            row, index, text, wide = rng.choice(self.words)
            gap = rng.choice(self.gaps) if parts else 0.0
            if parts and used + gap + wide > self.widest:
                break
            parts.append((row, index))
            texts.append(text)
            gaps.append(gap)
            used += gap + wide
        return {"text": " ".join(texts), "scale": self.scale, "parts": parts, "gaps": gaps}


def build(phrase: dict) -> Piece:
    strokes, x = [], 0.0
    for (row, index), gap in zip(phrase["parts"], phrase["gaps"], strict=True):
        word = split_words(row)[index]
        left, right = span(word)
        x += gap
        strokes += [s + np.array([x - left, 0.0]) for s in word]
        x += right - left
    return Piece(phrase["text"], strokes)
