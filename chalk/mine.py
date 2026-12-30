"""Write in the handwriting collected with chalk.collect.

    uv run python -m chalk.mine --run style "Good evening" "See you at noon"
    uv run python -m chalk.mine --run style --compare     # rewrite your own phrases, next to the real ones

Nothing is trained here: the model is shown a few of your samples and asked to go on in the same hand.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from chalk.hand import Piece, encode_piece, hand_scale
from chalk.ink import decode, encode
from chalk.model import ROOT, ask, connect, hand_conversation
from chalk.render import render, side_by_side

# Never trained on, so that they stay a fair test.
COMPARED = ("text-06", "text-12", "text-19", "text-24", "text-26", "text-31", "text-33", "text-40")
COMPARED_MATH = ("math-03", "math-07", "math-18")
CLEAR_GAP = 12  # the narrowest space between words that can be trusted, in iPad points


def load(folder: Path) -> dict[str, Piece]:
    """The collected phrases, by id. Math is left out, because it was not written on the line."""
    pieces = {}
    for path in sorted(folder.glob("text-*.json")):
        saved = json.loads(path.read_text())
        strokes = [np.array(s, dtype=float)[:, :2] - [0.0, saved["baseline"]] for s in saved["strokes"]]
        pieces[saved["id"]] = Piece(saved["text"], strokes)
    return pieces


def load_math(folder: Path) -> dict[str, tuple[str, str]]:
    """The collected expressions as (LaTeX, ink), by id."""
    saved = [json.loads(path.read_text()) for path in sorted(folder.glob("math-*.json"))]
    return {d["id"]: (d["text"], encode([np.array(s, dtype=float)[:, :2] for s in d["strokes"]])) for d in saved}


def word_of_stroke(piece: Piece) -> list[int] | None:
    """Which word each stroke belongs to, going by the widest gaps. None if the words are not clearly apart."""
    breaks = len(piece.text.split()) - 1
    right, gaps = -np.inf, []
    for stroke in sorted(piece.strokes, key=lambda s: s[:, 0].min()):
        left = stroke[:, 0].min()
        gaps.append((left - right, left))
        right = max(right, stroke[:, 0].max())
    gaps = sorted(gaps[1:], reverse=True)
    if len(gaps) < breaks:
        return None
    narrowest = gaps[breaks - 1][0] if breaks else np.inf
    if narrowest < CLEAR_GAP or (len(gaps) > breaks and narrowest - gaps[breaks][0] < 2):
        return None
    starts = sorted(left for _, left in gaps[:breaks])
    return [int(np.searchsorted(starts, s[:, 0].min(), side="right")) for s in piece.strokes]


def training_rows(folder: Path) -> tuple[list[dict], list[tuple[str, str]]]:
    """Everything of yours that may be trained on: phrases as rows like those of BRUSH, and (LaTeX, ink) math."""
    pieces = load(folder)
    scale = hand_scale(list(pieces.values()))
    rows = [
        {
            "id": name,
            "writer": "me",
            "text": piece.text,
            "scale": scale,
            "words": word_of_stroke(piece),
            "strokes": [s.tolist() for s in piece.strokes],
        }
        for name, piece in pieces.items()
        if name not in COMPARED
    ]
    return rows, [math for name, math in load_math(folder).items() if name not in COMPARED_MATH]


def helpful(text: str, pieces: list[Piece], count: int) -> list[Piece]:
    """Samples that together show as many of the wanted letters as possible. The most useful one comes last."""
    missing, left, chosen = Counter(text.replace(" ", "")), list(pieces), []
    for _ in range(min(count, len(left))):
        best = max(left, key=lambda p: sum((missing & Counter(p.text)).values()) / len(p.text) ** 0.5)
        left.remove(best)
        chosen.append(best)
        missing -= Counter(best.text)
    return chosen[::-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="*")
    parser.add_argument("--run", required=True)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--samples", type=Path, default=ROOT / "data/mine")
    parser.add_argument("--shown", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if bool(args.text) == args.compare:
        parser.error("give some text to write, or --compare")

    pieces = load(args.samples)
    scale = hand_scale(list(pieces.values()))
    texts = [pieces[i].text for i in COMPARED] if args.compare else args.text
    # With --compare, none of the phrases being rewritten are ever shown to the model.
    known = [p for i, p in pieces.items() if not (args.compare and i in COMPARED)]
    conversations = [
        hand_conversation([(p.text, encode_piece(p.strokes, scale)) for p in helpful(t, known, args.shown)], t)
        for t in texts
    ]
    out = ROOT / "runs" / args.run
    sampler = connect().create_sampling_client(model_path=json.loads((out / "progress.json").read_text())["sampler"])
    made = [decode(reply) for reply in ask(sampler, conversations, args.temperature, args.seed)]
    pictures = [render(d.strokes) for d in made]
    if args.compare:
        left = [render(decode(encode_piece(pieces[i].strokes, scale)).strokes) for i in COMPARED]
        sheet = side_by_side(list(zip(left, pictures, strict=True)), (460, 120))
    else:
        blank = [] if len(pictures) % 2 == 0 else [render([])]
        pictures += blank
        sheet = side_by_side(list(zip(pictures[::2], pictures[1::2], strict=True)), (460, 120))
    path = out / ("mine-compare.png" if args.compare else "mine.png")
    sheet.save(path)
    for text, drawing in zip(texts, made, strict=True):
        print(f"{text!r}: {len(drawing.strokes)} strokes, {drawing.bad_lines} malformed lines")
    print(path)


if __name__ == "__main__":
    main()
