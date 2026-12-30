"""Prepare BRUSH: 170 people's handwritten phrases, recorded as pen strokes (non-commercial use only).

    uv run python -m chalk.brush --sheet

Writes data/brush/{train,test}.parquet. The writers in the test file never appear in the training file.
"""

from __future__ import annotations

import argparse
import io
import pickle
import random
import re
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy._core import multiarray

from chalk.hand import Piece, encode_piece, hand_scale, width
from chalk.model import ROOT

LINE = 100.0  # the suggested writing line, in pixels from the top of the box people wrote in
TEST_WRITERS = 17
ORIGINAL = re.compile(r"BRUSH/(\d+)/(\d+)")  # other names hold resampled copies of the same writing
_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"): multiarray._reconstruct,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
}


class _SafeUnpickler(pickle.Unpickler):
    """Pickles can run code when opened. This one can only ever build plain values and arrays."""

    def find_class(self, module, name):
        try:
            return _ALLOWED[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}") from None


def read(contents: bytes) -> tuple[Piece, bool]:
    """The writing, and whether every letter of the text was actually written."""
    text, drawing, letters = _SafeUnpickler(io.BytesIO(contents)).load()
    drawing, written = np.asarray(drawing, dtype=float), np.asarray(letters).any(axis=0)
    points = drawing[:, :2] - [0.0, LINE]
    strokes = [s for s in np.split(points, np.flatnonzero(drawing[:, 2]) + 1) if len(s)]
    complete = len(written) == len(text) and all(w or c == " " for w, c in zip(written, text, strict=True))
    return Piece(text, strokes), complete


def word_of_stroke(contents: bytes) -> list[int] | None:
    """Which word each stroke belongs to, or None if the words cannot be told apart cleanly."""
    text, drawing, letters = _SafeUnpickler(io.BytesIO(contents)).load()
    if text != " ".join(text.split()):
        return None
    word_of_letter = np.cumsum([c == " " for c in text])
    ends = np.flatnonzero(np.asarray(drawing, dtype=float)[:, 2]) + 1
    owners = []
    for labels in np.split(np.asarray(letters), ends):
        if len(labels):
            words = {int(word_of_letter[i]) for i in np.flatnonzero(labels.any(axis=0)) if text[i] != " "}
            if len(words) != 1:
                return None
            owners += words
    return owners if set(owners) == set(range(len(text.split()))) else None


def load_writer(job: tuple[Path, str, list[str]]) -> tuple[str, list[dict], Counter]:
    archive, writer, names = job
    outcomes, pieces, owners = Counter(), [], {}
    with zipfile.ZipFile(archive) as z:
        for name in names:
            contents = z.read(name)
            piece, complete = read(contents)
            if complete:
                pieces.append((name, piece))
                owners[name] = word_of_stroke(contents)
            else:
                outcomes["letters missing"] += 1
    # A few pieces are far wider than the rest. Leave them out rather than shrink everything else to match.
    limit = 1.02 * np.percentile([width(p.strokes) for _, p in pieces], 98)
    outcomes["too wide"] = sum(width(p.strokes) > limit for _, p in pieces)
    pieces = [(n, p) for n, p in pieces if width(p.strokes) <= limit]
    scale, rows = hand_scale([p for _, p in pieces]), []
    for name, piece in pieces:
        try:
            encode_piece(piece.strokes, scale)
        except ValueError:
            outcomes["off the page"] += 1
            continue
        rows.append(
            {
                "id": name.removeprefix("BRUSH/"),
                "writer": writer,
                "text": piece.text.strip(),
                "scale": scale,
                "words": owners[name],
                "strokes": [np.round(s, 2).tolist() for s in piece.strokes],
            }
        )
    outcomes["kept"] = len(rows)
    outcomes["kept, words known"] = sum(row["words"] is not None for row in rows)
    return writer, rows, outcomes


def to_piece(row: dict) -> Piece:
    return Piece(row["text"], [np.array(s, dtype=float) for s in row["strokes"]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/brush-download/brush.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "data/brush")
    parser.add_argument("--sheet", action="store_true", help="also draw a sheet of samples to look over")
    args = parser.parse_args()

    names = defaultdict(list)
    with zipfile.ZipFile(args.archive) as z:
        for name in sorted(z.namelist()):
            if match := ORIGINAL.fullmatch(name):
                names[match[1]].append(name)
    writers = sorted(names, key=int)
    test = set(random.Random(0).sample(writers, TEST_WRITERS))
    rows, outcomes = {"train": [], "test": []}, Counter()
    with Pool(6) as pool:
        for writer, kept, counts in pool.imap(load_writer, [(args.archive, w, names[w]) for w in writers]):
            rows["test" if writer in test else "train"] += kept
            outcomes += counts
    args.out.mkdir(parents=True, exist_ok=True)
    for split, chosen in rows.items():
        pq.write_table(pa.Table.from_pylist(chosen), args.out / f"{split}.parquet")
        print(f"{split}: {len(chosen):,} pieces by {len({r['writer'] for r in chosen})} writers")
    print(dict(outcomes))
    if args.sheet:
        from chalk.ink import decode
        from chalk.render import render, side_by_side

        by_writer = defaultdict(list)
        for row in rows["test"]:
            by_writer[row["writer"]].append(row)
        ink = [[encode_piece(to_piece(r).strokes, r["scale"]) for r in v[10:12]] for v in by_writer.values()]
        side_by_side([tuple(render(decode(i).strokes) for i in pair) for pair in ink], (460, 90)).save(
            args.out / "sheet.png"
        )


if __name__ == "__main__":
    main()
