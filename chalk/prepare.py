"""Encode every human recording in the MathWriting archive, once, so that training can read plain text.

    uv run python -m chalk.prepare

Writes data/mathwriting/{train,valid,test}.parquet with the columns id, latex and ink.
The dataset's own splits are kept.
"""

from __future__ import annotations

import argparse
import tarfile
from collections import Counter
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chalk.ink import STROKE_SIZE, encode, fit_frame
from chalk.mathwriting import parse

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("train", "valid", "test")
MAX_LATEX = 150  # characters
MAX_INK = 1300  # characters, about 430 tokens
MIN_STROKE = 0.4 * STROKE_SIZE  # below this a long expression was shrunk so far that its detail is lost


def files(archive: Path) -> Iterator[tuple[str, str, bytes]]:
    """(split, id, contents) of every human recording. The synthetic ones are skipped."""
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            path = Path(member.name)
            if member.isfile() and path.suffix == ".inkml" and path.parent.name in SPLITS:
                yield path.parent.name, path.stem, tar.extractfile(member).read()


def process(item: tuple[str, str, bytes]) -> tuple[str, str, dict | None]:
    """(split, outcome, row). The row is None when the recording is left out."""
    split, name, contents = item
    recording = parse(name, contents)
    if len(recording.latex) > MAX_LATEX:
        return split, "latex too long", None
    frame = fit_frame(recording.strokes)
    if np.median([np.ptp(s, axis=0).max() for s in frame.apply(recording.strokes)]) < MIN_STROKE:
        return split, "written too small", None
    ink = encode(recording.strokes, frame)
    if len(ink) > MAX_INK:
        return split, "ink too long", None
    return split, "kept", {"id": name, "latex": recording.latex, "ink": ink}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/mathwriting-2024.tgz")
    parser.add_argument("--out", type=Path, default=ROOT / "data/mathwriting")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    rows, outcomes = {split: [] for split in SPLITS}, Counter()
    with Pool(args.workers) as pool:
        for split, outcome, row in pool.imap(process, files(args.archive), chunksize=128):
            outcomes[split, outcome] += 1
            if row:
                rows[split].append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        rows[split].sort(key=lambda row: row["id"])
        pq.write_table(pa.Table.from_pylist(rows[split]), args.out / f"{split}.parquet")
    for (split, outcome), count in sorted(outcomes.items()):
        print(f"{split:6s} {outcome:18s} {count:7,}")


if __name__ == "__main__":
    main()
