"""Ask a trained model for expressions it has never seen, and score what it writes.

    uv run python -m chalk.evaluate --run trial
    uv run python -m chalk.evaluate --human        # score real handwriting the same way, for comparison

Every expression gets one attempt and every attempt counts, including blank and malformed ones.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from chalk.ink import decode
from chalk.latex import distance
from chalk.model import ROOT, ask, connect, write_prompt
from chalk.reader import Reader
from chalk.render import render, side_by_side


def pick(data: Path, count: int, seed: int = 0) -> list[dict]:
    """Different expressions from the validation split. Training skips every expression in it."""
    unique = {"".join(row["latex"].split()): row for row in pq.read_table(data / "valid.parquet").to_pylist()}
    return random.Random(seed).sample(list(unique.values()), count)


def score(rows: list[dict], replies: list[str], reader: Reader) -> list[dict]:
    drawings = [decode(reply) for reply in replies]
    read = reader.read([d.strokes for d in drawings])
    return [
        {
            "id": row["id"],
            "latex": row["latex"],
            "human": row["ink"],
            "reply": reply,
            "read": text,
            "distance": distance(row["latex"], text),
            "bad_lines": drawing.bad_lines,
        }
        for row, reply, drawing, text in zip(rows, replies, drawings, read, strict=True)
    ]


def summary(results: list[dict]) -> dict:
    n = len(results)
    return {
        "expressions": n,
        "read back exactly": round(sum(r["distance"] == 0 for r in results) / n, 3),
        "at most 20% of symbols wrong": round(sum(r["distance"] <= 0.2 for r in results) / n, 3),
        "malformed or blank": round(sum(r["bad_lines"] > 0 or not r["reply"] for r in results) / n, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="a folder under runs/ made by chalk.train")
    source.add_argument("--human", action="store_true")
    parser.add_argument("--data", type=Path, default=ROOT / "data/mathwriting")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.3)
    args = parser.parse_args()

    rows = pick(args.data, args.count)
    if args.human:
        out, name, replies = ROOT / "runs/human", "eval", [row["ink"] for row in rows]
    else:
        out = ROOT / "runs" / args.run
        progress = json.loads((out / "progress.json").read_text())
        name = f"eval-{progress['step']:05d}"
        sampler = connect().create_sampling_client(model_path=progress["sampler"])
        replies = ask(sampler, [write_prompt(row["latex"]) for row in rows], args.temperature)
    results = score(rows, replies, Reader())

    out.mkdir(parents=True, exist_ok=True)
    report = {"temperature": None if args.human else args.temperature, **summary(results)}
    (out / f"{name}.json").write_text(json.dumps({"summary": report, "results": results}, indent=2))
    pictures = [(render(decode(r["human"]).strokes), render(decode(r["reply"]).strokes)) for r in results[:12]]
    side_by_side(pictures).save(out / f"{name}.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
