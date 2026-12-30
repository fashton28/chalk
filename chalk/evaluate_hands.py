"""Can the model copy the hand of someone it never trained on?

    uv run python -m chalk.evaluate_hands --run style

Three measurements, all on writers and phrases that are not in the training data:

1. Style rank. A real phrase is scored after samples by its true writer, and after samples by 15 other people. The rank
   of the true writer is 1 if the model always recognises the hand, and 8.5 if it is guessing.
2. Legibility. The model writes new phrases in each hand and TrOCR reads them back. Real writing of the same phrases by
   the same people is read too, because the reader makes mistakes of its own.
3. A picture of real and generated writing next to each other, to judge by eye.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tinker

from chalk.brush import to_piece
from chalk.hand import encode_piece
from chalk.ink import decode
from chalk.latex import edit_distance
from chalk.model import ROOT, ask, connect, hand_conversation, hand_example
from chalk.reader import TextReader
from chalk.render import render, side_by_side

RIVALS = 15


def ink(row: dict) -> tuple[str, str]:
    return row["text"], encode_piece(to_piece(row).strokes, row["scale"])


def last_ink_logprob(sampler: tinker.SamplingClient, samples: list[tuple[str, str]], target: tuple[str, str]):
    """A future for the log-probabilities of the target's tokens, and how many of them there are."""
    datum = hand_example([*samples, target])
    alone = hand_example([target]).loss_fn_inputs["weights"].to_torch()
    count = int((alone > 0).sum())
    tokens = [*datum.model_input.to_ints(), int(datum.loss_fn_inputs["target_tokens"].to_torch()[-1])]
    return sampler.compute_logprobs(tinker.ModelInput.from_ints(tokens), prompt_logprobs_last_n=count), count


def style_ranks(sampler, by_writer: dict[str, list[dict]], per_writer: int, shown: int, rng: random.Random):
    jobs = []
    for writer, rows in by_writer.items():
        for target in rng.sample(rows, per_writer):
            rivals = rng.sample([w for w in by_writer if w != writer], RIVALS)
            futures = []
            for candidate in [writer, *rivals]:
                known = [r for r in by_writer[candidate] if r["text"] != target["text"]]
                samples = [ink(r) for r in rng.sample(known, shown)]
                futures.append(last_ink_logprob(sampler, samples, ink(target)))
            jobs.append(futures)
    ranks = []
    for futures in jobs:
        scores = [sum(f.result()[-count:]) for f, count in futures]
        ranks.append(1 + sum(s > scores[0] for s in scores[1:]))
    return ranks


def plain(text: str) -> str:
    """Letters and digits only, in lower case: readers often get spacing, case and punctuation wrong."""
    return "".join(c for c in text.lower() if c.isalnum())


def legibility(wanted: list[str], read: list[str]) -> dict:
    errors = [edit_distance(plain(a), plain(b)) for a, b in zip(wanted, read, strict=True)]
    return {
        "read back exactly": round(sum(e == 0 for e in errors) / len(errors), 3),
        "letters wrong": round(sum(errors) / sum(len(plain(t)) for t in wanted), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/brush")
    parser.add_argument("--rank-pieces", type=int, default=2, help="phrases ranked per writer")
    parser.add_argument("--write-pieces", type=int, default=6, help="phrases written per writer")
    parser.add_argument("--shown", type=int, default=5, help="samples the model sees before writing")
    parser.add_argument("--temperature", type=float, default=0.3)
    args = parser.parse_args()

    known_texts = set(pq.read_table(args.data / "train.parquet", columns=["text"])["text"].to_pylist())
    everything, fresh = defaultdict(list), defaultdict(list)
    for row in pq.read_table(args.data / "test.parquet").to_pylist():
        everything[row["writer"]].append(row)
        if row["text"] not in known_texts:
            fresh[row["writer"]].append(row)

    out = ROOT / "runs" / args.run
    progress = json.loads((out / "progress.json").read_text())
    sampler = connect().create_sampling_client(model_path=progress["sampler"])
    rng = random.Random(0)

    asked, conversations = [], []
    for writer, rows in fresh.items():
        for target in rng.sample(rows, args.write_pieces):
            samples = rng.sample([r for r in everything[writer] if r["text"] != target["text"]], args.shown)
            asked.append(target)
            conversations.append(hand_conversation([ink(r) for r in samples], target["text"]))
    replies = ask(sampler, conversations, args.temperature)
    ranks = style_ranks(sampler, fresh, args.rank_pieces, 3, rng)

    reader, texts = TextReader(), [r["text"] for r in asked]
    real, made = [decode(ink(r)[1]) for r in asked], [decode(reply) for reply in replies]
    read_real, read_made = (reader.read([d.strokes for d in ds]) for ds in (real, made))
    report = {
        "style rank": round(float(np.mean(ranks)), 2),
        "true writer ranked first": round(float(np.mean([r == 1 for r in ranks])), 3),
        "model": legibility(texts, read_made),
        "real writing": legibility(texts, read_real),
        "malformed or blank": sum(d.bad_lines > 0 or not d.strokes for d in made),
        "phrases written": len(asked),
        "phrases ranked": len(ranks),
        "settings": {"step": progress["step"], "shown": args.shown, "temperature": args.temperature},
    }
    rows = [
        {"id": r["id"], "text": r["text"], "reply": reply, "read": m, "read real": h}
        for r, reply, m, h in zip(asked, replies, read_made, read_real, strict=True)
    ]
    name = f"hands-{progress['step']:05d}"
    (out / f"{name}.json").write_text(json.dumps({"summary": report, "ranks": ranks, "results": rows}, indent=2))
    firsts = range(0, len(asked), args.write_pieces)  # one phrase per writer, always their first
    side_by_side([(render(real[i].strokes), render(made[i].strokes)) for i in firsts], (460, 90)).save(
        out / f"{name}.png"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
