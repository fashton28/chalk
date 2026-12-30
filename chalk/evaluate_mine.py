"""How close is the model to your handwriting? Uses only phrases and math it was never trained on.

    uv run python -m chalk.evaluate_mine --run big --run mine:50 --run mine

- "loss" is how surprised the model is by your real writing of the held-out phrases. Lower is closer to your hand. If it
  rises while training goes on, the model is learning your samples by heart.
- "letters wrong" is what TrOCR misreads, over several attempts at each phrase.
- "strokes per phrase" shows how joined-up the writing is. Yours is given for comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from chalk.evaluate_hands import last_ink_logprob, legibility
from chalk.hand import encode_piece, hand_scale
from chalk.ink import decode
from chalk.mine import COMPARED, COMPARED_MATH, helpful, load, load_math
from chalk.model import ROOT, ask, connect, hand_conversation
from chalk.reader import TextReader
from chalk.render import render, side_by_side


def sampler_path(run: str) -> str:
    """The saved weights of ``run``, or of an earlier step of it, written ``run:step``."""
    name, _, step = run.partition(":")
    progress = json.loads((ROOT / "runs" / name / "progress.json").read_text())
    return progress["sampler"].replace(f"-{progress['step']:05d}-", f"-{int(step or progress['step']):05d}-")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--samples", type=Path, default=ROOT / "data/mine")
    parser.add_argument("--shown", type=int, default=6)
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.3)
    args = parser.parse_args()

    pieces, math = load(args.samples), load_math(args.samples)
    scale = hand_scale(list(pieces.values()))
    ink = {name: (p.text, encode_piece(p.strokes, scale)) for name, p in pieces.items()}
    known = [p for name, p in pieces.items() if name not in COMPARED]
    known_math = tuple(m for name, m in math.items() if name not in COMPARED_MATH)[:4]
    shown = [
        [(p.text, encode_piece(p.strokes, scale)) for p in helpful(pieces[name].text, known, args.shown)]
        for name in COMPARED
    ]
    texts, real = [pieces[n].text for n in COMPARED], [decode(ink[n][1]).strokes for n in COMPARED]
    reader, service = TextReader(), connect()
    report = {
        "you": {"strokes per phrase": np.mean([len(s) for s in real]).round(1), **legibility(texts, reader.read(real))}
    }
    for run in args.run:
        sampler = service.create_sampling_client(model_path=sampler_path(run))
        futures = [last_ink_logprob(sampler, s, ink[n]) for s, n in zip(shown, COMPARED, strict=True)]
        prompts = [hand_conversation(s, t) for s, t in zip(shown, texts, strict=True)]
        made = [[decode(r) for r in ask(sampler, prompts, args.temperature, seed)] for seed in range(args.attempts)]
        everything = [d for attempt in made for d in attempt]
        loss = -sum(sum(f.result()[-count:]) for f, count in futures) / sum(count for _, count in futures)
        report[run] = {
            "loss": round(loss, 4),
            "strokes per phrase": np.mean([len(d.strokes) for d in everything]).round(1),
            **legibility(texts * args.attempts, reader.read([d.strokes for d in everything])),
            "malformed or blank": sum(d.bad_lines > 0 or not d.strokes for d in everything),
        }
        # Real on the left, the first attempt on the right, then the held-out math.
        rows = [(render(a), render(b.strokes)) for a, b in zip(real, made[0], strict=True)]
        wanted = [math[n] for n in COMPARED_MATH]
        prompts = [hand_conversation(shown[0][:3], latex, known_math, math=True) for latex, _ in wanted]
        drawn = [decode(r).strokes for r in ask(sampler, prompts, args.temperature)]
        rows += [(render(decode(i).strokes), render(d)) for (_, i), d in zip(wanted, drawn, strict=True)]
        name = run.partition(":")[0]
        step = sampler_path(run).rsplit("-", 2)[1]
        side_by_side(rows, (460, 120)).save(ROOT / "runs" / name / f"evaluate-mine-{step}.png")
        print(run, json.dumps(report[run]), flush=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
