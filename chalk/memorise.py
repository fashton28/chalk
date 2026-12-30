"""Step 1's end-to-end check: can Inkling memorise a handful of drawings?

    uv run python -m chalk.memorise --dry-run     # build the training data and stop, no account needed
    uv run python -m chalk.memorise               # train on Tinker's free tier

Memorising is not the goal, it is a test of the plumbing. If the data, the loss mask, training, sampling and decoding
are all right, a model shown the same 50 drawings over and over must end up reproducing them. If it cannot, something
is broken, and it is far cheaper to find out here than after a full run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import tinker
from tinker_cookbook.supervised.common import compute_mean_nll

from chalk.ink import decode, encode
from chalk.mathwriting import load
from chalk.model import (
    FREE_TIER,
    MODEL,
    PRICE_PER_MILLION,
    ROOT,
    ask,
    connect,
    example,
    wait_for_session,
    write_prompt,
)
from chalk.render import render, side_by_side


def train(client: tinker.TrainingClient, datums: list[tinker.Datum], steps: int, peak_lr: float, log) -> None:
    for step in range(steps):
        started = time.time()
        warmup, decay = min(1.0, (step + 1) / 5), 1 - step / steps
        adam = tinker.AdamParams(learning_rate=peak_lr * warmup * decay, beta1=0.9, beta2=0.95, eps=1e-8)
        # Both requests are sent before waiting on either, so they run back to back.
        passed, stepped = client.forward_backward(datums, loss_fn="cross_entropy"), client.optim_step(adam)
        logprobs = [output["logprobs"] for output in passed.result().loss_fn_outputs]
        stepped.result()
        loss = compute_mean_nll(logprobs, [d.loss_fn_inputs["weights"] for d in datums])
        log.write(json.dumps({"step": step, "loss": loss, "seconds": time.time() - started}) + "\n")
        log.flush()
        if step % 5 == 0 or step == steps - 1:
            print(f"step {step:3d}  loss {loss:.3f}  {time.time() - started:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data/mathwriting-excerpt/train")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--paid", action="store_true", help="use the paid tier, which is not rate limited")
    parser.add_argument("--dry-run", action="store_true", help="build the data and stop")
    args = parser.parse_args()

    # One drawing per expression: the same prompt with two different answers could not be memorised.
    unique = {r.latex: r for r in load(args.data)}
    recordings = list(unique.values())[: args.count]
    if len(recordings) < args.count:
        sys.exit(f"{args.data} holds {len(recordings)} different expressions, fewer than --count {args.count}")
    inks = [encode(r.strokes) for r in recordings]
    datums = [example(write_prompt(r.latex), ink) for r, ink in zip(recordings, inks, strict=True)]
    tokens = args.steps * sum(d.model_input.length for d in datums)
    cost = tokens / 1e6 * PRICE_PER_MILLION
    print(f"{len(datums)} drawings x {args.steps} steps = {tokens:,} tokens (${cost:.2f} at paid rates)")
    if args.dry_run:
        return

    base = MODEL if args.paid else FREE_TIER
    client = wait_for_session(connect().create_lora_training_client(base_model=base, rank=args.rank))

    out = ROOT / "runs" / f"memorise-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    with (out / "loss.jsonl").open("w") as log:
        train(client, datums, args.steps, args.learning_rate, log)

    sampler = client.save_weights_and_get_sampling_client().result()
    replies = ask(sampler, [write_prompt(r.latex) for r in recordings], temperature=0.0)
    rows = [
        {"id": r.id, "latex": r.latex, "target": ink, "reply": reply, "exact": reply == ink}
        for r, ink, reply in zip(recordings, inks, replies, strict=True)
    ]
    (out / "replies.json").write_text(json.dumps(rows, indent=2))
    pictures = [(render(decode(row["target"]).strokes), render(decode(row["reply"]).strokes)) for row in rows[:12]]
    side_by_side(pictures).save(out / "target-vs-model.png")
    print(f"reproduced exactly: {sum(row['exact'] for row in rows)}/{len(rows)}   details in {out}")


if __name__ == "__main__":
    main()
