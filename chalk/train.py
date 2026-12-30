"""Train Inkling to handwrite.

    uv run python -m chalk.train --run trial --plan      # say what would run, and stop
    uv run python -m chalk.train --run trial             # train; run it again to carry on after an interruption
    uv run python -m chalk.train --run style --task style --start-from trial

    uv run python -m chalk.train --run big --task style --start-from style --steps 2500 --batch 20 --read-share 0.3 \\
        --remix-share 0.5 --chat 2 --save-every 250

    uv run python -m chalk.train --run mine --task style --start-from big --steps 200 --hands 5 --mine 3 --batch 6 \\
        --read-share 0.2 --remix-share 0.5 --chat 1 --learning-rate 2e-4 --save-every 50

The "math" task learns to write and read single expressions. The "style" task learns to copy a person's hand from
their earlier writing, with some math mixed in so that it is not forgotten. It can also mix in ordinary questions
(--chat, from chalk.chat), your own writing (--mine, from chalk.collect), and new phrases put together from a writer's
own words (--remix-share).

Everything is decided by the arguments and the seed, so a resumed run sees exactly the batches it would have seen.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict, deque
from pathlib import Path

import pyarrow.parquet as pq
import tinker

from chalk.brush import to_piece
from chalk.hand import bend, encode_piece, hand_scale
from chalk.mine import training_rows
from chalk.model import (
    FREE_TIER,
    MODEL,
    PRICE_PER_MILLION,
    ROOT,
    connect,
    example,
    hand_example,
    read_prompt,
    wait_for_session,
    write_prompt,
)
from chalk.remix import WordPool, build

KEEP_SECONDS = 14 * 24 * 3600  # checkpoints delete themselves after two weeks, to stay inside the storage limit
IN_FLIGHT = 3  # steps sent ahead, so Tinker never waits for this computer


def choose(rows: list[dict], held_out: set[str], count: int, read_share: float, seed: int) -> list[tuple[str, dict]]:
    """(task, row) for every training example, in order. Expressions in ``held_out`` are never used."""
    rng = random.Random(seed)
    usable = [row for row in rows if "".join(row["latex"].split()) not in held_out]
    if count > len(usable):
        raise ValueError(f"asked for {count:,} examples but only {len(usable):,} recordings can be used")
    return [("read" if rng.random() < read_share else "write", row) for row in rng.sample(usable, count)]


def choose_hands(rows: list[dict], count: int, seed: int, remix_share: float = 0.0) -> list[tuple[str, dict]]:
    """Groups of 3 to 7 pieces, each by one writer. Every piece is used once before any is used again.

    In a ``remix_share`` of the groups, the pieces are swapped for new phrases made of the same writer's words.
    """
    rng, by_writer, groups = random.Random(seed), defaultdict(list), []
    for row in rows:
        by_writer[row["writer"]].append(row)
    pools = {writer: WordPool(pieces) for writer, pieces in by_writer.items()} if remix_share else {}
    while len(groups) < count:
        lap = []
        for writer, pieces in by_writer.items():
            order = rng.sample(pieces, len(pieces))
            while len(order) >= 3:
                size = rng.randint(3, 7)
                group = order[:size]
                if remix_share and rng.random() < remix_share:
                    group = [pools[writer].phrase(rng) for _ in group]
                lap.append(("hand", {"pieces": group, "bend": rng.random()}))
                order = order[size:]
        rng.shuffle(lap)
        groups += lap
    return groups[:count]


def choose_mine(folder: Path, count: int, seed: int, remix_share: float) -> list[tuple[str, dict]]:
    """Groups of your own phrases, like those from ``choose_hands``. Four in ten also end with some of your math."""
    rows, math = training_rows(folder)
    rng = random.Random(seed + 1)
    return [
        ("mine", {**group, "strength": 0.25, "math": rng.sample(math, rng.randint(1, 3)) if rng.random() < 0.4 else []})
        for _, group in choose_hands(rows, count, seed, remix_share)
    ]


def hand_ink(group: dict) -> list[tuple[str, str]]:
    """The group's pieces as (text, ink), bent a little so that the model meets more hands than were recorded."""
    pieces = [build(row) if "parts" in row else to_piece(row) for row in group["pieces"]]
    pieces = bend(pieces, random.Random(group["bend"]), group.get("strength", 1.0))
    # Bending can make a piece wider than the page allows, so the scale may have to come down for the group.
    scale = min(group["pieces"][0]["scale"], hand_scale(pieces))
    return [(piece.text, encode_piece(piece.strokes, scale)) for piece in pieces]


def to_datum(task: str, row: dict) -> tinker.Datum:
    if task in ("hand", "mine"):
        return hand_example(hand_ink(row), tuple(row.get("math", ())))
    if task == "chat":
        return example(row["question"], row["answer"])
    if task == "read":
        return example(read_prompt(row["ink"]), row["latex"])
    return example(write_prompt(row["latex"]), row["ink"])


def losses(batch: list[tuple[str, dict]], datums: list[tinker.Datum], output) -> dict[str, float]:
    """Mean loss per graded token, for each task. Handwriting is split into the first piece and the later ones: the
    gap between the two is what the model gains from seeing the person's hand."""
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for (task, _), datum, result in zip(batch, datums, output.loss_fn_outputs, strict=True):
        weights = datum.loss_fn_inputs["weights"].to_torch().tolist()
        turn, was_graded = -1, False
        for weight, logprob in zip(weights, result["logprobs"].to_torch().tolist(), strict=True):
            turn += weight > 0 and not was_graded
            was_graded = weight > 0
            if was_graded:
                name = f"{task}, {'later' if turn else 'first'}" if task in ("hand", "mine") else task
                totals[name][0] -= logprob
                totals[name][1] += 1
    return {name: round(nll / tokens, 4) for name, (nll, tokens) in sorted(totals.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="name of the folder under runs/")
    parser.add_argument("--task", choices=("math", "style"), default="math")
    parser.add_argument("--start-from", help="begin with the finished weights of another run")
    parser.add_argument("--hands", type=int, default=8, help="writers per step in the style task")
    parser.add_argument("--hand-data", type=Path, default=ROOT / "data/brush/train.parquet")
    parser.add_argument("--remix-share", type=float, default=0.0, help="share of writers' groups made of remixed words")
    parser.add_argument("--mine", type=int, default=0, help="groups of your own writing per step in the style task")
    parser.add_argument("--mine-data", type=Path, default=ROOT / "data/mine")
    parser.add_argument("--chat", type=int, default=0, help="ordinary questions per step in the style task")
    parser.add_argument("--chat-data", type=Path, default=ROOT / "data/chat.jsonl")
    parser.add_argument("--data", type=Path, default=ROOT / "data/mathwriting")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--read-share", type=float, default=1 / 3)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--save-every", type=int, default=125)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paid", action="store_true", help="use the paid tier, which is not rate limited")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()

    held_out = {
        "".join(latex.split())
        for split in ("valid", "test")
        for latex in pq.read_table(args.data / f"{split}.parquet", columns=["latex"])["latex"].to_pylist()
    }
    rows = pq.read_table(args.data / "train.parquet").to_pylist()
    chosen = choose(rows, held_out, args.steps * args.batch, args.read_share, args.seed)
    size = args.batch
    if args.task == "style":
        hands = choose_hands(
            pq.read_table(args.hand_data).to_pylist(), args.steps * args.hands, args.seed, args.remix_share
        )
        mine = choose_mine(args.mine_data, args.steps * args.mine, args.seed, args.remix_share) if args.mine else []
        chat = []
        if args.chat:
            questions = [json.loads(line) for line in args.chat_data.read_text().splitlines()]
            laps = -(-args.steps * args.chat // len(questions))
            rng = random.Random(args.seed)
            chat = [("chat", row) for _ in range(laps) for row in rng.sample(questions, len(questions))]
        size += args.hands + args.mine + args.chat
        chosen = [
            item
            for step in range(args.steps)
            for item in (
                *hands[step * args.hands : (step + 1) * args.hands],
                *mine[step * args.mine : (step + 1) * args.mine],
                *chosen[step * args.batch : (step + 1) * args.batch],
                *chat[step * args.chat : (step + 1) * args.chat],
            )
        ]
    average = sum(to_datum(*item).model_input.length for item in chosen[:500]) / min(500, len(chosen))
    tokens = average * len(chosen)
    print(
        f"{len(chosen):,} examples, {args.steps} steps, about {tokens / 1e6:.1f}M tokens "
        f"(${tokens / 1e6 * PRICE_PER_MILLION:.2f} at paid rates, {'paid' if args.paid else 'FREE'} tier)",
        flush=True,
    )
    if args.plan:
        return

    out = ROOT / "runs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) for k, v in vars(args).items() if k not in ("plan", "paid", "save_every")}
    settings_file, progress_file = out / "settings.json", out / "progress.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        parser.error(f"{out} was started with different settings; choose another --run name")
    settings_file.write_text(json.dumps(settings, indent=2))

    service, start = connect(), 0
    if progress_file.exists():
        progress = json.loads(progress_file.read_text())
        start = progress["step"]
        client = wait_for_session(service.create_training_client_from_state_with_optimizer(progress["state"]))
        print(f"carrying on from step {start}", flush=True)
    elif args.start_from:
        parent = json.loads((ROOT / "runs" / args.start_from / "progress.json").read_text())
        client = wait_for_session(service.create_training_client_from_state(parent["state"]))
    else:
        base = MODEL if args.paid else FREE_TIER
        client = wait_for_session(service.create_lora_training_client(base_model=base, rank=args.rank, seed=args.seed))

    sent: deque = deque()
    log = (out / "loss.jsonl").open("a")

    def settle() -> None:
        step, batch, datums, passed, stepped, began = sent.popleft()
        line = {"step": step, **losses(batch, datums, passed.result())}
        stepped.result()
        line["seconds"] = round(time.time() - began, 1)
        log.write(json.dumps(line) + "\n")
        log.flush()
        if step % 10 == 0:
            print(json.dumps(line), flush=True)

    def save(step: int) -> None:
        """Only called with nothing in flight, so the saved weights are exactly those after ``step`` steps.

        The full state (4.4 GB) is only needed to carry on, so this run's previous one is deleted once the new one is
        safely recorded. Otherwise a long run fills the 100 GB of free storage. The smaller sampler weights all stay.
        """
        previous = json.loads(progress_file.read_text())["state"] if progress_file.exists() else None
        state = client.save_state(f"{args.run}-{step:05d}", ttl_seconds=KEEP_SECONDS, overwrite=True).result().path
        sampler = (
            client.save_weights_for_sampler(f"{args.run}-{step:05d}-sampler", ttl_seconds=KEEP_SECONDS).result().path
        )
        progress_file.write_text(json.dumps({"step": step, "state": state, "sampler": sampler}, indent=2))
        if previous and previous != state:
            tinker.RestClient().delete_checkpoint_from_tinker_path(previous).result()

    for step in range(start, args.steps):
        batch = chosen[step * size : (step + 1) * size]
        datums = [to_datum(*item) for item in batch]
        rate = args.learning_rate * min(1.0, (step + 1) / 20) * (1 - step / args.steps)
        adam = tinker.AdamParams(learning_rate=rate, beta1=0.9, beta2=0.95, eps=1e-8)
        began = time.time()
        passed = client.forward_backward(datums, loss_fn="cross_entropy")
        sent.append((step, batch, datums, passed, client.optim_step(adam), began))
        while len(sent) >= IN_FLIGHT:
            settle()
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            while sent:
                settle()
            save(step + 1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
