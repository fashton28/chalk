"""Write the pieces that words are made of, and the most common words, in advance.

    uv run python -m chalk.warm                       # your hand
    uv run python -m chalk.warm --hand all --first 100

With all pieces there, no word or number has to wait for the model any more. Common short words are also written whole,
which looks a little better. It can run while the studio is open, and picks up where it stopped.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import as_completed

from chalk.pieces import COMMON, all_pieces
from chalk.write import Writer, is_long_word

AT_ONCE = 100  # more would only wait in line, and be lost if this is stopped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="big")
    parser.add_argument("--hand", default="mine", help="a hand's id, or all")
    parser.add_argument("--first", type=int, help="only this many of the most common words, and the punctuation")
    parser.add_argument("--attempts", type=int, default=16)
    args = parser.parse_args()
    words = list(dict.fromkeys(COMMON.read_text().split()))
    if args.first:
        words = [*words[: args.first], *".,!?:;"]
    writer = Writer(args.run)
    if args.hand not in ("all", *writer.hands):
        parser.error(f"--hand must be all or one of {', '.join(writer.hands)}")
    for hand in writer.hands.values() if args.hand == "all" else [writer.hands[args.hand]]:
        began, failed = time.time(), []
        # Long words come last, because they are put together from the pieces.
        todo = [("piece", piece) for piece in sorted(all_pieces())]
        todo += [("text", word) for word in sorted(words, key=is_long_word)]
        futures = {}
        for kind, text in todo:
            futures[writer.start(hand, kind, text, args.attempts, whole=not is_long_word(text))] = text
            while len(writer.jobs) >= AT_ONCE:
                time.sleep(0.05)
        for done, future in enumerate(as_completed(futures), 1):
            if future.exception() or not future.result().options:
                failed.append(futures[future])
            if done % 200 == 0 or done == len(futures):
                print(f"{hand.name}: {done} of {len(futures)} after {time.time() - began:.0f}s", flush=True)
        if failed:
            print(f"{hand.name}: could not write {' '.join(failed)}. Run this again to retry.", flush=True)


if __name__ == "__main__":
    main()
