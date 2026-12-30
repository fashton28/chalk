"""Write the most common words in advance, so that most of a page appears at once.

    uv run python -m chalk.warm                       # your hand
    uv run python -m chalk.warm --hand all --first 100

Uses more attempts than the studio does, because these words are used most. It can run while the studio is open, and
picks up where it stopped.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import as_completed

from chalk.model import ROOT
from chalk.write import Writer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="big")
    parser.add_argument("--hand", default="mine", help="a hand's id, or all")
    parser.add_argument("--first", type=int, help="only this many of the most common words, and the punctuation")
    parser.add_argument("--attempts", type=int, default=32)
    args = parser.parse_args()
    words = list(dict.fromkeys((ROOT / "studio/common.txt").read_text().split()))
    if args.first:
        words = [*words[: args.first], *".,!?:;"]
    writer = Writer(args.run)
    if args.hand not in ("all", *writer.hands):
        parser.error(f"--hand must be all or one of {', '.join(writer.hands)}")
    for hand in writer.hands.values() if args.hand == "all" else [writer.hands[args.hand]]:
        began, failed = time.time(), []
        futures = {writer.start(hand, "text", word, args.attempts): word for word in words}
        for done, future in enumerate(as_completed(futures), 1):
            if future.exception() or not future.result().options:
                failed.append(futures[future])
            if done % 50 == 0 or done == len(futures):
                print(f"{hand.name}: {done} of {len(futures)} after {time.time() - began:.0f}s", flush=True)
        if failed:
            print(f"{hand.name}: could not write {' '.join(failed)}. Run this again to retry.", flush=True)


if __name__ == "__main__":
    main()
