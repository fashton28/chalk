"""Pieces of one to three characters from which any word or number can be put together without asking the model.

    uv run python -m chalk.pieces    # rebuilds studio/pieces.txt and studio/common.txt from data/dolly-download

The model needs six seconds or more to answer, however short the word. Pieces that were written in advance are joined
in a fraction of a second. Longer pieces would need fewer joins, but there are too many of them and the model misspells
the ones that are hard to pronounce.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache

from chalk.model import ROOT

LIST = ROOT / "studio/pieces.txt"
COMMON = ROOT / "studio/common.txt"
LONGEST = 3
SINGLES = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'-.,:/%$+"
ENDINGS = ["n't", "'s", "'re", "'ll", "'ve", "'m", "'d"]
COST = {1: 4.0, 2: 1.6, 3: 1.0}  # a lone letter joins badly, so it is only used if there is no other way


@lru_cache(1)
def all_pieces() -> frozenset[str]:
    return frozenset(LIST.read_text().split())


def cut(text: str, pieces: frozenset[str] | None = None) -> list[str] | None:
    """The best way to put ``text`` together, or None if it has characters there are no pieces for."""
    pieces = all_pieces() if pieces is None else pieces
    best: list[tuple[float, list[str]] | None] = [(0.0, [])]
    for end in range(1, len(text) + 1):
        ways = [
            (best[start][0] + COST[end - start], [*best[start][1], text[start:end]])
            for start in range(max(0, end - LONGEST), end)
            if best[start] and text[start:end] in pieces
        ]
        best.append(min(ways, key=lambda way: way[0]) if ways else None)
    return best[-1][1] if best[-1] else None


def choose_pieces(words: Counter, pairs: int = 500, threes: int = 1100, capitals: int = 260) -> list[str]:
    """The letter combinations found in the most words, and everything needed for words that have none of them."""
    counts = {2: Counter(), 3: Counter()}
    for word, count in words.items():
        for size, counter in counts.items():
            for i in range(len(word) - size + 1):
                counter[word[i : i + size]] += count**0.5  # so that a few very common words do not decide everything
    most = lambda size, kind, n: [p for p, _ in counts[size].most_common() if kind(p)][:n]  # noqa: E731
    digits = [f"{n:02}" for n in range(100)]
    lower, title = str.islower, lambda p: p.istitle() and p.isalpha()
    chosen = [*most(2, lower, pairs), *most(3, lower, threes), *most(2, title, capitals // 2)]
    return list(dict.fromkeys([*SINGLES, *digits, *ENDINGS, *chosen, *most(3, title, capitals // 2)]))


def main() -> None:
    lines = (ROOT / "data/dolly-download/dolly.jsonl").read_text().splitlines()
    text = " ".join(str(v) for line in lines for k, v in json.loads(line).items() if k != "category")
    words = Counter(re.findall(r"(?<![\w'])[A-Za-z]+(?![\w'])", text))
    usual = Counter({w: n for w, n in words.items() if w.islower() or w.istitle()})
    LIST.write_text("\n".join(choose_pieces(usual)) + "\n")
    # Short words look a little better written whole. Longer ones are put together from pieces.
    known = COMMON.read_text().split()
    short = [w for w, n in usual.most_common() if 2 <= len(w) <= 5 and n >= 60]
    new = [w for w in short if w not in set(known)]
    lines = [" ".join(new[i : i + 20]) for i in range(0, len(new), 20)]
    if lines:
        COMMON.write_text(COMMON.read_text().rstrip("\n") + "\n" + "\n".join(lines) + "\n")
    print(f"{len(LIST.read_text().split())} pieces, {len(known) + len(new)} words")


if __name__ == "__main__":
    main()
