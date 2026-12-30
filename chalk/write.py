"""Turn typed text into handwriting: yours, or that of another person we have samples of.

The model writes one word (or one piece of math) at a time, several times over, after seeing samples of that
person's writing.
Two handwriting readers then put the attempts in order, easiest to read first. With one reader choosing and the other
judging, on phrases kept out of training, this cut the letters read wrongly from more than 20% for single attempts to
about 3%.
Long words are still often misspelled that way, so they are written in parts of a few letters and put together.

Words are kept once written, and written in advance where possible, because the model takes ten seconds or more to
answer.
"""

from __future__ import annotations

import json
import re
import string
import threading
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import islice, pairwise, product

import numpy as np

from chalk.bank import Entry, WordBank, fingerprint
from chalk.hand import BASELINE, Piece, encode_piece
from chalk.hands import Hand, load_hands
from chalk.ink import Strokes, decode
from chalk.latex import distance
from chalk.model import ROOT, attempts, connect, finished_replies, hand_conversation

SHOWN = 20  # samples the model sees before each word, the same ones every time so that it can answer sooner
SHOWN_WITH_MATH = 3  # of the phrases, if there is also math to show
TEMPERATURE = 0.6
FINALISTS = 8  # attempts that both readers look at
WRONG_DIGITS = 100.0  # enough to put a misread number behind every number that was read correctly
DIGIT_GAP = 16.0  # between the parts of a number that was written in parts, in page units
LETTER_GAP = 10.0  # the same for a word
LONG = 6  # letters from which a word is written in parts
OPTIONS = 5  # attempts kept for each word, best first
MAX_TEXT = 1500  # characters
WAITING = 150  # words that may be written in advance at the same time
PUNCTUATION = ".,!?:;"
MATH = re.compile(r"\$([^$\n]+)\$")
TALL = re.compile(r"\\(?:[dt]?frac|sum|prod|int|iint|oint|lim|begin|binom)")
PLAIN = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2026": "..."}
)


@dataclass(frozen=True)
class Item:
    line: int
    kind: str  # "text" or "math"
    text: str
    joined: bool = False  # written right after the item before it, without a space


def tidy_latex(latex: str) -> str:
    """The way MathWriting spells things: no spacing commands, and braces around every sub- and superscript."""
    latex = re.sub(r"\\[,;:! ]|\\q?quad(?![A-Za-z])", " ", latex)
    latex = re.sub(r"([_^])\s*(\\[A-Za-z]+|[^\s{\\])", r"\1{\2}", latex)
    latex = re.sub(r"(\\[A-Za-z]+)\s+(?![A-Za-z])", r"\1", latex)
    return re.sub(r"(?<!\\)(\\[A-Za-z]+)?\s+", lambda m: f"{m[1]} " if m[1] else "", latex).strip()


def split(text: str) -> list[Item]:
    items = []
    for number, line in enumerate(text.translate(PLAIN).splitlines()):
        at, spaced = 0, True
        for match in [*MATH.finditer(line), None]:
            words = line[at : match.start() if match else None]
            for i, word in enumerate(words.split()):
                joined = i == 0 and not spaced and not words[0].isspace()
                # Punctuation is written on its own, so that a word can be reused whatever follows it.
                body = word.rstrip(PUNCTUATION)
                parts = [body, *word[len(body) :]] if body else [*word]
                items += [Item(number, "text", part, joined=joined or n > 0) for n, part in enumerate(parts)]
            if words:
                spaced = words[-1].isspace()
            if match:
                if latex := tidy_latex(match[1]):
                    # A lone letter or number has nothing around it to set its size, so it is written as a word.
                    kind = "text" if latex.isalnum() else "math"
                    items.append(Item(number, kind, latex, joined=not spaced))
                at, spaced = match.end(), False
    return items


def is_number(text: str) -> bool:
    return any(c.isdigit() for c in text) and not any(c.isalpha() for c in text)


def is_long_word(text: str) -> bool:
    """Words the model often misspells as a whole. The readers do not catch that: they guess the word that was meant."""
    return len(text) >= LONG and bool(re.fullmatch(r"[A-Za-z]+(?:['-][A-Za-z]+)*", text))


def ways_to_split(word: str) -> list[list[str]]:
    """Two ways to cut a long word into parts of three to five letters or so, which the model rarely misspells."""
    count = 2 if len(word) < 10 else -(-len(word) // 4)
    even = [round(i * len(word) / count) for i in range(count + 1)]
    shifted = [0, *(cut - 1 for cut in even[1:-1]), len(word)]
    if len(word) % count:  # rounding already made some parts longer, so move the cuts the other way
        shifted = [0, *(len(word) - cut for cut in even[-2:0:-1]), len(word)]
    ways = [even, shifted]
    if even == shifted:
        ways[1] = [0, *(cut + 1 for cut in even[1:-1]), len(word)]
    return [[word[a:b] for a, b in pairwise(cuts)] for cuts in ways]


def broad_samples(pieces: list[Piece], count: int) -> list[Piece]:
    """Samples that together show every letter, and the common ones several times. The most useful one comes last."""
    missing = Counter({c: 3 for c in string.ascii_letters + string.digits + ".,'?!"})
    left, chosen = list(pieces), []
    for _ in range(min(count, len(left))):
        best = max(left, key=lambda p: sum((missing & Counter(p.text)).values()))
        left.remove(best)
        chosen.append(best)
        missing -= Counter(best.text)
    return chosen[::-1]


def most_typical(drawings: list[Strokes]) -> list[float]:
    """How far each drawing is from the middle one in size, place and strokes, for marks no reader can read."""
    points = [np.concatenate(d) for d in drawings]
    shapes = np.array([[*np.ptp(p, axis=0), p[:, 1].min(), 20 * len(d)] for p, d in zip(points, drawings, strict=True)])
    return np.abs(shapes - np.median(shapes, axis=0)).sum(axis=1).tolist()


def side_by_side(parts: list[Strokes], gap: float) -> Strokes:
    """Pieces of writing that each start at x = 0, one after the other."""
    joined, x = [], 0.0
    for part in parts:
        joined += [s + np.array([x, 0.0]) for s in part]
        x = max(float(s[:, 0].max()) for s in joined) + gap
    return joined


def sit_on_line(strokes: Strokes, latex: str, size: float) -> Strokes:
    """Math at the size of the writing around it. Tall math is centred on the letters, the rest stands on the line."""
    points = np.concatenate(strokes)
    if TALL.search(latex):
        level = (points[:, 1].min() + points[:, 1].max()) / 2 + 30 / size
    else:
        level = float(np.median([s[:, 1].max() for s in strokes]))
    return [(s - [points[:, 0].min(), level]) * size for s in strokes]


class Writer:
    def __init__(self, run: str = "big"):
        from chalk.reader import Reader, TextReader

        self.hands = load_hands()
        progress = json.loads((ROOT / "runs" / run / "progress.json").read_text())
        self.sampler = connect().create_sampling_client(model_path=progress["sampler"])
        self.fast, self.math_reader = TextReader(half=True), Reader()
        self.careful = TextReader(TextReader.LARGE, half=True)
        self.reading = threading.Lock()  # the readers share one graphics chip
        self.samples = {hand.id: self._samples(hand) for hand in self.hands.values()}
        self.banks = {
            hand.id: WordBank(
                ROOT / f"data/words/{run}-{hand.id}-{fingerprint(self.samples[hand.id], hand.math)}.jsonl"
            )
            for hand in self.hands.values()
        }
        self.jobs: dict[tuple, Future] = {}
        self.starting = threading.Lock()
        self.pool = ThreadPoolExecutor(WAITING, thread_name_prefix="word")

    @staticmethod
    def _samples(hand: Hand) -> list[tuple[str, str]]:
        return [(p.text, encode_piece(p.strokes, hand.scale)) for p in broad_samples(hand.pieces, SHOWN)]

    def ask(self, hand: Hand, kind: str, text: str, count: int):
        samples = self.samples[hand.id]
        if kind == "math" and hand.math:
            samples = samples[-SHOWN_WITH_MATH:]
        math = hand.math if kind == "math" else ()
        return attempts(self.sampler, hand_conversation(samples, text, math, kind == "math"), TEMPERATURE, count)

    def rank(self, hand: Hand, kind: str, text: str, replies: list[str], careful: bool = True) -> list[Strokes]:
        """The well-formed attempts, easiest to read first, each starting at x = 0 with the writing line at y = 0."""
        drawings = [d.strokes for d in map(decode, replies) if d.strokes and not d.bad_lines]
        ranked = self.in_order(kind, text, drawings, careful) if drawings else []
        if kind == "math":
            return [sit_on_line(strokes, text, hand.math_size) for strokes in ranked]
        lefts = [min(float(s[:, 0].min()) for s in strokes) for strokes in ranked]
        return [[s - [x, BASELINE] for s in strokes] for strokes, x in zip(ranked, lefts, strict=True)]

    def in_order(self, kind: str, text: str, drawings: list[Strokes], careful: bool = True) -> list[Strokes]:
        """The drawings that are easiest to read, best first. Without the careful reader it takes far less time."""
        with self.reading:
            if kind == "math":
                scores = [distance(text, seen) for seen in self.math_reader.read(drawings)]
            elif all(c in string.punctuation for c in text):
                scores = most_typical(drawings)
            else:
                scores = np.array(self.fast.surprise(drawings, text))
                if is_number(text):
                    # The math reader is far better with numbers, and a wrong digit is worse than an untidy one.
                    scores += WRONG_DIGITS * np.array([distance(text, s) for s in self.math_reader.read(drawings)])
                if careful:
                    best = np.argsort(scores)[:FINALISTS]
                    second = self.careful.surprise([drawings[i] for i in best], text)
                    drawings, scores = [drawings[i] for i in best], scores[best] + second
        return [drawings[i] for i in np.argsort(scores, kind="stable")]

    def reads_right(self, number: str, strokes: Strokes) -> bool:
        with self.reading:
            return distance(number, self.math_reader.read([strokes])[0]) == 0

    def word_in_parts(self, hand: Hand, word: str, count: int) -> list[Strokes]:
        """A long word put together from shorter parts, easiest to read first."""
        ways = ways_to_split(word)
        parts = dict.fromkeys(part for way in ways for part in way)
        futures = {part: self.ask(hand, "text", part, count) for part in parts}
        ranked = {
            part: self.rank(hand, "text", part, finished_replies(f.result()), False) for part, f in futures.items()
        }
        whole = []
        for way in ways:
            choices = [ranked[part][: 3 if len(way) == 2 else 2] for part in way]
            whole += [side_by_side(list(chosen), LETTER_GAP) for chosen in islice(product(*choices), 9)]
        return self.in_order("text", word, whole)[:OPTIONS] if whole else []

    def number_in_parts(self, hand: Hand, number: str, count: int) -> list[Strokes]:
        """A number the model gets wrong as a whole, written two characters at a time and put together."""
        parts = [number[i : i + 2] for i in range(0, len(number), 2)]
        futures = [self.ask(hand, "text", part, count) for part in parts]
        ranked = [
            self.rank(hand, "text", part, finished_replies(f.result())) for part, f in zip(parts, futures, strict=True)
        ]
        versions = min(len(options) for options in ranked)
        whole = [side_by_side([options[i] for options in ranked], DIGIT_GAP) for i in range(min(versions, OPTIONS))]
        return sorted(whole, key=lambda strokes: not self.reads_right(number, strokes))

    def options(self, hand: Hand, kind: str, text: str, replies: list[str], count: int) -> tuple[list[Strokes], bool]:
        """The best attempts, and whether they need checking because a number could not be read back."""
        options = self.rank(hand, kind, text, replies)
        if not options:  # rare: every attempt was malformed, so try once more
            options = self.rank(hand, kind, text, finished_replies(self.ask(hand, kind, text, count).result()))
        if kind == "math" or not is_number(text) or (options and self.reads_right(text, options[0])):
            return options[:OPTIONS], False
        in_parts = self.number_in_parts(hand, text, count) if len(text) > 2 else []
        if in_parts and self.reads_right(text, in_parts[0]):
            return in_parts, False
        return options[:OPTIONS], True

    def start(self, hand: Hand, kind: str, text: str, count: int) -> Future:
        """The word's ``Entry``, now or later. A word that is already there or on its way is not asked for again."""
        with self.starting:
            entry = self.banks[hand.id].get(kind, text)
            if entry and entry.good_enough(count):
                ready = Future()
                ready.set_result(entry)
                return ready
            key = (hand.id, kind, text, count)
            if key not in self.jobs:
                in_parts = kind == "text" and is_long_word(text)
                asked = None if in_parts else self.ask(hand, kind, text, count)
                self.jobs[key] = self.pool.submit(self._finish, key, asked)
            return self.jobs[key]

    def _finish(self, key: tuple, asked) -> Entry:
        hand_id, kind, text, count = key
        try:
            hand = self.hands[hand_id]
            if asked is None:
                options, doubtful = self.word_in_parts(hand, text, count), False
            else:
                options, doubtful = self.options(hand, kind, text, finished_replies(asked.result()), count)
            entry = Entry(kind, text, count, [[np.round(s, 1).tolist() for s in o] for o in options], doubtful)
            if options:
                self.banks[hand_id].put(entry)
            return entry
        finally:
            with self.starting:
                self.jobs.pop(key, None)

    def prepare(self, hand: Hand, items: Iterable[Item], count: int) -> None:
        """Start on words that will probably be needed soon."""
        for item in items:
            if len(self.jobs) >= WAITING:
                return
            self.start(hand, item.kind, item.text, count)

    def prefer(self, hand: Hand, kind: str, text: str, option: int) -> None:
        """Remember which version of a word was chosen on the page. Raises ValueError if there is no such version."""
        entry = self.banks[hand.id].get(kind, text)
        if entry is None:
            raise ValueError("unknown word")
        self.banks[hand.id].put(entry.prefer(option))

    def write(self, hand: Hand, items: list[Item], count: int) -> Iterator[dict]:
        """Every item with its best versions, in the order in which they are ready."""
        places: dict[Future, list[tuple[int, int]]] = {}
        used = Counter()
        started = {}
        for index, item in enumerate(items):
            key = (item.kind, item.text)
            if key not in started:
                started[key] = self.start(hand, *key, count)
            places.setdefault(started[key], []).append((index, used[key]))
            used[key] += 1
        for future in as_completed(places):
            entry = future.result()
            for index, nth in places[future]:
                turned = entry.turn(nth)
                yield {"index": index, "options": turned.options, "ids": turned.ids, "doubtful": entry.doubtful}
