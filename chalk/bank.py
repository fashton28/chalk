"""Words that were already written, so that they never have to be written again.

One file per hand in data/words/, with one word per line. Lines are only ever added, and the last one about a word
counts. The file's name depends on the samples the model is shown, so new samples of a hand start a new file.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

VARIETY = 3  # how many versions of a word take turns when it comes up again


@dataclass(frozen=True)
class Entry:
    kind: str  # "text", "math", or "piece" for a part of a word
    text: str
    count: int  # how many attempts these are the best of
    options: list  # the strokes of each version, best first
    doubtful: bool = False  # a number that could not be read back
    ids: list[int] = field(default_factory=list)  # names the versions, whatever order they are in
    picked: int = 0  # how many of the first versions were chosen by hand

    def __post_init__(self):
        if not self.ids:
            object.__setattr__(self, "ids", list(range(len(self.options))))

    def good_enough(self, count: int) -> bool:
        return self.picked > 0 or self.count >= count

    def turn(self, nth: int) -> Entry:
        """The versions in the order to offer them the ``nth`` time the word comes up on a page.

        Nobody writes a word the same way twice, so the best few take turns. Once some were picked by
        hand, only those do.
        """
        start = nth % max(self.picked or min(VARIETY, len(self.options)), 1)
        order = [start, *(i for i in range(len(self.options)) if i != start)]
        return replace(self, options=[self.options[i] for i in order], ids=[self.ids[i] for i in order])

    def prefer(self, option: int) -> Entry:
        """With the version called ``option`` first. Raises ValueError if there is none."""
        at = self.ids.index(option)
        order = [at, *(i for i in range(len(self.ids)) if i != at)]
        picked = min(self.picked + (at >= self.picked), VARIETY)
        return replace(self, options=[self.options[i] for i in order], ids=[self.ids[i] for i in order], picked=picked)


def fingerprint(*parts) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]


class WordBank:
    def __init__(self, path: Path):
        self.path, self.entries, self.seen, self.lock = path, {}, 0, threading.Lock()

    def _catch_up(self) -> None:
        """Read what was added since last time, perhaps by another program."""
        if not self.path.exists() or self.path.stat().st_size <= self.seen:
            return
        with self.path.open("rb") as file:
            file.seek(self.seen)
            new = file.read()
        whole = new[: new.rfind(b"\n") + 1]  # the last line may still be being written
        self.seen += len(whole)
        for line in whole.splitlines():
            entry = Entry(**json.loads(line))
            self.entries[entry.kind, entry.text] = entry

    def get(self, kind: str, text: str) -> Entry | None:
        with self.lock:
            self._catch_up()
            return self.entries.get((kind, text))

    def put(self, entry: Entry) -> None:
        line = json.dumps(asdict(entry), separators=(",", ":")).encode() + b"\n"
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            file = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(file, line)
            finally:
                os.close(file)
            self._catch_up()
