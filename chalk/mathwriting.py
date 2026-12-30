"""Read Google's MathWriting recordings (InkML files, CC BY-NC-SA 4.0)."""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_NS = "{http://www.w3.org/2003/InkML}"


@dataclass(frozen=True)
class Recording:
    id: str
    latex: str
    strokes: list[np.ndarray]


def parse(name: str, inkml: bytes) -> Recording:
    root = ElementTree.fromstring(inkml)
    notes = {note.get("type"): note.text or "" for note in root.findall(f"{_NS}annotation")}
    strokes = [
        # Each sample is "x y t"; timing is not used.
        np.array([sample.split()[:2] for sample in (trace.text or "").strip().split(",")], dtype=float)
        for trace in root.findall(f"{_NS}trace")
    ]
    return Recording(name, (notes.get("normalizedLabel") or notes["label"]).strip(), strokes)


def load(folder: Path) -> Iterator[Recording]:
    """Every recording in a split's folder, in a stable order."""
    for path in sorted(folder.glob("*.inkml")):
        yield parse(path.stem, path.read_bytes())
