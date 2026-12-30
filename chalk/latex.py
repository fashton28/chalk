"""Decide whether two pieces of LaTeX look the same once handwritten.

The same formula can be typed many ways, and handwriting cannot show some differences at all, such as fonts. So both
sides are reduced to a plain list of symbols first. Being strict or lenient here moves the score, so always report the
score of real handwriting next to a model's.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

_TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|[^\s~]", re.DOTALL)


def _words(text: str) -> list[str]:
    return text.split()


_IGNORED = {
    *_words(r"\left \right \middle \big \Big \bigg \Bigg \bigl \bigr \Bigl \Bigr \biggl \biggr \Biggl \Biggr"),
    *_words(r"\displaystyle \textstyle \scriptstyle \scriptscriptstyle \limits \nolimits \quad \qquad \hline"),
    *_words(r"\mathrm \mathbf \mathit \mathsf \mathtt \mathcal \mathbb \mathfrak \mathscr \boldsymbol \bm \rm \bf \it"),
    *_words(r"\text \textrm \textbf \textit \mbox \hbox \operatorname \, \: \; \!"),
    "\\ ",
}
_SAME_LOOK = [
    r"\le \leq \leqslant",
    r"\ge \geq \geqslant",
    r"\ne \neq",
    r"\to \rightarrow \longrightarrow",
    r"\leftarrow \gets \longleftarrow",
    r"\Rightarrow \implies \Longrightarrow",
    r"\Leftrightarrow \iff \Longleftrightarrow",
    r"\mapsto \longmapsto",
    r"\{ \lbrace",
    r"\} \rbrace",
    r"[ \lbrack",
    r"] \rbrack",
    r"| \vert \lvert \rvert \mid",
    r"\| \Vert \lVert \rVert \parallel",
    r"< \lt \langle",
    r"> \gt \rangle",
    r"* \ast",
    r": \colon",
    r"\cdot \bullet \cdotp",
    r"\wedge \land \bigwedge",
    r"\vee \lor \bigvee",
    r"\neg \lnot",
    r"\backslash \setminus \smallsetminus",
    r"\bar \overline",
    r"\hat \widehat",
    r"\tilde \widetilde",
    r"\vec \overrightarrow",
    r"\epsilon \varepsilon",
    r"\phi \varphi",
    r"\theta \vartheta",
    r"\rho \varrho",
    r"\sigma \varsigma",
    r"\emptyset \varnothing",
    r"\Delta \triangle",
    r"\sum \Sigma",
    r"\prod \Pi",
    r"\cup \bigcup",
    r"\cap \bigcap",
    r"\oplus \bigoplus",
    r"\otimes \bigotimes",
    r"\hbar \hslash",
    r"\perp \bot",
    r"\dagger \dag",
    r"\sim \thicksim",
    r"\ldots \cdots \dots \dotsc \dotsb \hdots",
    r"\frac \dfrac \tfrac \cfrac",
    r"\binom \dbinom \tbinom",
]
_CANONICAL = {other: names[0] for names in map(_words, _SAME_LOOK) for other in names[1:]}
_SPELLED_OUT = set(
    _words(
        r"\log \ln \lg \exp \sin \cos \tan \cot \sec \csc \sinh \cosh \tanh \coth \arcsin \arccos \arctan"
        r" \lim \max \min \sup \inf \det \dim \deg \ker \gcd \arg \hom \Pr"
    )
)
_ARGUMENTS = {
    r"\frac": 2,
    r"\binom": 2,
    r"\sqrt": 1,
    **dict.fromkeys(_words(r"\bar \hat \tilde \vec \dot \ddot \underline \check \breve \acute \grave"), 1),
}


def symbols(latex: str) -> list[str]:
    """The formula as a flat list of symbols and structure marks."""
    tokens = []
    for token in _TOKEN.findall(latex.strip().rstrip(".,")):
        token = _CANONICAL.get(token, token)
        if token in _SPELLED_OUT:
            tokens += token[1:]
        elif token == r"\iint":
            tokens += [r"\int"] * 2
        elif token == r"\iiint":
            tokens += [r"\int"] * 3
        elif token not in _IGNORED:
            tokens.append(token)
    return _Parser(tokens).sequence(until=None)


class _Parser:
    def __init__(self, tokens: list[str]):
        self.tokens, self.at = tokens, 0

    def _next(self) -> str | None:
        if self.at == len(self.tokens):
            return None
        self.at += 1
        return self.tokens[self.at - 1]

    def _peek(self) -> str | None:
        return self.tokens[self.at] if self.at < len(self.tokens) else None

    def sequence(self, until: str | None) -> list[str]:
        out: list[str] = []
        while (token := self._next()) is not None and token != until:
            if token in "_^'" or token == r"\prime":
                self.at -= 1
                out += self._scripts()
            else:
                out += self._item(token)
        return out

    def _item(self, token: str) -> list[str]:
        if token == "{":
            return self.sequence(until="}")  # braces only group, they are not drawn
        if token == r"\sqrt" and self._peek() == "[":
            self._next()
            return [token, "[", *self.sequence(until="]"), "]", *self._argument()]
        if token in _ARGUMENTS:
            return [token, *(symbol for _ in range(_ARGUMENTS[token]) for symbol in self._argument())]
        return [token]

    def _argument(self) -> list[str]:
        token = self._next()
        return ["{", *(self._item(token) if token else []), "}"]

    def _scripts(self) -> list[str]:
        """Neighbouring sub- and superscripts, always in the same order. Primes are superscripts."""
        low: list[str] = []
        high: list[str] = []
        while (token := self._peek()) in ("_", "^", "'", r"\prime"):
            self._next()
            if token == "_":
                low += self._argument()[1:-1]
            elif token == "^":
                inner = self._argument()[1:-1]
                high += inner[2:-1] if inner[:2] == ["^", "{"] else inner  # ^{\prime} is one prime, not a nested one
            else:
                high.append(r"\prime")
        return [*(["_", "{", *low, "}"] if low else []), *(["^", "{", *high, "}"] if high else [])]


def distance(wanted: str, seen: str) -> float:
    """Symbols that differ, as a share of the wanted formula. 0 means they look the same."""
    a = symbols(wanted)
    return edit_distance(a, symbols(seen)) / max(len(a), 1)


def edit_distance(a: Sequence, b: Sequence) -> int:
    """How many insertions, deletions and swaps turn one sequence into the other."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return row[-1]
