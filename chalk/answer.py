"""Answers questions, as text that can then be written by hand.

The answers come from Inkling 2 Mini as it was before we trained it, and after some thinking. On 80 math questions that
got 79 right, and our own model 62: learning to handwrite cost it some of its math.
"""

from __future__ import annotations

import re

import tinker
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tml_renderers import renderers
from tml_renderers import tinker as tml_tinker

from chalk.model import FREE_TIER, MODEL, clean_reply, connect

EFFORT = 0.5
TEMPERATURE = 0.3
MAX_TOKENS = 6000  # most of it is thinking, which nobody sees
ROLE = """You are a friendly tutor. Your answer will be written out by hand on one sheet of paper, so keep it short: \
at most 90 words, in plain sentences. Explain the steps that matter and end with the result.
Never use headings, bullet points, bold, tables, code, emoji or accented letters.
Put math between single dollar signs, as simple LaTeX without \\text, and at most 40 characters at a time. Put an \
important equation on a line of its own. Keep units and ordinary words outside the dollar signs, like $540$ meters. \
Write amounts of money in words, like 5 dollars."""


class NoAnswerError(Exception):
    """The model ran out of room or said nothing."""


def tidy(answer: str) -> str:
    """Plain text with math between single dollar signs, whatever habits the model fell back into."""
    answer = re.sub(r"\\\$(\d[\d,.]*\d|\d)", r"\1 dollars", answer)
    answer = re.sub(r"\$\$\s*(.+?)\s*\$\$|\\\[\s*(.+?)\s*\\\]", lambda m: f"\n${m[1] or m[2]}$\n", answer, flags=re.S)
    answer = re.sub(r"\\\(\s*(.+?)\s*\\\)", r"$\1$", answer)
    answer = re.sub(r"\$([^$]+)\$", lambda m: tidy_math(m[1]), answer)
    answer = re.sub(r"\*\*(.+?)\*\*", r"\1", answer)
    answer = re.sub(r"^[ \t]*(?:#+|[-*\u2022])[ \t]+", "", answer, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", answer).strip()


def tidy_math(latex: str) -> str:
    latex = " ".join(latex.split())
    latex = re.sub(r"\\(?:left|right|displaystyle)(?![A-Za-z])", "", latex).replace("\\dfrac", "\\frac")
    unit = re.search(r"\s*\\(?:text|mathrm)\{([^{}]*)\}$", latex)  # words are written better as words
    if unit:
        return f"${latex[: unit.start()]}$ {unit[1].strip()}" if unit.start() else unit[1].strip()
    return f"${latex.strip()}$"


class Tutor:
    def __init__(self):
        self.sampler = connect().create_sampling_client(base_model=FREE_TIER)
        self.renderer = renderers.Inkling2(effort=EFFORT)

    def answer(self, question: str) -> str:
        messages = [{"role": "system", "content": ROLE}, {"role": "user", "content": question}]
        spans, _ = self.renderer.render_for_completion(tinker_messages_to_message_list(messages))
        prompt = tml_tinker.token_spans_to_tinker_model_input(spans)
        params = tinker.SamplingParams(max_tokens=MAX_TOKENS, temperature=TEMPERATURE, stop=self.renderer.stop())
        [reply] = self.sampler.sample(prompt=prompt, num_samples=1, sampling_params=params).result().sequences
        text = tidy(clean_reply(get_tokenizer(MODEL).decode(reply.tokens)))
        if reply.stop_reason == "length" or not text:
            raise NoAnswerError
        return text
