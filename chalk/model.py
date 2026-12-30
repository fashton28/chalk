"""Everything that touches Inkling: prompts, training examples, connecting to Tinker, and asking for drawings."""

from __future__ import annotations

import sys
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import tinker
from dotenv import load_dotenv
from tinker_cookbook.messages import TrainOnWhat
from tinker_cookbook.supervised.data import conversation_to_datums
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tml_renderers import renderers
from tml_renderers import tinker as tml_tinker

ROOT = Path(__file__).resolve().parent.parent
MODEL = "thinkingmachines/Inkling-2-Mini"
FREE_TIER = f"{MODEL}:peft:65536:free"
PRICE_PER_MILLION = 0.75  # dollars per million training tokens on the paid tier, October 2026
RENDERER = renderers.Inkling2(effort=0.0)  # writing is not a reasoning task; must match between training and sampling
CONNECT_SECONDS = 90
MAX_REPLY_TOKENS = 700


def write_prompt(latex: str) -> str:
    return f"Handwrite this math as pen strokes:\n{latex}"


def text_prompt(text: str) -> str:
    return f"Handwrite this text as pen strokes:\n{text}"


def read_prompt(ink: str) -> str:
    return f"Read these pen strokes as LaTeX:\n{ink}"


def example(prompt: str, answer: str) -> tinker.Datum:
    """One training example. Only the answer is graded, and every token of it counts the same."""
    conversation = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    [datum] = conversation_to_datums(conversation, RENDERER, None, TrainOnWhat.LAST_ASSISTANT_MESSAGE, reduction="none")
    return datum


def turns(prompts_and_ink: list[tuple[str, str]]) -> list[dict]:
    return [
        turn
        for prompt, ink in prompts_and_ink
        for turn in ({"role": "user", "content": prompt}, {"role": "assistant", "content": ink})
    ]


def hand_conversation(
    samples: list[tuple[str, str]], text: str, math_samples: tuple[tuple[str, str], ...] = (), math: bool = False
) -> list[dict]:
    """A person's (text, ink) samples as earlier turns, then the request to write ``text``."""
    known = [(text_prompt(t), ink) for t, ink in samples] + [(write_prompt(t), ink) for t, ink in math_samples]
    return [*turns(known), {"role": "user", "content": write_prompt(text) if math else text_prompt(text)}]


def hand_example(pieces: list[tuple[str, str]], math: tuple[tuple[str, str], ...] = ()) -> tinker.Datum:
    """Several (text, ink) pieces by one person as one conversation, graded on all the ink. Any math comes last.

    The first piece has to be written blind. Every later one can be written to match those before it.
    """
    known = [(text_prompt(t), ink) for t, ink in pieces] + [(write_prompt(t), ink) for t, ink in math]
    [datum] = conversation_to_datums(turns(known), RENDERER, None, TrainOnWhat.ALL_ASSISTANT_MESSAGES, reduction="none")
    return datum


def connect() -> tinker.ServiceClient:
    load_dotenv(ROOT / ".env")
    return tinker.ServiceClient()


def wait_for_session(future):
    """The SDK retries a billing block forever and only logs a warning, so without a limit this would hang."""
    try:
        return future.result(timeout=CONNECT_SECONDS)
    except (FutureTimeout, TimeoutError):
        sys.exit(f"Tinker gave no session in {CONNECT_SECONDS}s. Any warning above says why (often billing).")


def ask(
    sampler: tinker.SamplingClient,
    prompts: list[str | list[dict]],
    temperature: float,
    seed: int = 0,
    unfinished: str | None = None,
) -> list[str]:
    """One reply to each prompt. A prompt can also be a conversation, for example from ``hand_conversation``.

    A reply that ran out of room is returned as far as it got, or as ``unfinished`` if that is given.
    """
    tokenizer = get_tokenizer(MODEL)
    params = tinker.SamplingParams(
        max_tokens=MAX_REPLY_TOKENS, temperature=temperature, seed=seed, stop=RENDERER.stop()
    )
    futures = []
    for prompt in prompts:
        conversation = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        messages = tinker_messages_to_message_list(conversation)
        spans, _ = RENDERER.render_for_completion(messages)
        model_input = tml_tinker.token_spans_to_tinker_model_input(spans)
        futures.append(sampler.sample(prompt=model_input, num_samples=1, sampling_params=params))
    sequences = [f.result().sequences[0] for f in futures]
    return [
        unfinished if unfinished is not None and s.stop_reason == "length" else clean_reply(tokenizer.decode(s.tokens))
        for s in sequences
    ]


def attempts(sampler: tinker.SamplingClient, conversation: list[dict], temperature: float, count: int):
    """A future for ``count`` different replies to one conversation; see ``finished_replies``.

    There is deliberately no seed. With one, Tinker returns the same reply ``count`` times.
    """
    spans, _ = RENDERER.render_for_completion(tinker_messages_to_message_list(conversation))
    params = tinker.SamplingParams(max_tokens=MAX_REPLY_TOKENS, temperature=temperature, stop=RENDERER.stop())
    prompt = tml_tinker.token_spans_to_tinker_model_input(spans)
    return sampler.sample(prompt=prompt, num_samples=count, sampling_params=params)


def finished_replies(response) -> list[str]:
    """The replies that came to an end by themselves. The others usually got stuck drawing loops."""
    tokenizer = get_tokenizer(MODEL)
    return [clean_reply(tokenizer.decode(s.tokens)) for s in response.sequences if s.stop_reason != "length"]


def clean_reply(reply: str) -> str:
    """The text of a reply without the chat format's markers around it."""
    return reply.split("<|content_text|>")[-1].split("<|end_message|>")[0].strip()
