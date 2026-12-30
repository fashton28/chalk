"""Ordinary questions answered by the untrained model, so that learning to handwrite does not cost it other skills.

    uv run python -m chalk.chat

Questions are from Databricks Dolly 15k (CC BY-SA 3.0). Run it again to carry on after an interruption.
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from pathlib import Path

from chalk.model import FREE_TIER, ROOT, ask, connect

SOURCE = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
    "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl"
)
LONGEST = 1500  # characters in a question
TOGETHER = 100


def questions(raw: str, count: int) -> list[str]:
    rows = [json.loads(line) for line in raw.splitlines()]
    texts = sorted({f"{row['instruction']}\n\n{row['context']}".strip() for row in rows})
    return random.Random(0).sample([t for t in texts if len(t) <= LONGEST], count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=2500)
    parser.add_argument("--out", type=Path, default=ROOT / "data/chat.jsonl")
    args = parser.parse_args()

    download = ROOT / "data/dolly-download/dolly.jsonl"
    if not download.exists():
        download.parent.mkdir(parents=True, exist_ok=True)
        partial = download.with_suffix(".part")
        urllib.request.urlretrieve(SOURCE, partial)
        partial.rename(download)
    asked = args.out.with_suffix(".asked")
    done = int(asked.read_text()) if asked.exists() else 0
    wanted = questions(download.read_text(), args.count)
    sampler = connect().create_sampling_client(base_model=FREE_TIER)
    for start in range(done, len(wanted), TOGETHER):
        batch = wanted[start : start + TOGETHER]
        # Answers cut off for length are dropped: learning from them would teach the model to stop mid-sentence.
        answers = ask(sampler, batch, temperature=0.7, unfinished="")
        kept = [{"question": q, "answer": a} for q, a in zip(batch, answers, strict=True) if a]
        with args.out.open("a") as f:
            f.writelines(json.dumps(row) + "\n" for row in kept)
        asked.write_text(str(start + len(batch)))
        print(f"{start + len(batch)} asked, {len(kept)} of the last {len(batch)} kept", flush=True)


if __name__ == "__main__":
    main()
