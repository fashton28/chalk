import json
from pathlib import Path


def test_benchmark_prompts_are_well_formed():
    prompts = json.loads((Path(__file__).resolve().parent.parent / "benchmark/prompts.json").read_text())
    assert len({p["id"] for p in prompts}) == len({p["text"] for p in prompts}) == len(prompts) == 15
    assert {p["kind"] for p in prompts} == {"text", "math", "mixed"}
