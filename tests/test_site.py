"""The explainer site re-implements the encoder in JavaScript. These checks keep the two honest."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from chalk.ink import encode

SITE = Path(__file__).resolve().parent.parent / "site"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_encoder_matches_python():
    rng = np.random.default_rng(0)
    drawings = [
        [np.cumsum(rng.normal(size=(rng.integers(1, 80), 2)), axis=0) * 7 for _ in range(rng.integers(1, 9))]
        for _ in range(100)
    ]
    script = (
        f"const ink=require({json.dumps(str(SITE / 'ink.js'))});"
        "const d=JSON.parse(require('fs').readFileSync(0));"
        "console.log(JSON.stringify(d.map(s=>ink.encode(s))))"
    )
    payload = json.dumps([[stroke.tolist() for stroke in drawing] for drawing in drawings])
    result = subprocess.run(["node", "-e", script], input=payload, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [encode(drawing) for drawing in drawings]


def test_every_internal_link_has_a_target():
    html = (SITE / "index.html").read_text()
    ids = re.findall(r'\bid="([^"]+)"', html)
    assert len(ids) == len(set(ids))
    assert set(re.findall(r'href="#([^"]+)"', html)) <= set(ids)
