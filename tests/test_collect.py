import json
import string
import threading
import urllib.error
import urllib.request

import pytest

from chalk.collect import ROOT, load_prompts, make_server

PIECE = {"id": "text-01", "strokes": [[[1, 2, 0, 0.5], [3, 4, 8, 0.5]]], "width": 900, "height": 400, "baseline": 250}


@pytest.fixture
def site(tmp_path):
    server = make_server(("127.0.0.1", 0), "key", tmp_path / "mine")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", tmp_path / "mine"
    server.shutdown()
    server.server_close()


def send(url, data=None):
    try:
        with urllib.request.urlopen(url, data=data, timeout=5) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as error:
        return error.code, b""


def test_saves_a_piece_and_remembers_it(site):
    url, out = site
    assert send(f"{url}/key/")[0] == 200
    assert send(f"{url}/key/piece", json.dumps(PIECE).encode())[0] == 204
    saved = json.loads((out / "text-01.json").read_text())
    assert saved["text"] == load_prompts()[0]["text"] and saved["strokes"] == PIECE["strokes"]
    done = {p["id"] for p in json.loads(send(f"{url}/key/prompts")[1]) if p["done"]}
    assert done == {"text-01"}


def test_needs_the_key(site):
    url, out = site
    assert {send(url + path)[0] for path in ("/", "/wrong/", "/key", "/key/../x")} == {404}
    assert send(f"{url}/wrong/piece", json.dumps(PIECE).encode())[0] == 404
    assert not out.exists()


@pytest.mark.parametrize(
    "change", [{"id": "../../x"}, {"strokes": []}, {"strokes": [[]]}, {"strokes": [[[1, 2]]]}, {"width": float("nan")}]
)
def test_refuses_bad_pieces(site, change):
    url, out = site
    assert send(f"{url}/key/piece", json.dumps(PIECE | change).encode())[0] == 400
    assert not out.exists()


def test_prompts_cover_the_alphabet_and_avoid_the_benchmark():
    prompts = load_prompts()
    text = "".join(p["text"] for p in prompts if p["kind"] == "text")
    assert set(string.ascii_letters + string.digits + ".,?!'\"-:;()&=") <= set(text)
    benchmark = {p["text"] for p in json.loads((ROOT / "benchmark/prompts.json").read_text())}
    assert benchmark.isdisjoint(p["text"] for p in prompts)
    assert len({p["id"] for p in prompts}) == len(prompts)
