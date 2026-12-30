import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chalk.answer import NoAnswerError
from chalk.bank import WordBank
from chalk.hand import Piece
from chalk.hands import Hand, brush_hands, load_hands, usual_gaps
from chalk.pieces import cut
from chalk.studio import make_server
from chalk.write import Item, Writer, is_long_word, side_by_side, sit_on_line, split, tidy_latex


def test_split_keeps_lines_and_math():
    assert split("Hi \u2018Sam\u2019\n\nlet $x^2$, or $ y $.") == [
        Item(0, "text", "Hi"),
        Item(0, "text", "'Sam'"),
        Item(2, "text", "let"),
        Item(2, "math", "x^{2}"),
        Item(2, "text", ",", joined=True),
        Item(2, "text", "or"),
        Item(2, "text", "y"),
        Item(2, "text", ".", joined=True),
    ]
    assert split("costs $5 today") == [Item(0, "text", "costs"), Item(0, "text", "$5"), Item(0, "text", "today")]
    assert split(" \n ") == []


def test_split_writes_punctuation_on_its_own():
    assert [(i.text, i.joined) for i in split("Hi?! 3.50, (ok). ...")] == [
        ("Hi", False),
        ("?", True),
        ("!", True),
        ("3.50", False),
        (",", True),
        ("(ok)", False),
        (".", True),
        (".", False),
        (".", True),
        (".", True),
    ]


@pytest.mark.parametrize(
    ("typed", "tidy"),
    [
        (r"x = \frac{-b \pm \sqrt{b^{2} - 4ac}}{2a}", r"x=\frac{-b\pm\sqrt{b^{2}-4ac}}{2a}"),
        (r"\int_{0}^{1} x^2 \, dx", r"\int_{0}^{1}x^{2}dx"),
        (r"\alpha + \pi r", r"\alpha+\pi r"),
        (r"x_\alpha", r"x_{\alpha}"),
    ],
)
def test_tidy_latex(typed, tidy):
    assert tidy_latex(typed) == tidy


def test_math_sits_on_the_line():
    strokes = [np.array([[10.0, 0.0], [20.0, 50.0]]), np.array([[30.0, 10.0], [40.0, 50.0]])]
    [first, _] = sit_on_line(strokes, "ab", 2.0)
    assert first.tolist() == [[0, -100], [20, 0]]
    tall = np.concatenate(sit_on_line(strokes, r"\frac{a}{b}", 2.0))
    assert (tall[:, 1].min() + tall[:, 1].max()) / 2 == -30


def test_parts_of_a_number_are_put_next_to_each_other():
    part = [np.array([[0.0, 0.0], [10.0, 5.0]])]
    assert [s.tolist() for s in side_by_side([part, part], 4)] == [[[0, 0], [10, 5]], [[14, 0], [24, 5]]]


def test_long_words():
    assert all(map(is_long_word, ["Friday", "couldn't", "well-read"]))
    assert not any(map(is_long_word, ["hello", "123456", "x2y2z2", "......"]))


def test_numbers_are_checked(monkeypatch):
    writer = Writer.__new__(Writer)
    monkeypatch.setattr(writer, "rank", lambda *_: ["whole"], raising=False)
    monkeypatch.setattr(writer, "reads_right", lambda number, _: number == "12", raising=False)
    assert writer.options(None, "text", "word", [], 1) == (["whole"], False)
    assert writer.options(None, "text", "12", [], 1) == (["whole"], False)
    assert writer.options(None, "text", "13", [], 1) == (["whole"], True)


class FakeWriter:
    hands = {"mine": Hand("mine", "Yours", [Piece("Hi", [np.array([[0.0, 0.0], [30.0, 9.0]])])], 1.0, [50.0])}  # noqa: RUF012

    def write(self, hand, items, count):
        if items[0].text == "break":
            raise RuntimeError
        yield {"index": 0, "options": [], "count": count}

    def prepare(self, hand, items, count):
        self.prepared = [item.text for item in items]

    def prefer(self, hand, kind, text, option):
        if option != 3:
            raise ValueError


class FakeTutor:
    def answer(self, question):
        if question == "hard":
            raise NoAnswerError
        return "a" * 1501 if question == "long" else "It is $4$."


@pytest.fixture
def url():
    server = make_server(("127.0.0.1", 0), FakeWriter(), FakeTutor())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def post(url, body, page="write", **headers):
    headers = {"Content-Type": "application/json", **headers}
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{url}/{page}", body, headers), timeout=5) as reply:
            lines = reply.read().splitlines()
            return reply.status, [json.loads(line) for line in lines] if page == "write" else None
    except urllib.error.HTTPError as error:
        return error.code, None


def test_streams_words(url):
    asked = {"text": "hi", "quality": "best", "hand": "mine"}
    status, [first, word, last] = post(url, json.dumps(asked).encode())
    assert status == 200 and [i["text"] for i in first["items"]] == ["hi"]
    assert word["count"] == 16 and last == {"done": True}
    assert "error" in post(url, json.dumps({**asked, "text": "break"}).encode())[1][-1]


def test_refuses_bad_requests_and_other_sites(url):
    asked = {"text": "hi", "quality": "best", "hand": "mine"}
    good = json.dumps(asked).encode()
    assert post(url, good, Host="evil.example")[0] == 404
    assert post(url, good, **{"Content-Type": "text/plain"})[0] == 404
    for change in ({"text": " "}, {"text": 5}, {"text": "a" * 1501}, {"quality": "?"}, {"hand": "nobody"}):
        assert post(url, json.dumps({**asked, **change}).encode())[0] == 400
    for body in (b"{", b"[]", b"{}"):
        assert post(url, body)[0] == 400


def test_lists_the_hands(url):
    with urllib.request.urlopen(f"{url}/hands", timeout=5) as reply:
        [hand] = json.loads(reply.read())
    assert hand["id"] == "mine" and hand["name"] == "Yours" and len(hand["strokes"]) == 1


def test_usual_gaps():
    piece = Piece("a b", [np.array([[0.0, 0.0], [10.0, 0.0]]), np.array([[30.0, 0.0], [40.0, 0.0]])])
    assert usual_gaps([(piece, [0, 1])], 2.0) == [40.0]
    assert usual_gaps([(piece, None)], 2.0) == [45.0, 60.0]


def test_brush_hands_keep_the_chosen_order(tmp_path):
    row = {"text": "a", "scale": 1.0, "words": [0], "strokes": [[[0.0, 0.0], [9.0, 9.0]]]}
    pq.write_table(pa.Table.from_pylist([{**row, "writer": w} for w in ("1", "2", "3")]), tmp_path / "b.parquet")
    chosen = [{"writer": "3", "name": "C"}, {"writer": "9", "name": "missing"}, {"writer": "1", "name": "A"}]
    assert [h.id for h in brush_hands(tmp_path / "b.parquet", chosen)] == ["brush-3", "brush-1"]
    with pytest.raises(SystemExit):
        load_hands(tmp_path / "none", tmp_path / "none.parquet")


def test_head_start_and_favourites(url):
    asked = {"text": "hi there", "quality": "best", "hand": "mine"}
    assert post(url, json.dumps(asked).encode(), "prepare")[0] == 202
    choice = {"text": "hi", "kind": "text", "hand": "mine", "id": 3}
    assert post(url, json.dumps(choice).encode(), "prefer")[0] == 200
    assert post(url, json.dumps({**choice, "id": 9}).encode(), "prefer")[0] == 400
    for page in ("prepare", "prefer"):
        assert post(url, json.dumps(asked).encode(), page, Host="evil.example")[0] == 404


@pytest.fixture
def writer(tmp_path):
    writer = Writer.__new__(Writer)
    writer.hands, writer.banks = FakeWriter.hands, {"mine": WordBank(tmp_path / "words.jsonl")}
    writer.jobs, writer.starting, writer.pool = {}, threading.Lock(), ThreadPoolExecutor(8)
    writer.joiners = ThreadPoolExecutor(8)
    writer.asked, writer.slow = [], threading.Event()

    def ask(hand, kind, text, count):
        writer.asked.append(text)
        answer = Future()
        answer.set_result(SimpleNamespace(sequences=[]))
        return answer

    def options(hand, kind, text, replies, count):
        if text == "slow":
            assert writer.slow.wait(5)
        if text == "fail":
            raise RuntimeError
        return [[np.array([[float(n), 0.0]])] for n in range(4)], False

    writer.ask, writer.options = ask, options
    writer.in_order = lambda kind, text, drawings, careful=True: drawings
    writer.reads_right = lambda number, strokes: number != "9999"
    yield writer
    writer.slow.set()
    writer.pool.shutdown()
    writer.joiners.shutdown()


def test_words_come_when_ready_and_are_asked_for_once(writer):
    hand, items = writer.hands["mine"], split("slow the cat the")
    writer.prepare(hand, items, 4)
    words = writer.write(hand, items, 4)
    early = [next(words) for _ in range(3)]
    assert sorted(w["index"] for w in early) == [1, 2, 3]
    writer.slow.set()
    assert next(words)["index"] == 0
    assert sorted(writer.asked) == ["cat", "slow", "the"]
    first, again = (next(w for w in early if w["index"] == i) for i in (1, 3))
    assert first["ids"] == [0, 1, 2, 3] and again["ids"] == [1, 0, 2, 3]
    list(writer.write(hand, items, 4))
    assert len(writer.asked) == 3
    list(writer.write(hand, items, 16))  # better quality than what is kept
    assert len(writer.asked) == 6 and not writer.jobs


def test_a_failed_word_can_be_tried_again(writer):
    hand = writer.hands["mine"]
    for _ in range(2):
        with pytest.raises(RuntimeError):
            list(writer.write(hand, split("fail"), 4))
    assert writer.asked == ["fail", "fail"] and not writer.jobs


def test_long_words_are_joined_from_pieces_that_are_kept(writer):
    hand = writer.hands["mine"]
    [word] = writer.write(hand, split("Friday"), 4)
    assert sorted(writer.asked) == sorted(cut("Friday")) and len(word["options"]) > 1
    first = word["options"][0]
    assert [stroke[0][0] for stroke in first] == [10.0 * n for n in range(len(first))]
    writer.asked.clear()
    list(writer.write(hand, split("Friday Fri day"), 4))
    assert set(writer.asked) <= {"Fri", "day"} - set(cut("Friday"))


def test_nothing_waits_for_the_model_once_its_pieces_are_there(writer):
    hand = writer.hands["mine"]
    for piece in {*cut("mug"), *cut("1234"), *cut("9999")}:
        writer.start(hand, "piece", piece, 4).result()
    writer.asked.clear()
    list(writer.write(hand, split("mug 1234"), 4))
    assert writer.asked == []
    list(writer.write(hand, split("9999"), 4))  # could not be read back, so the model has a go
    assert writer.asked == ["9999"]
    writer.start(hand, "text", "mugs", 4, whole=True).result()
    assert writer.asked[-1] == "mugs"


def test_answers_questions(url):
    def ask(question, **headers):
        body = json.dumps({"text": question, "hand": "mine"}).encode()
        headers = {"Content-Type": "application/json", **headers}
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{url}/ask", body, headers), timeout=5) as reply:
                return reply.status, reply.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, None

    assert ask("2 + 2?") == (200, "It is $4$.")
    assert [ask(q)[0] for q in (" ", "hard", "long")] == [400, 422, 422]
    assert ask("2 + 2?", Host="evil.example")[0] == 404
