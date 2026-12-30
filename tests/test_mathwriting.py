from chalk.ink import decode
from chalk.mathwriting import parse
from chalk.prepare import process

INKML = b"""<ink xmlns="http://www.w3.org/2003/InkML">
<annotation type="label">1 - x</annotation><annotation type="normalizedLabel">%s</annotation>
<trace id="0">0.0 0.0 0.0,50.0 0.0 10.0,100.0 0.0 20.0</trace><trace id="1">50.0 50.0 30.0</trace></ink>"""


def test_parse_prefers_the_normalized_label_and_drops_time():
    recording = parse("a", INKML % b"1-x")
    assert recording.latex == "1-x"
    assert [s.shape for s in recording.strokes] == [(3, 2), (1, 2)]


def test_process_encodes_or_says_why_not():
    split, outcome, row = process(("train", "a", INKML % b"1-x"))
    assert (split, outcome) == ("train", "kept")
    assert decode(row["ink"]).bad_lines == 0
    assert process(("train", "a", INKML % (b"x" * 151)))[1:] == ("latex too long", None)
