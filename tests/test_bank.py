import pytest

from chalk.bank import Entry, WordBank


def test_keeps_words_and_sees_those_of_other_programs(tmp_path):
    ours, theirs = WordBank(tmp_path / "a/words.jsonl"), WordBank(tmp_path / "a/words.jsonl")
    assert ours.get("text", "the") is None
    theirs.put(Entry("text", "the", 4, ["x"]))
    assert ours.get("text", "the").options == ["x"] and ours.get("math", "the") is None
    ours.put(Entry("text", "the", 16, ["y"]))
    assert theirs.get("text", "the").count == 16


def test_waits_for_a_line_that_is_still_being_written(tmp_path):
    bank = WordBank(tmp_path / "words.jsonl")
    bank.put(Entry("text", "a", 4, ["x"]))
    first = bank.path.read_bytes()
    second = first.replace(b'"a"', b'"b"')
    bank.path.write_bytes(first + second[:20])
    fresh = WordBank(bank.path)
    assert fresh.get("text", "a") and not fresh.get("text", "b")
    bank.path.write_bytes(first + second)
    assert fresh.get("text", "b")


def test_versions_take_turns_until_one_is_picked():
    entry = Entry("text", "the", 4, ["a", "b", "c", "d"])
    assert [entry.turn(n).options[0] for n in range(4)] == ["a", "b", "c", "a"]
    picked = entry.prefer(3)
    assert [picked.turn(n).options[0] for n in range(3)] == ["d", "d", "d"]
    assert picked.good_enough(16) and not entry.good_enough(16)
    both = picked.prefer(1)
    assert [both.turn(n).options[0] for n in range(3)] == ["b", "d", "b"] and both.prefer(1).picked == 2
    assert sorted(both.options) == ["a", "b", "c", "d"]
    with pytest.raises(ValueError):
        entry.prefer(9)
