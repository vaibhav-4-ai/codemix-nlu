from cmx.annotations import ANNOTATION, read_jsonl, read_pair_marks
from cmx.evaluate import interval, macro_f1, pair_groups, slot_spans, summarize


def test_slot_spans_basic():
    assert slot_spans(["B-time", "I-time", "O", "B-date"]) == {(0, 1, "time"), (3, 3, "date")}


def test_slot_spans_i_without_b_starts_a_slot():
    assert slot_spans(["O", "I-place"]) == {(1, 1, "place")}


def test_slot_spans_type_change_splits():
    assert slot_spans(["B-time", "I-date"]) == {(0, 0, "time"), (1, 1, "date")}


def test_summarize_pools_seeds():
    # 2 sentences, 3 seeds: 3 + 0 right out of 6; 2 slots found out of 2 true + 2 guessed
    entries = [
        {"right": 3, "hits": 2, "true": 2, "guessed": 2},
        {"right": 0, "hits": 0, "true": 0, "guessed": 0},
    ]
    accuracy, slot_f1 = summarize(entries, 3)
    assert accuracy == 0.5
    assert slot_f1 == 1.0


def test_interval_middle_95():
    low, high = interval(list(range(1000)))
    assert low == 25
    assert high == 974


def test_macro_f1_weights_every_intent_equally():
    # alarm: 3 seeds right; music: 3 seeds wrong (guessed alarm)
    entries = [
        {"intent": "alarm", "guesses": ["alarm", "alarm", "alarm"]},
        {"intent": "music", "guesses": ["alarm", "alarm", "alarm"]},
    ]
    # alarm F1 = 2*3 / (3 + 6) = 0.667, music F1 = 0 -> average 0.333
    assert abs(macro_f1(entries) - (2 * 3 / 9) / 2) < 1e-9


def test_pair_groups_drops_the_marked_pairs():
    marks = {"2": "value", "3": "meaning"}
    groups = pair_groups(["1", "2", "3"], marks)
    assert groups[0] == ("all pairs", ["1", "2", "3"])
    assert groups[1] == ("without changed values", ["1", "3"])
    assert groups[2] == ("same content only", ["1"])


def test_pair_marks_belong_to_the_test_set():
    test_ids = set()
    for row in read_jsonl(ANNOTATION / "test_set_hinglish.jsonl"):
        test_ids.add(row["id"])
    marks = read_pair_marks()
    assert len(marks) == 59
    for row_id, mark in marks.items():
        assert row_id in test_ids
        assert mark in ("value", "meaning")
