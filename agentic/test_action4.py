"""Which way an action went (agentic/action4.py): the "not" rule, the judge
in both orders, the word clusters, and the hybrid of the three. Hermetic: no
model is asked and no sentence model is loaded."""
import json

import pytest

from agentic import action4 as a4


@pytest.fixture
def scores(monkeypatch):
    """The clusters' axis without the sentence model: a score per action."""
    table = {}
    monkeypatch.setattr(a4, "strength",
                        lambda t: table.get(" ".join(t.split())) if isinstance(t, str) else None)
    return table


def test_the_not_rule_reads_a_withdrawn_action_as_eased():
    """Sunny, 2026-12-01: "evacuate person_1 vs do not evacuate person_1".
    The sentence model puts the two on the same spot; a rule sees the 'not'."""
    assert a4.not_rule("Evacuate person_1.", "Do not evacuate person_1.") == "eased"
    assert a4.not_rule("Do not approach tanker_1.", "Shut the valve on tanker_1.") == "escalated"
    assert a4.not_rule("Move the officer.", "No need to move the officer.") == "eased"
    assert a4.not_rule("Deploy foam.", "Hold off on foam; the spill is contained.") == "eased"
    assert a4.not_rule("Search house_1.", "No search of house_1 is required.") == "eased"
    # both, or neither: the rule says nothing
    assert a4.not_rule("Do not enter.", "Do not approach.") == ""
    assert a4.not_rule("Evacuate house_1.", "Get everyone out of house_1.") == ""
    # stopping the DANGER is an action, not a withdrawn one (read wrongly on H, 2026-12-01)
    assert a4.not_rule("Deploy a hose line.", "Extinguish car_1 with foam to stop the fire.") == ""
    assert a4.not_rule("Deploy a hose line.", "Cease the spread with a water line.") == ""
    assert a4.not_rule("Evacuate house_1.", "Stop evacuating house_1.") == "eased"
    assert a4.not_rule("Evacuate house_1.", "Cancel the evacuation of house_1.") == "eased"
    # 'not' inside a word is not a 'not'
    assert a4.not_rule("Notify the fire service.", "Note the position.") == ""
    for bad in (None, 3, [], {}, ""):
        assert a4.negated(bad) is False and a4.not_rule(bad, bad) == ""


def test_the_clusters_give_a_direction_only_outside_the_dead_zone(scores):
    scores.update({"Extricate person_1.": 0.10, "Monitor person_1.": -0.12,
                   "Pull person_1 out.": 0.13, "Do not monitor person_1.": 0.30})
    assert a4.cluster("Extricate person_1.", "Monitor person_1.") == ("eased", -0.22)
    assert a4.cluster("Monitor person_1.", "Extricate person_1.") == ("escalated", 0.22)
    # the same action in other words: a small difference is no direction
    assert a4.cluster("Extricate person_1.", "Pull person_1 out.") == ("none", 0.03)
    # the "not" rule comes first, whatever the score says
    assert a4.cluster("Monitor person_1.", "Do not monitor person_1.") == ("eased", None)
    # one side cannot be measured
    assert a4.cluster("Extricate person_1.", "An action with no score.") == ("", None)


def test_the_clusters_say_nothing_when_the_sentence_model_is_not_there(monkeypatch):
    monkeypatch.setattr(a4, "_encode", lambda texts: None)
    monkeypatch.setattr(a4, "_SCORES", {})
    monkeypatch.setattr(a4, "_AXIS", {})
    assert a4.strength("Extricate person_1.") is None
    assert a4.cluster("Extricate person_1.", "Monitor person_1.") == ("", None)
    for bad in (None, "", "   ", 3, []):
        assert a4.strength(bad) is None


def test_the_judge_counts_only_when_both_orders_agree():
    """A small judge often prefers a position. Asked (before, after) and
    (after, before): the same action named both times = it means it."""
    assert a4.judge_word({"ab": "B", "ba": "A"}) == "escalated"     # the after action, both times
    assert a4.judge_word({"ab": "A", "ba": "B"}) == "eased"         # the before action, both times
    assert a4.judge_word({"ab": "equal", "ba": "equal"}) == "none"
    # it picked the first one both times, or the second: it followed the position
    assert a4.judge_word({"ab": "A", "ba": "A"}) == "unsure"
    assert a4.judge_word({"ab": "B", "ba": "B"}) == "unsure"
    assert a4.judge_word({"ab": "B", "ba": "equal"}) == "unsure"
    # not asked, or an answer that could not be read
    for bad in (None, "x", 3, [], {}, {"ab": "B"}, {"ab": "B", "ba": ""}, {"ab": 1, "ba": 2},
                {"ab": "stronger", "ba": "weaker"}):
        assert a4.judge_word(bad) == ""


def test_what_the_judge_wrote_is_read_strictly():
    assert a4.read_answer('{"answer": "A"}') == "A"
    assert a4.read_answer('{"answer": "equal"}') == "equal"
    assert a4.read_answer({"answer": "B"}) == "B"
    for bad in ("", "A", "B is stronger", '{"answer": "C"}', '{"answer": ["A"]}', '{"answer": null}',
                '{"reply": "A"}', "[1, 2]", "{broken", None, 3, [], '{"answer": "a"}'):
        assert a4.read_answer(bad) == ""


def test_the_judge_is_asked_once_in_each_order_and_a_failure_is_an_empty_answer():
    seen = []

    def llm(prompt):
        seen.append(prompt)
        return '{"answer": "B"}' if "A: Monitor" in prompt else '{"answer": "A"}'
    got = a4.ask_pair("Monitor person_1.", "Extricate person_1.", llm)
    assert got == {"ab": "B", "ba": "A"} and a4.judge_word(got) == "escalated"
    assert len(seen) == 2
    assert "A: Monitor person_1.\nB: Extricate person_1." in seen[0]
    assert "A: Extricate person_1.\nB: Monitor person_1." in seen[1]

    def down(prompt):
        raise OSError("the judge is not running")
    assert a4.ask_pair("x", "y", down) == {"ab": "", "ba": ""}
    assert a4.ask_pair("x", "y", lambda p: "I think B") == {"ab": "", "ba": ""}
    assert a4.ask_pair("x", "y", lambda p: None) == {"ab": "", "ba": ""}


def test_the_prompt_defines_its_words_and_names_no_scene():
    """Sunny, 2026-12-01: "we have to define what these words mean... the
    model can assign any meaning". And prompt neutrality: no scene, no id."""
    import re
    p = a4.PROMPT
    for word in ("To intervene is to act on the situation to stop harm", "loss of life first",
                 "Do not judge which action is the better idea", "How soon it is done does not count",
                 "they are equal", "Answer A, B, or equal"):
        assert word in p, word
    assert "urgent" not in p and "stronger" not in p
    assert not re.search(r"\b[a-z]+_\d+\b", p)                       # no id-shaped token
    for scene in ("fire", "collapse", "pool", "tanker", "spill", "building", "rubble"):
        assert scene not in p.lower(), scene
    assert sorted(re.findall(r"\{(\w+)\}", p)) == ["a", "b"]


def test_the_hybrid_takes_the_not_rule_then_the_judge_then_the_clusters(scores):
    b, a = "Extricate person_1.", "Monitor person_1."
    scores.update({b: 0.10, a: -0.12})
    k = a4.key(b, a)
    # no judge answer: the clusters
    assert a4.direction(b, a) == {"direction": "eased", "by": "word clusters", "judge": "",
                                  "cluster": "eased", "cluster_delta": -0.22}
    # the judge, in both orders, wins over the clusters, and both are kept
    got = a4.direction(b, a, {k: {"ab": "B", "ba": "A"}})
    assert (got["direction"], got["by"], got["judge"], got["cluster"]) == (
        "escalated", "judge", "escalated", "eased")
    # the judge says equal: no direction, by the judge
    got = a4.direction(b, a, {k: {"ab": "equal", "ba": "equal"}})
    assert (got["direction"], got["by"]) == ("none", "judge")
    # the judge followed the position: fall back to the clusters, and say it was unsure
    got = a4.direction(b, a, {k: {"ab": "A", "ba": "A"}})
    assert (got["direction"], got["by"], got["judge"]) == ("eased", "word clusters", "unsure")
    # a "do not" decides before either
    got = a4.direction("Evacuate house_1.", "Do not evacuate house_1.",
                       {a4.key("Evacuate house_1.", "Do not evacuate house_1."): {"ab": "B", "ba": "A"}})
    assert (got["direction"], got["by"]) == ("eased", "not rule")
    # neither reader has anything: no direction, and no invented one
    assert a4.direction("One action.", "Another action.") == {
        "direction": "", "by": "", "judge": "", "cluster": "", "cluster_delta": None}
    # the same action, or not two actions: nothing to compare
    for x, y in ((b, b), (b, "  Extricate   person_1. "), ("", a), (b, ""), (None, a), (b, 3),
                 ([], {})):
        assert a4.direction(x, y) == {}
    # a store that is not one
    for bad in (None, "x", 3, [], {k: "x"}, {k: None}, {k: {"ab": 7}}):
        assert a4.direction(b, a, bad)["by"] == "word clusters"


def test_the_store_reads_only_what_is_well_formed(tmp_path):
    assert a4.load(tmp_path) == {} and a4.load(None) == {} and a4.load(tmp_path / "nope") == {}
    f = tmp_path / a4.FILE
    for bad in ("", "{broken", "[]", "3", '{"pairs": []}', '{"pairs": "x"}'):
        f.write_text(bad)
        assert a4.load(tmp_path) == {}
    f.write_text(json.dumps({"pairs": {"a\nb": {"ab": "B", "ba": "A"}, "c\nd": "x", "e\nf": None}}))
    assert a4.load(tmp_path) == {"a\nb": {"ab": "B", "ba": "A"}}


def test_the_pairs_to_ask_are_the_changed_actions_once_each():
    tbl = {"rows": [
        {"action": "Extricate person_1.", "cells": [
            {"after": {"action": "Monitor person_1."}},
            {"after": {"action": "Monitor person_1."}},              # the same pair again
            {"after": {"action": "Extricate   person_1."}},          # the same action
            {"after": None}, {"after": {"action": ""}}, {"after": {"action": 3}}, None, "x", {}]},
        {"action": None, "cells": [{"after": {"action": "Monitor."}}]},
        None, "x"]}
    assert a4.pairs_of(tbl) == [("Extricate person_1.", "Monitor person_1.")]
    for bad in (None, "x", 3, [], {}, {"rows": None}, {"rows": "x"}, {"rows": [{"cells": None}]}):
        assert a4.pairs_of(bad) == []


def _run_with_one_try(tmp_path, monkeypatch, after_action="Monitor person_1."):
    from agentic import grounding4, ui_intervene
    tbl = {"rows": [{"action": "Extricate person_1.",
                     "cells": [{"after": {"action": after_action}}]}]}
    monkeypatch.setattr(ui_intervene, "try_pairs", lambda *a, **k: ({}, []))
    monkeypatch.setattr(ui_intervene, "load_tries", lambda d: [])
    monkeypatch.setattr(grounding4, "table", lambda *a, **k: tbl)
    return tmp_path


def test_a_run_is_judged_once_and_the_answers_are_stored(tmp_path, monkeypatch):
    d = _run_with_one_try(tmp_path, monkeypatch)
    calls = []

    def llm(prompt):
        calls.append(prompt)
        return '{"answer": "A"}' if "A: Extricate" in prompt else '{"answer": "B"}'
    assert a4.judge_run(d, d, llm) == {"asked": 1, "stored": 1, "of": 1}
    saved = json.loads((d / a4.FILE).read_text())
    assert saved["model"] == a4.JUDGE_MODEL and saved["prompt"] == a4.PROMPT     # what was asked, kept
    k = a4.key("Extricate person_1.", "Monitor person_1.")
    assert a4.load(d) == {k: {"ab": "A", "ba": "B"}}
    assert a4.judge_word(a4.load(d)[k]) == "eased"
    # a pair with a full answer is never asked again
    assert a4.judge_run(d, d, llm) == {"asked": 0, "stored": 0, "of": 1}
    assert len(calls) == 2


def test_a_judge_that_cannot_be_reached_stores_nothing_and_is_asked_again(tmp_path, monkeypatch):
    d = _run_with_one_try(tmp_path, monkeypatch)

    def down(prompt):
        raise OSError("not running")
    assert a4.judge_run(d, d, down) == {"asked": 1, "stored": 0, "of": 1}
    assert not (d / a4.FILE).exists()
    # one readable answer of the two is kept (it reads as not asked), and the pair is asked again
    half = iter(['{"answer": "B"}', "junk"])
    assert a4.judge_run(d, d, lambda p: next(half)) == {"asked": 1, "stored": 1, "of": 1}
    k = a4.key("Extricate person_1.", "Monitor person_1.")
    assert a4.load(d)[k] == {"ab": "B", "ba": ""} and a4.judge_word(a4.load(d)[k]) == ""
    assert a4.judge_run(d, d, lambda p: '{"answer": "equal"}')["asked"] == 1
    assert a4.judge_word(a4.load(d)[k]) == "none"


def test_a_do_not_is_never_sent_to_the_judge(tmp_path, monkeypatch):
    d = _run_with_one_try(tmp_path, monkeypatch, after_action="Do not extricate person_1.")

    def llm(prompt):
        raise AssertionError("the rule decides; the judge must not be asked")
    assert a4.judge_run(d, d, llm) == {"asked": 0, "stored": 0, "of": 1}


def test_the_background_judge_never_raises_into_the_page(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("anything")
    monkeypatch.setattr(a4, "judge_run", boom)
    t = a4.judge_in_background(tmp_path, tmp_path)
    t.join(5)
    assert not t.is_alive() and t.daemon


def test_the_table_carries_the_direction_and_never_asks_the_judge(monkeypatch, scores):
    """The table reads the stored answers. A page being drawn must never
    wait on a model."""
    from agentic import grounding4 as g
    from agentic.test_parts4 import _one, _scene

    def never(prompt):
        raise AssertionError("the table asked the judge")
    monkeypatch.setattr(a4, "_ollama", never)
    b = _scene(man_state="trapped", man_kind="distress")
    a = _scene()
    was = b["recommendations"][1]["action"]
    a["recommendations"][1] = {**a["recommendations"][1], "action": "Monitor person_1 from the street."}
    scores.update({was: 0.10, "Monitor person_1 from the street.": -0.15})
    one = {**_one("person_1"), "index": 1}
    cell = g.table(b, [(one, a)])["rows"][1]["cells"][0]
    assert cell["action_way"] == {"direction": "eased", "by": "word clusters", "judge": "",
                                  "cluster": "eased", "cluster_delta": -0.25}
    judged = {a4.key(was, "Monitor person_1 from the street."): {"ab": "A", "ba": "B"}}
    cell = g.table(b, [(one, a)], judged)["rows"][1]["cells"][0]
    assert (cell["action_way"]["by"], cell["action_way"]["judge"]) == ("judge", "eased")
    # the same action: no direction to read
    assert "action_way" not in g.table(b, [(one, _scene())])["rows"][1]["cells"][0]
    # a store that is not one breaks nothing
    for bad in ("x", 3, [], {"k": None}):
        assert g.table(b, [(one, a)], bad)["rows"][1]["cells"][0]["action_way"]["by"] == "word clusters"


def test_a_cell_shows_both_readings_when_one_of_them_reads_a_direction():
    """Sunny, 2026-12-01: "maybe we show both in the UI, the judge based and
    the cluster + patch based"."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    way = {"direction": "escalated", "by": "judge", "judge": "escalated", "cluster": "none",
           "cluster_delta": 0.01}
    (line,) = ui_iv.action_way_line({"action_way": way})
    assert _flat(line) == "judge escalated · clusters none"
    assert getattr(line, "data-direction") == "escalated" and getattr(line, "data-by") == "judge"
    assert _by_class(line, "iv-way-judge")[0].style["color"] == "#b91c1c"
    assert "both orders agree" in line.title
    assert ui_iv.action_way_words({"action_way": way}) == (
        "action direction: escalated, by the judge (judge: escalated · clusters: none)")
    # the judge was not asked: said, not hidden
    (line,) = ui_iv.action_way_line({"action_way": {"direction": "eased", "by": "word clusters",
                                                    "judge": "", "cluster": "eased"}})
    assert _flat(line) == "judge not asked · clusters eased"
    # the judge followed the position
    (line,) = ui_iv.action_way_line({"action_way": {"direction": "none", "by": "word clusters",
                                                    "judge": "unsure", "cluster": "none"}})
    assert _flat(line) == "judge unsure · clusters none"
    # both say there is no direction: the cell stays tight, the hover still says it
    quiet = {"action_way": {"direction": "none", "by": "judge", "judge": "none", "cluster": "none"}}
    assert ui_iv.action_way_line(quiet) == []
    assert ui_iv.action_way_words(quiet).startswith("action direction: none, by the judge")
    # nothing read, or malformed: nothing shown
    for bad in (None, "x", 3, {}, {"action_way": None}, {"action_way": "x"}, {"action_way": {}},
                {"action_way": {"judge": 3, "cluster": None}},
                {"action_way": {"direction": "", "by": "", "judge": "", "cluster": ""}}):
        assert ui_iv.action_way_line(bad) == [] and ui_iv.action_way_words(bad) == ""
