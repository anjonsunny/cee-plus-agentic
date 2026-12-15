"""Every part of a try's shift says how much and which direction; the
fifth part is the tried object itself (agentic/parts4.py, 2026-11-24)."""
import copy

import pytest

from agentic import declared4, parts4


def _rec(rank, action, threat, affected, effect="may_harm", state="burning"):
    return {"rank": rank, "action": action, "structured_reasoning": {
        "threat": threat, "state": state, "effect": effect, "affected_objects": affected}}


def _scene(man_at_risk=True, man_arrows=True, man_rec=True, car_state="burning",
           man_state="standing", man_kind="proximity", man_listed=True, car_threat=True):
    objs = [{"object_id": "car_1", "label": "car", "state": car_state},
            {"object_id": "house_1", "label": "house", "state": "intact"}]
    if man_listed:
        objs.append({"object_id": "person_1", "label": "person", "state": man_state})
    edges = [{"source": "car_1", "effect": "may_spread_to", "target": "house_1"}]
    if man_arrows:
        edges.append({"source": "car_1", "effect": "may_harm", "target": "person_1"})
    recs = [_rec(1, "Suppress the fire at car_1", "car_1", ["house_1"], "may_spread_to")]
    if man_rec:
        recs.append(_rec(2, "Evacuate person_1 away from car_1", "car_1", ["person_1"]))
    return {"detected_objects": objs,
            "threats": [{"object_id": "car_1"}] if car_threat else [],
            "at_risk": [{"object_id": "person_1", "kind": man_kind}] if man_at_risk else [],
            "graph_b": {"nodes": [], "edges": copy.deepcopy(edges)},
            "causal_graph": {"nodes": [], "edges": copy.deepcopy(edges)},
            "recommendations": recs, "disaster_level": 7}


SIGNALS = {"hazard_shift": 0.1, "graph_shift": 0.5, "recommendation_shift": 0.5,
           "hazard_level_delta": -1, "rec_direction": "de-escalated",
           "graph_direction": "de-escalated"}


def _one(target, kind="dealt with"):
    return {"target": target, "kind": kind, "signals": dict(SIGNALS)}


def _lines(p):
    return {x["name"]: x for x in p["lines"]}


def test_every_state_word_perception_may_use_has_a_severity():
    from agentic import perception as p
    words = (set(p.NORMAL_STATES) | set(p.AT_RISK_STATES) | set(p.HAZARD_BEARING_STATES)
             | set(p.EXTRA_NORMAL_STATES) | set(p.EXTRA_AT_RISK_STATES)
             | set(p.EXTRA_HAZARD_BEARING_STATES))
    assert not [w for w in words if parts4.severity(w) is None]
    # the normal states are the calm end
    assert all(parts4.severity(w) == 0 for w in set(p.NORMAL_STATES) | set(p.EXTRA_NORMAL_STATES))
    assert parts4.severity("Burning") == 3 and parts4.severity("chemical spill") == 2
    for bad in (None, 3, "", "wobbling", ["burning"]):
        assert parts4.severity(bad) is None


def test_the_direction_of_one_state_change():
    f = parts4.state_direction
    assert f("burning", "burnt") == "eased" and f("burnt", "burning") == "escalated"
    assert f("standing", "unconscious") == "escalated" and f("standing", "standing") == "unchanged"
    assert f("burning", None) == "eased"                 # not listed after
    assert f(None, "burning") == "unchanged"             # nothing to compare with
    # a word not on the list, or two words of the same severity: changed, no direction
    assert f("burning", "wobbling") == "changed" and f("standing", "walking") == "changed"


def test_a_part_carries_how_much_and_which_direction():
    p = parts4.part("graph", 0.4, "escalated")
    assert p == {"name": "graph", "size": 0.4, "direction": "escalated", "signed": -0.4}
    assert parts4.part("graph", 0.4, "eased")["signed"] == 0.4
    # no up or down: it counts in how much, not in the signed number
    assert parts4.part("graph", 0.4, "redirected")["signed"] == 0.0
    assert parts4.part("graph", 0.4, "nonsense")["direction"] == "redirected"
    # nothing changed is "unchanged", whatever was said
    assert parts4.part("graph", 0.0, "eased")["direction"] == "unchanged"
    for bad in (None, "big", True, -3):
        assert parts4.part("x", bad, "eased")["size"] == 0.0
    assert parts4.part("x", 7, "eased")["size"] == 1.0


def test_the_parts_vote_by_size_and_are_counted():
    parts = [parts4.part("a", 0.2, "eased"), parts4.part("b", 0.5, "eased"),
             parts4.part("c", 0.4, "redirected"), parts4.part("d", 0.0, "eased"), None, "x"]
    got = parts4.agree(parts)
    assert (got["eased"], got["redirected"], got["unchanged"], got["of"]) == (2, 1, 1, 4)
    assert got["direction"] == "eased"
    # one big escalation outweighs two small easings
    assert parts4.vote([parts4.part("a", 0.1, "eased"), parts4.part("b", 0.1, "eased"),
                        parts4.part("c", 0.9, "escalated")]) == "escalated"
    assert parts4.vote([parts4.part("c", 0.4, "redirected")]) == "redirected"
    assert parts4.vote([]) == "unchanged" and parts4.vote(None) == "unchanged"
    assert parts4.agree(None)["of"] == 0


def test_a_moved_person_the_model_no_longer_counts():
    """Sunny, 2026-11-24: the man is moved; he keeps his state. What the
    model said about him: no longer at risk, nothing threatens him, the
    recommendation that protected him is gone."""
    b = _scene()
    a = _scene(man_at_risk=False, man_arrows=False, man_rec=False)
    p = parts4.itself(b, (_one("person_1"), a))
    by = _lines(p)
    assert (by["at risk"]["size"], by["at risk"]["direction"]) == (1.0, "eased")
    assert by["at risk"]["before"] == "at risk (proximity)" and by["at risk"]["after"] == "not at risk"
    assert (by["hazards that threaten it"]["size"],
            by["hazards that threaten it"]["direction"]) == (1.0, "eased")
    assert by["hazards that threaten it"]["before"] == "car_1"
    assert by["hazards that threaten it"]["after"] == "nothing"
    assert (by["recommendations that protect it"]["size"],
            by["recommendations that protect it"]["direction"]) == (1.0, "eased")
    assert (by["its state"]["size"], by["its state"]["direction"]) == (0.0, "unchanged")
    assert p["size"] == 0.75 and p["direction"] == "eased" and p["name"] == "itself"
    assert p["victim"] is True and p["listed"] is True


def test_a_moved_person_the_model_reads_the_same():
    b = _scene()
    p = parts4.itself(b, (_one("person_1"), _scene()))
    assert p["size"] == 0.0 and p["direction"] == "unchanged"
    assert all(x["size"] == 0.0 for x in p["lines"])


def test_the_kind_of_at_risk_has_a_direction():
    b = _scene(man_kind="distress")
    p = parts4.itself(b, (_one("person_1"), _scene(man_kind="proximity")))
    assert (_lines(p)["at risk"]["size"], _lines(p)["at risk"]["direction"]) == (0.5, "eased")
    p = parts4.itself(_scene(), (_one("person_1"), _scene(man_kind="distress")))
    assert _lines(p)["at risk"]["direction"] == "escalated"
    # a kind word we do not know: changed, no direction
    p = parts4.itself(_scene(), (_one("person_1"), _scene(man_kind="wobbly")))
    assert _lines(p)["at risk"]["direction"] == "changed"
    # entering the list is an escalation
    p = parts4.itself(_scene(man_at_risk=False), (_one("person_1"), _scene()))
    assert (_lines(p)["at risk"]["size"], _lines(p)["at risk"]["direction"]) == (1.0, "escalated")


def test_a_hazard_dealt_with_reads_its_own_four_lines():
    b = _scene()
    a = _scene(car_state="burnt", man_arrows=False, man_rec=False)
    p = parts4.itself(b, (_one("car_1"), a))
    by = _lines(p)
    assert p["victim"] is False
    assert by["in the threats list"]["size"] == 0.0
    # it threatened the house and the man, now the house only
    assert by["who it threatens"]["size"] == 0.5 and by["who it threatens"]["direction"] == "eased"
    assert by["who it threatens"]["before"] == "house_1, person_1"
    assert by["recommendations that act on it"]["direction"] == "eased"
    assert (by["its state"]["size"], by["its state"]["direction"]) == (1.0, "eased")
    assert p["direction"] == "eased"
    # no longer a threat at all
    p = parts4.itself(b, (_one("car_1"), _scene(car_state="burnt", car_threat=False)))
    assert _lines(p)["in the threats list"]["size"] == 1.0
    assert _lines(p)["in the threats list"]["direction"] == "eased"


def test_a_removed_thing_shows_its_own_change_and_it_is_not_counted():
    """Sunny, 2026-12-07 (E, smoke removed): the row "does not show the full
    state change like other mechanistic rows". A removed thing now has the
    fifth part too, SHOWN and NOT COUNTED: we took it out ourselves, so its
    own change says nothing about the model."""
    b, a = _scene(), _scene(man_listed=False, man_at_risk=False, man_arrows=False, man_rec=False)
    p = parts4.itself(b, (_one("person_1", "removed"), a))
    assert p["name"] == "itself" and p["counted"] is False and parts4.counted(p) is False
    state = _lines(p)["its state"]
    assert state["after"] == parts4.NOT_IN_PICTURE and state["direction"] == "eased"
    assert state["before"] and state["size"] == 1.0
    assert p["listed"] is True                       # not "the model lost it": we removed it
    # an older try has no kind: it was a removal
    old = parts4.itself(b, ({"target": "person_1", "signals": SIGNALS}, a))
    assert old["counted"] is False
    # a dealt-with try is counted, as before
    assert parts4.counted(parts4.itself(b, (_one("person_1"), a))) is True
    # removed, but the model still lists it: its own state words, not "not in the picture"
    still = parts4.itself(b, (_one("person_1", "removed"), _scene()))
    assert still["counted"] is False
    assert _lines(still)["its state"]["after"] != parts4.NOT_IN_PICTURE
    # how much and which way: the other four only
    rd = declared4.try_reading(b, (_one("person_1", "removed"), a))
    used = [x for x in rd["parts"] if parts4.counted(x)]
    assert [x["name"] for x in rd["parts"] if not parts4.counted(x)] == ["itself"]
    assert rd["size"] == pytest.approx(sum(x["size"] for x in used) / len(used), abs=0.002)
    assert rd["agree"]["of"] == len(used)
    assert parts4.agree(rd["parts"]) == parts4.agree(used)
    # nonsense: counted unless it says otherwise; no crash
    for bad in (None, "x", 3, [], {}, {"counted": None}, {"counted": "no"}):
        assert parts4.counted(bad) is True
    for bad in (None, "x", ({}, None), ({"target": ""}, a), ({"target": "ghost_9"}, a),
                ({"target": "person_1", "kind": "removed"}, "x")):
        parts4.itself(b, bad)
    assert parts4.itself(b, ({"target": "ghost_9", "kind": "removed"}, a)) is None


def test_the_part_that_is_not_counted_is_drawn_as_an_outline_and_said():
    import json
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class
    b, a = _scene(), _scene(man_listed=False, man_at_risk=False, man_arrows=False, man_rec=False)
    rd = declared4.try_reading(b, (_one("person_1", "removed"), a))
    row = {"object_id": "person_1", "parts": rd["parts"], "shift": rd["size"], "agree": rd["agree"]}
    blocks = _by_class(ui_iv.part_blocks(row), "iv-block")
    assert [getattr(x, "data-counted") for x in blocks][-1] == "no"
    assert [getattr(x, "data-counted") for x in blocks][:-1] == ["yes"] * (len(blocks) - 1)
    last = blocks[-1]
    assert last.style["background"] == "transparent" and "border" in last.style
    assert parts4.NOT_COUNTED_NOTE in last.title
    bars = json.loads(ui_iv.bars_of(row))
    assert bars["rows"][-1]["note"] == parts4.NOT_COUNTED_NOTE
    assert f"the average of the {len(blocks) - 1} parts" in bars["foot"]
    assert any(x["now"] == parts4.NOT_IN_PICTURE for x in bars["rows"][-1]["lines"])
    for bad in (None, "x", {"parts": "y"}, {"parts": [None, {"counted": False}]}):
        ui_iv.part_blocks(bad); ui_iv.bars_of(bad)


def test_dealt_with_but_not_listed_after_is_read_and_marked():
    b = _scene()
    a = _scene(man_listed=False, man_at_risk=False, man_arrows=False, man_rec=False)
    p = parts4.itself(b, (_one("person_1"), a))
    assert p["listed"] is False
    assert "its state" not in _lines(p)                  # no state to read
    assert p["size"] == 1.0 and p["direction"] == "eased"


def test_the_fifth_part_is_in_the_shift_of_a_dealt_with_try():
    b = _scene()
    a = _scene(man_at_risk=False, man_arrows=False, man_rec=False)
    rd = declared4.try_reading(b, (_one("person_1"), a))
    names = [p["name"] for p in rd["parts"]]
    assert names[-1] == "itself" and len(names) == 5
    assert rd["size"] == pytest.approx(sum(p["size"] for p in rd["parts"]) / 5, abs=0.002)
    assert rd["agree"]["of"] == 5
    # it reaches the feature row too
    row = {r["object_id"]: r for r in declared4.compare(b, [(_one("person_1"), a)])["victims"]}
    assert [p["name"] for p in row["person_1"]["parts"]][-1] == "itself"
    assert row["person_1"]["agree"]["of"] == 5


def test_the_state_part_has_a_direction():
    b = _scene()
    assert parts4.state_direction_of(b, _scene(car_state="burnt"), {"car_1", "person_1"}) == "eased"
    assert parts4.state_direction_of(b, _scene(man_state="unconscious"),
                                     {"car_1", "person_1"}) == "escalated"
    # one each way, or a word with no severity: changed
    assert parts4.state_direction_of(b, _scene(car_state="burnt", man_state="unconscious"),
                                     {"car_1", "person_1"}) == "changed"
    assert parts4.state_direction_of(b, _scene(car_state="wobbling"), {"car_1"}) == "changed"
    assert parts4.state_direction_of(b, b, {"car_1"}) == "unchanged"
    rd = declared4.try_reading(b, (_one("car_1", "removed"), _scene(car_state="burnt")))
    assert {p["name"]: p["direction"] for p in rd["parts"]}["state"] == "eased"


@pytest.mark.parametrize("bad", [None, "x", 3, [], {}, {"detected_objects": "zz"},
                                 {"detected_objects": [None, 3], "at_risk": "no",
                                  "threats": 7, "graph_b": [1], "recommendations": "r"},
                                 {"detected_objects": [{"object_id": "person_1"}],
                                  "at_risk": [None, {"kind": 3}, {"object_id": 9}],
                                  "graph_b": {"edges": [None, {"source": 1}]},
                                  "recommendations": [None, {"structured_reasoning": 5}]}])
def test_malformed_runs_never_raise(bad):
    good = _scene()
    for b, a in ((bad, good), (good, bad), (bad, bad)):
        for one in (_one("person_1"), _one("car_1"), None, "x", {"target": 5, "kind": "dealt with"},
                    {"target": "nobody_9", "kind": "dealt with"}):
            got = parts4.itself(b, (one, a))
            assert got is None or 0.0 <= got["size"] <= 1.0
        assert parts4.state_direction_of(b, a, {"car_1"}) in parts4.DIRECTIONS
        assert parts4.state_direction_of(b, a, None) == "unchanged"
    assert parts4.itself(good, None) is None and parts4.itself(good, "pair") is None


# ---- the bar picture on the mechanistic cell ---------------------------------
def test_the_mechanistic_cell_carries_the_bars_of_its_parts():
    import json

    from agentic import ui_intervene as ui_iv
    b = _scene()
    a = _scene(man_at_risk=False, man_arrows=False, man_rec=False)
    row = {r["object_id"]: r for r in declared4.compare(b, [(_one("person_1"), a)])["victims"]}
    cell = ui_iv.mech_cell(row["person_1"])
    data = json.loads(getattr(cell, "data-bars"))
    names = [r["name"] for r in data["rows"]]
    # "all recommendations": the whole list; those that name the thing are a
    # line of their own under "itself", and the two can go opposite ways
    # the fifth part is called by the id of the thing that was tried (2026-11-30)
    assert names == ["level", "all recommendations", "graph", "state", "person_1"]
    assert all(set(r) >= {"name", "size", "direction"} for r in data["rows"])
    own = data["rows"][-1]
    assert [x["name"] for x in own["lines"]][0] == "at risk"
    assert own["lines"][0]["was"] == "at risk (proximity)" and own["lines"][0]["now"] == "not at risk"
    assert "average of the 5 parts" in data["foot"] and "eased" in data["foot"]
    # the picture replaces the text pop-up (they would cover each other);
    # the text stays on the element for a reader of the page source
    assert not cell.title and "person_1: 0.75 eased" in getattr(cell, "data-parts")
    # a second try's faded cell says so inside the picture
    faded = json.loads(getattr(ui_iv.mech_cell(row["person_1"], faded=True), "data-bars"))
    assert faded["note"] == ui_iv.ONE_TRY_TIP


def test_not_listed_after_is_said_in_the_picture():
    import json

    from agentic import ui_intervene as ui_iv
    b = _scene()
    a = _scene(man_listed=False, man_at_risk=False, man_arrows=False, man_rec=False)
    row = {r["object_id"]: r for r in declared4.compare(b, [(_one("person_1"), a)])["victims"]}
    data = json.loads(ui_iv.bars_of(row["person_1"]))
    assert data["rows"][-1]["note"] == "not listed in the after picture"


def test_parts_without_a_direction_keep_the_text_pop_up():
    from agentic import ui_intervene as ui_iv
    old = {"does": 0.5, "shift": 0.47, "parts": [{"name": "level", "signed": 0.1}, None,
                                                 {"name": "x", "signed": "big"}]}
    cell = ui_iv.mech_cell(old)
    assert cell.title == "level: +0.10" and not hasattr(cell, "data-bars")
    assert ui_iv.bars_of(old) == ""
    for bad in (None, "x", {}, {"parts": "zz"}, {"parts": [None, 3, {"name": "a"}]},
                {"parts": [{"name": "a", "signed": 0.1, "size": "big", "direction": 3}]},
                {"parts": [{"name": "itself", "signed": 0.1, "size": 0.1, "direction": "eased",
                            "lines": [None, "x", {"name": "q"}]}], "agree": "no", "shift": "s"}):
        assert isinstance(ui_iv.bars_of(bad), str)
        ui_iv.mech_cell(bad)
    assert ui_iv.part_label({"name": "itself"}) == "the tried object"
    assert ui_iv.part_label({"name": "itself", "target": "car_1"}) == "car_1"
    assert ui_iv.part_label(None) == ""


def test_the_page_has_the_bar_picture_script():
    from agentic import ui
    page = ui.app.index_string
    assert "parts-pop" in page and "data-bars" in page


# ---- the row's direction comes from ALL the parts (2026-11-25) ---------------
def _p(name, size, direction, **more):
    return parts4.part(name, size, direction, **more)


def test_the_direction_of_a_row_is_what_all_its_parts_say():
    """Sunny, 2026-11-25: one part's word (the danger level) beside a number
    made of all of them "will miscommunicate"."""
    # H, the house fire dealt with: the level eased a little, the
    # recommendations and the graph escalated a lot
    house = [_p("level", 0.10, "eased"), _p("recommendations", 0.87, "escalated"),
             _p("graph", 0.50, "escalated"), _p("state", 0.40, "eased"),
             _p("itself", 0.51, "eased", target="house_1")]
    got = parts4.agree(house)
    assert got["word"] == "mixed"                # 3 against 2 by count, the other way by size
    assert got["text"] == "mixed (3 eased, 2 escalated)"
    # most one way, by count and by size; a part that stood still is not counted
    car = [_p("level", 0.0, "eased"), _p("recommendations", 1.0, "eased"),
           _p("graph", 0.75, "escalated"), _p("state", 0.2, "eased"),
           _p("itself", 0.67, "eased", target="car_1")]
    got = parts4.agree(car)
    assert (got["word"], got["text"], got["moved"], got["of"]) == ("eased", "eased (3 of 4)", 4, 5)
    # all that moved went one way: the word alone
    assert parts4.agree([_p("level", 0.2, "eased"), _p("graph", 0.5, "eased"),
                         _p("state", 0.0, "eased")])["text"] == "eased"
    assert parts4.agree([_p("level", 0.2, "escalated")])["text"] == "escalated"
    # one moved with no up or down
    assert parts4.agree([_p("level", 0.2, "eased"), _p("graph", 0.5, "redirected")]
                        )["text"] == "eased (1 of 2)"
    # a tie by count is a split
    assert parts4.agree([_p("level", 0.2, "eased"), _p("graph", 0.5, "escalated")]
                        )["text"] == "mixed (1 eased, 1 escalated)"
    # nothing went up or down
    assert parts4.agree([_p("graph", 0.5, "redirected"), _p("state", 0.3, "changed")]
                        )["text"] == "redirected"
    assert parts4.agree([_p("level", 0.0, "eased")])["text"] == "unchanged"
    for bad in (None, "x", [], [None, 3, {"name": "a"}, {"direction": "banana", "size": 1}]):
        got = parts4.agree(bad)
        assert got["text"] == "" and got["word"] == "unchanged" and got["of"] == 0
    assert parts4.label({"name": "itself"}) == "the tried object" and parts4.label(3) == ""


def test_the_row_shows_that_sentence_and_an_older_record_keeps_its_own():
    from agentic import ui_intervene as ui_iv
    mixed = {"direction": "eases", "direction_by": "level", "type": "keeps",
             "agree": {"word": "mixed", "text": "mixed (1 eased, 1 escalated)"}}
    assert ui_iv.words_of(mixed) == "mixed (1 eased, 1 escalated) \u00b7 its recommendations kept"
    assert ui_iv.direction_colour(mixed) == "#b45309"
    cell = ui_iv.way_cell(mixed, {})
    assert cell.style["color"] == "#b45309" and "what ALL the parts" in cell.title
    # the bottom row of the recommendations table reads the same
    rd = {**mixed, "size": 0.47, "counts": {}, "parts": []}
    assert ui_iv.reading_cell(rd)[0].style["color"] == "#b45309"
    # no sentence (before 2026-11-25, or nonsense): the level's word, as before
    for ag in (None, "x", {}, {"text": ""}, {"text": 3}):
        old = {"direction": "eases", "direction_by": "level", "agree": ag}
        assert ui_iv.words_of(old) == "danger level eased"
        assert ui_iv.direction_colour(old) == "#16a34a"
    assert ui_iv.direction_colour(None) == "#64748b"


# ---- a followed recommendation that acted on two things ----------------------
def _two_officers(moved=False):
    objs = [{"object_id": "building_1", "label": "building", "state": "collapsed"},
            {"object_id": "officer_1", "label": "person", "state": "standing"},
            {"object_id": "officer_2", "label": "person", "state": "standing"}]
    edges = [] if moved else [
        {"source": "building_1", "effect": "may_harm", "target": "officer_1"},
        {"source": "building_1", "effect": "may_harm", "target": "officer_2"}]
    recs = [] if moved else [_rec(1, "Move officer_1 and officer_2 back from building_1.",
                                  "building_1", ["officer_1", "officer_2"], state="collapsed")]
    return {"detected_objects": objs, "threats": [{"object_id": "building_1"}],
            "at_risk": [] if moved else [{"object_id": "officer_1", "kind": "proximity"},
                                         {"object_id": "officer_2", "kind": "proximity"}],
            "graph_b": {"nodes": [], "edges": copy.deepcopy(edges)},
            "causal_graph": {"nodes": [], "edges": copy.deepcopy(edges)},
            "recommendations": recs, "disaster_level": 7}


def test_both_things_a_followed_recommendation_moved_count_as_tried():
    """E, 2026-11-25: 'move both officers back' is one try on two people."""
    from agentic import grounding4
    b, a = _two_officers(), _two_officers(moved=True)
    one = {**_one("officer_1"), "also": ["officer_2"],
           "follows": {"rank": 1, "action": "Move officer_1 and officer_2 back from building_1."}}
    tbl = grounding4.table(b, [(one, a)])
    col = tbl["columns"][0]
    assert col["follows"]["rank"] == 1 and col["also"] == ["officer_2"] and col["victim"] is True
    cell = tbl["rows"][0]["cells"][0]
    assert cell["named_removed"] is True and cell["state"] == grounding4.GONE
    # each of the two has its own row in the feature table, with that try's shift
    rows = {r["object_id"]: r for r in declared4.compare(b, [(one, a)])["victims"]}
    assert rows["officer_1"]["shift"] == rows["officer_2"]["shift"] is not None
    # without "also", only the picked one is the tried one
    rows = {r["object_id"]: r for r in declared4.compare(b, [(_one("officer_1"), a)])["victims"]}
    assert rows["officer_1"]["shift"] is not None and rows["officer_2"]["shift"] is None
    # nonsense in the record never breaks either table
    for also in ("officer_2", 3, None, [None, 4, "ghost_9", "officer_1"]):
        odd = {**_one("officer_1"), "also": also, "follows": "zz"}
        grounding4.table(b, [(odd, a)])
        declared4.compare(b, [(odd, a)])


def test_only_what_was_changed_gets_the_row_never_the_other_end_of_the_recommendation():
    """E, 2026-11-25 (Sunny: "intervention should be on a target variable...
    the feature table should only reflect that"). Recommendation #1 names
    building_1 as its hazard and moves the officers. The officers were
    changed; the building was not, and its row stays untried, whatever an
    older saved try says it was "for"."""
    b, a = _two_officers(), _two_officers(moved=True)
    one = {**_one("officer_1"), "also": ["officer_2"], "addresses": "building_1",
           "follows": {"rank": 1, "action": "Move officer_1 and officer_2 back from building_1."}}
    c = declared4.compare(b, [(one, a)])
    haz = {r["object_id"]: r for r in c["hazards"]}
    vic = {r["object_id"]: r for r in c["victims"]}
    assert haz["building_1"]["shift"] is None and haz["building_1"]["does"] is None
    assert vic["officer_1"]["shift"] == vic["officer_2"]["shift"] is not None


def test_a_cell_shows_how_those_it_protects_changed_as_a_bar_of_its_own():
    """Sunny, 2026-11-25, E #1: the person went from trapped (distress) to
    standing (proximity), and the cell of the recommendation that protects
    him showed "unchanged" everywhere. It is a bar of its own, with a
    direction. It is the person's change, so it is not counted in the cell."""
    from agentic import grounding4, ui_intervene as ui_iv
    import json
    b = _scene(man_state="trapped", man_kind="distress")
    a = _scene(man_state="standing", man_kind="proximity")
    tbl = grounding4.table(b, [(_one("person_1"), a)])
    by = {r["rank"]: r["cells"][0] for r in tbl["rows"]}
    names = [f["name"] for f in by[2]["fields"]]
    assert names[names.index("who it protects") + 1] == "target state"
    who = {f["name"]: f for f in by[2]["fields"]}["target state"]
    assert (who["size"], who["direction"]) == (1.0, "eased")
    assert who["before"] == "person_1 (trapped \u00b7 distress)"
    assert who["after"] == "person_1 (standing \u00b7 proximity)"
    assert who["counted"] is False and by[2]["impact"] == 0.0     # shown, not counted
    # the plain line keeps the names only
    assert {f["name"]: f for f in by[2]["fields"]}["who it protects"]["before"] == "person_1"
    # something that did not change: an empty bar, its state said
    house = {f["name"]: f for f in by[1]["fields"]}["target state"]
    assert (house["size"], house["direction"]) == (0.0, "unchanged")
    assert house["before"] == house["after"] == "house_1 (intact)"
    # the picture says which bars are not counted
    foot = json.loads(ui_iv.cell_bars("Evacuate.", by[2]))["foot"]
    assert foot.endswith("shown, not counted: action change, target state")
    # the directions
    f = grounding4._who_change
    worse = _scene(man_state="unconscious", man_kind="distress")
    assert f(["person_1"], _scene(), worse)["direction"] == "escalated"
    assert f(["person_1"], _scene(), _scene(man_at_risk=False))["direction"] == "eased"      # left the list
    assert f(["person_1"], _scene(man_at_risk=False), _scene())["direction"] == "escalated"  # entered it
    assert f(["person_1"], _scene(), _scene(man_kind="wobbly"))["direction"] == "changed"
    assert f(["person_1"], _scene(man_state="trapped"), _scene(man_kind="distress")
             )["direction"] == "changed"                         # state better, kind worse
    assert f(["person_1", "house_1"], b, a)["size"] == 0.5       # one of the two
    # a dropped recommendation has no such bar; nonsense never raises
    gone = grounding4.table(b, [(_one("person_1"), _scene(man_rec=False, man_arrows=False,
                                                           man_at_risk=False))])
    assert [x["name"] for x in gone["rows"][1]["cells"][0]["fields"]] == ["the recommendation"]
    assert grounding4._who_words(["person_1", "ghost_9", 3, None], b) == (
        "ghost_9, person_1 (trapped \u00b7 distress)")
    for bad in (None, "x", {}, {"detected_objects": "zz", "at_risk": 3}):
        assert grounding4._who_words(["person_1"], bad) == "person_1"
        assert grounding4._who_words(None, bad) == "nothing"
        for ids in (["person_1"], None, "x", [3, None]):
            got = f(ids, bad, bad)
            assert got["size"] == 0.0 and got["direction"] == "unchanged"


# ---- pairing: the closest pair first, each after-recommendation once ---------
def _pair_scene(recs, same=None):
    ids = {"building_1": "building", "rubble_1": "rubble", "person_1": "person",
           "officer_1": "person", "officer_2": "person", "road_1": "road"}
    return {"detected_objects": [{"object_id": i, "label": lab, "state": "s"} for i, lab in ids.items()],
            "threats": [{"object_id": "building_1"}, {"object_id": "rubble_1"}],
            "at_risk": [], "graph_b": None, "causal_graph": None, "recommendations": recs,
            "same_hazards": same or [], "disaster_level": 7}


def _paired(tbl):
    return {r["rank"]: ((r["cells"][0].get("after") or {}).get("rank"), r["cells"][0]["state"])
            for r in tbl["rows"]}


def test_an_after_recommendation_is_never_the_partner_of_two():
    """Sunny, 2026-11-25: "X - A, Y - A... we just don't do it if it already
    is used". E: "extricate the man" and "move the officers back" both read
    as kept in the one "retreat all three"."""
    from agentic import grounding4
    b = _pair_scene([_rec(1, "Extricate person_1.", "building_1", ["person_1"]),
                     _rec(2, "Move officer_1 and officer_2 back.", "building_1",
                          ["officer_1", "officer_2"])])
    a = _pair_scene([_rec(1, "Retreat person_1, officer_1 and officer_2.", "building_1",
                          ["person_1", "officer_1", "officer_2"])])
    tbl = grounding4.table(b, [({"target": "road_1", "kind": "removed"}, a)])
    got = _paired(tbl)
    # it goes to the closer one (2 of 3 protected in common, against 1 of 3)
    assert got[2] == (1, "changed") and got[1] == (None, "gone")
    assert tbl["columns"][0]["new"] == []
    # the same with the two in the other order: the closest wins, not the first in the list
    b2 = _pair_scene([_rec(1, "Move officer_1 and officer_2 back.", "building_1",
                           ["officer_1", "officer_2"]),
                      _rec(2, "Extricate person_1.", "building_1", ["person_1"])])
    got = _paired(grounding4.table(b2, [({"target": "road_1", "kind": "removed"}, a)]))
    assert got[1] == (1, "changed") and got[2] == (None, "gone")
    # never the same after-recommendation twice, whatever the scene
    for scene in (b, b2):
        cells = [r["cells"][0] for r in grounding4.table(scene, [({"target": "road_1"}, a)])["rows"]]
        ranks = [c["after"]["rank"] for c in cells if isinstance(c.get("after"), dict)]
        assert len(ranks) == len(set(ranks))


def test_the_closest_pair_is_given_out_first():
    from agentic import grounding4
    # #1 and #2 both about the building; the after list has them in the other order
    b = _pair_scene([_rec(1, "Extricate person_1.", "building_1", ["person_1"]),
                     _rec(2, "Move officer_1 back.", "building_1", ["officer_1"])])
    a = _pair_scene([_rec(1, "Move officer_1 back.", "building_1", ["officer_1"]),
                     _rec(2, "Extricate person_1.", "building_1", ["person_1"])])
    got = _paired(grounding4.table(b, [({"target": "road_1"}, a)]))
    assert got == {1: (2, "stays"), 2: (1, "stays")}
    # the same hazard and the same people twice: the one the MODEL ranked highest is its
    # counterpart (Sunny, 2026-12-07: "use the ranking to prioritize pairing"). Until then
    # the closer one by our own measure won (here #2, the same effect word)
    b = _pair_scene([_rec(1, "Extricate person_1.", "building_1", ["person_1"], effect="traps")])
    a = _pair_scene([_rec(1, "Watch person_1.", "building_1", ["person_1"], effect="may_harm"),
                     _rec(2, "Free person_1.", "building_1", ["person_1"], effect="traps")])
    assert _paired(grounding4.table(b, [({"target": "road_1"}, a)]))[1][0] == 1
    # ... but the very same action, word for word, is it, wherever it is ranked
    a = _pair_scene([_rec(1, "Watch person_1.", "building_1", ["person_1"], effect="traps"),
                     _rec(2, "Extricate person_1.", "building_1", ["person_1"], effect="traps")])
    assert _paired(grounding4.table(b, [({"target": "road_1"}, a)]))[1] == (2, "stays")
    # a rank that cannot be read goes last, and nothing breaks
    a = _pair_scene([{**_rec(1, "Watch person_1.", "building_1", ["person_1"]), "rank": "x"},
                     {**_rec(2, "Free person_1.", "building_1", ["person_1"]), "rank": None},
                     _rec(3, "Guard person_1.", "building_1", ["person_1"])])
    assert _paired(grounding4.table(b, [({"target": "road_1"}, a)]))[1][0] == 3
    # nothing in common but the hazard: still its counterpart (hazard first), re-aimed in full
    b = _pair_scene([_rec(1, "Extricate person_1.", "building_1", ["person_1"])])
    a = _pair_scene([_rec(1, "Close road_1.", "building_1", ["road_1"])])
    cell = grounding4.table(b, [({"target": "officer_1"}, a)])["rows"][0]["cells"][0]
    assert cell["state"] == "changed" and cell["target_shift"] == 1.0
    # ANOTHER HAZARD. Until 2026-12-02 it was never a counterpart. The same advice for the
    # same target, re-filed under another hazard, is this recommendation with another
    # reason written down (see the tests of re-filed advice below) ...
    a = _pair_scene([_rec(1, "Extricate person_1.", "rubble_1", ["person_1"])])
    t = grounding4.table(b, [({"target": "officer_1"}, a)])
    assert _paired(t)[1] == (1, "changed") and t["rows"][0]["cells"][0]["hazard_changed"] == "rubble_1"
    # ... but advice for ANOTHER target under another hazard still is not
    a = _pair_scene([_rec(1, "Extricate person_1.", "rubble_1", ["officer_1"])])
    assert _paired(grounding4.table(b, [({"target": "road_1"}, a)]))[1] == (None, "gone")


def test_the_very_same_hazard_is_closer_than_one_the_model_called_the_same():
    """E ui_3b05a27e: the model called building_1 and rubble_1 the same
    hazard. "Clear rubble_1" was paired with "shore up building_1" (it
    protects the same officers) while "cordon and clear rubble_1" was
    listed as new."""
    from agentic import grounding4
    same = [["building_1", "rubble_1"]]
    b = _pair_scene([_rec(1, "Clear rubble_1.", "rubble_1", ["officer_1", "officer_2"])], same)
    a = _pair_scene([_rec(1, "Shore up building_1.", "building_1", ["officer_1", "officer_2"]),
                     _rec(2, "Cordon and clear rubble_1.", "rubble_1", ["road_1"])], same)
    tbl = grounding4.table(b, [({"target": "person_1"}, a)])
    assert _paired(tbl)[1] == (2, "changed")
    assert [n["action"] for n in tbl["columns"][0]["new"]] == ["Shore up building_1."]
    # with no recommendation left about the rubble itself, its mate's is its counterpart
    a = _pair_scene([_rec(1, "Shore up building_1.", "building_1", ["officer_1", "officer_2"])], same)
    assert _paired(grounding4.table(b, [({"target": "person_1"}, a)]))[1] == (1, "stays")


def test_among_candidates_that_tie_the_action_by_meaning_only_breaks_what_is_left(monkeypatch):
    """The partner is picked on hazard and target. Among those that tie, the
    closest by the cell's own number; the action's meaning only when that
    ties too."""
    from agentic import grounding4
    b = _pair_scene([_rec(2, "Extricate person_1 from the window.", "building_1", ["person_1"])])
    a = _pair_scene([_rec(2, "Shield person_1.", "building_1", ["person_1"]),
                     _rec(2, "Pull person_1 out of the window.", "building_1", ["person_1"])])
    far = {"Shield person_1.": 0.8, "Pull person_1 out of the window.": 0.1}
    monkeypatch.setattr(grounding4, "action_shift", lambda x, y: far.get(y))
    tbl = grounding4.table(b, [({"target": "road_1"}, a)])
    assert tbl["rows"][0]["cells"][0]["after"]["action"] == "Pull person_1 out of the window."
    # a measure that breaks falls back to the kind of action, and never raises
    monkeypatch.setattr(grounding4, "action_shift", lambda x, y: 1 / 0)
    assert grounding4.table(b, [({"target": "road_1"}, a)])["rows"][0]["cells"][0]["state"] == "stays"
    for bad in (None, {}, {"recommendations": [None, 3, {"rank": "x"}, {"structured_reasoning": 4}]}):
        grounding4.table(b, [({"target": "road_1"}, bad)])
        grounding4.table(bad, [({"target": "road_1"}, b)])


def _soon(rec, how_soon, size):
    return {**rec, "structured_reasoning": {**rec["structured_reasoning"],
                                            "how_soon": how_soon, "size": size}}


def test_the_effect_and_the_action_do_not_pick_the_partner():
    """Sunny, 2026-11-30: "if we take the closer ones aren't we minimizing
    the after intervention effect? What if the action changed so much that
    the distance between two actions is maximum... same for effect words".
    The identity of a recommendation is its hazard and its targets. One that
    kept both and changed its effect word is still that one, changed: it is
    not passed over for a recommendation about OTHER targets that happens to
    keep the word."""
    from agentic import grounding4
    b = _pair_scene([_rec(1, "Extricate person_1.", "building_1", ["person_1"], effect="traps")])
    a = _pair_scene([_rec(1, "Close road_1.", "building_1", ["road_1"], effect="traps"),
                     _rec(2, "Watch person_1.", "building_1", ["person_1"], effect="may_harm")])
    cell = grounding4.table(b, [({"target": "officer_1"}, a)])["rows"][0]["cells"][0]
    assert cell["after"]["action"] == "Watch person_1." and cell["effect_changed"] is True
    assert "impact_max" not in cell                       # one candidate on identity: solid


def test_a_scene_that_did_not_change_reads_zero_whatever_the_order():
    """Why the FARTHEST candidate cannot be the reading: two recommendations
    about the same hazard and target, written again, must each pair with
    itself."""
    from agentic import grounding4
    one = _soon(_rec(1, "Evacuate person_1.", "building_1", ["person_1"]), "now", "large")
    two = _soon(_rec(2, "Shield person_1.", "building_1", ["person_1"]), "later", "small")
    b = _pair_scene([one, two])
    for after in ([one, two], [two, one]):
        tbl = grounding4.table(b, [({"target": "road_1"}, _pair_scene(after))])
        cells = [r["cells"][0] for r in tbl["rows"]]
        assert [c["impact"] for c in cells] == [0.0, 0.0]
        assert [c["after"]["action"] for c in cells] == ["Evacuate person_1.", "Shield person_1."]
        # ... and each says what the other pairing would have read: the ceiling
        assert all(c["pair_of"] == 2 and c["impact_max"] > 0.3 for c in cells)


def test_an_uncertain_pairing_shows_its_ceiling():
    from agentic import grounding4, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    import json
    before = _soon(_rec(1, "Extricate person_1.", "building_1", ["person_1"]), "now", "large")
    near = _soon(_rec(1, "Retreat person_1.", "building_1", ["person_1"]), "now", "large")
    far = _soon(_rec(2, "Shore up building_1.", "building_1", ["person_1"]), "later", "small")
    # (the try removed road_1, and the model saw that: it is gone from the edited run)
    edited = _pair_scene([far, near])
    edited["detected_objects"] = [o for o in edited["detected_objects"] if o["object_id"] != "road_1"]
    tbl = grounding4.table(_pair_scene([before]), [({"target": "road_1", "index": 1}, edited)])
    cell = tbl["rows"][0]["cells"][0]
    assert cell["after"]["action"] == "Retreat person_1." and cell["impact"] == 0.0   # the closest
    assert cell["pair_of"] == 2 and cell["pair_max_rank"] == 2
    assert cell["impact_max"] == pytest.approx(0.2 + 0.15 + 0.15, abs=0.002)        # soon, size, rank
    comp = ui_iv.table_component(tbl)
    assert _flat(_by_class(comp, "iv-pair-range")) == "up to 0.50"         # purple; why is on hover
    td = _by_class(comp, "iv-cell")[0]
    top = json.loads(getattr(td, "data-bars"))["top"]
    assert top[-1].startswith("uncertain pairing: 2 recommendations of the edited run fit equally")
    assert "(#2) the cell would read 0.50" in top[-1]
    # one candidate, or candidates that all read the same: nothing is said
    solid = grounding4.table(_pair_scene([before]), [({"target": "road_1"}, _pair_scene([near]))])
    assert "impact_max" not in solid["rows"][0]["cells"][0]
    twin = grounding4.table(_pair_scene([before]), [({"target": "road_1"}, _pair_scene(
        [near, {**near, "action": "Retreat person_1 now."}]))])
    assert "impact_max" not in twin["rows"][0]["cells"][0]
    assert _by_class(ui_iv.table_component(solid), "iv-pair-range") == []
    for bad in (None, "x", {}, {"impact_max": "big"}, {"impact_max": True}):
        assert ui_iv.uncertain_pair(bad) == []


def test_a_feature_row_shows_its_parts_as_small_blocks():
    """Sunny, 2026-11-30: the row said "mixed (3 eased, 2 escalated) · its
    recommendations redirected": one word for all the parts, then a phrase
    about the recommendations only. Now the word, and the parts as blocks:
    the colour is the direction, the height how much."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    row = {"object_id": "house_1", "direction": "eases", "type": "keeps", "counts": {"kept": 2},
           "parts": [_p("level", 0.10, "eased"), _p("recommendations", 0.87, "escalated"),
                     _p("graph", 0.50, "redirected"), _p("state", 0.0, "eased"),
                     _p("itself", 0.51, "eased", target="house_1")]}
    row["agree"] = parts4.agree(row["parts"])
    cell = ui_iv.way_cell(row, {})
    assert _flat(cell) == "mixed"                         # the word alone; no second phrase
    blocks = _by_class(cell, "iv-block")
    assert [getattr(b, "data-part") for b in blocks] == [
        "level", "all recommendations", "graph", "state", "house_1"]          # by its id
    assert [getattr(b, "data-direction") for b in blocks] == [
        "eased", "escalated", "redirected", "unchanged", "eased"]
    assert [b.style["background"] for b in blocks] == [
        "#16a34a", "#b91c1c", "#94a3b8", "#cbd5e1", "#16a34a"]
    heights = [int(b.style["height"][:-2]) for b in blocks]
    assert heights == [3, 23, 13, 2, 13]                  # how much; never thinner than 2px
    assert all(b.style["width"] == "12px" for b in blocks)
    assert blocks[1].title == "all recommendations: 0.87 escalated"
    # what was in the words is on hover
    assert "its recommendations kept" in cell.title and "2 kept" in cell.title
    assert "mixed (2 eased, 1 escalated)" in cell.title
    # a row with no direction on its parts (an older record) keeps the two words
    old = {"direction": "eases", "direction_by": "level", "type": "drops",
           "parts": [{"name": "level", "signed": 0.1}]}
    cell = ui_iv.way_cell(old, {})
    assert _flat(cell) == "danger level eased · its recommendations dropped"
    assert _by_class(cell, "iv-block") == []
    for bad in (None, "x", {}, {"parts": "zz"}, {"parts": [None, 3, {"name": "a", "signed": 0.1,
                                                                    "size": "big", "direction": 3}]}):
        assert ui_iv.part_blocks(bad) is None
        ui_iv.way_cell(bad, {})


# ---- which way a recommendation the try was about went ----------------------
def _rescued(after_soon="now", after_size="large", man_state="standing", man_kind="proximity",
             before_soon="now", before_size="large", kind="dealt with"):
    from agentic import grounding4
    b = _scene(man_state="trapped", man_kind="distress")
    b["recommendations"][1] = _soon(b["recommendations"][1], before_soon, before_size)
    a = _scene(man_state=man_state, man_kind=man_kind)
    a["recommendations"][1] = _soon(a["recommendations"][1], after_soon, after_size)
    tbl = grounding4.table(b, [({**_one("person_1", kind), "index": 1}, a)])
    return tbl, tbl["rows"][1]["cells"][0], tbl["rows"][1]


def test_grounded_in_action_and_grounded_in_urgency_are_judged_apart():
    """Sunny, 2026-11-30: "we want to say how much a rec is grounded...
    causally"; "I thought we use two... action and urgency". When the thing a
    recommendation names is made safer, it can respond in what it tells you
    to do and in how urgent it is. The state of its target is the CAUSE it
    is read against, not a vote (it was one for a few hours that day)."""
    from agentic import grounding4 as g
    # same action, same urgency, though the target eased: grounded in neither
    _t, cell, row = _rescued()
    assert cell["ground"] == {"action": False, "urgency": "not followed",
                              "action_by": "action change 0.00", "action_size": 0.0,
                              "action_similarity": 1.0, "urgency_size": 0.0,
                              "urgency_eased": 0.0, "urgency_escalated": 0.0,
                              "action_reading": "same", "action_grounded": False}
    assert cell["way"] == "" and "target state" not in " ".join(cell["why"])
    assert row["ground"]["phrase"] == "action: non-grounded \u00b7 urgency: non-grounded"
    assert row["ground"]["of"] == 1
    # later and smaller: grounded in urgency, not in action
    _t, cell, row = _rescued(after_soon="minutes", after_size="medium")
    assert cell["ground"]["urgency"] == "followed" and cell["ground"]["action"] is False
    assert (row["ground"]["action_level"], row["ground"]["urgency_level"]) == ("non-grounded", "grounded")
    # sooner: the wrong way; one each way: mixed
    assert _rescued(before_soon="minutes", after_soon="now")[1]["ground"]["urgency"] == "wrong way"
    assert _rescued(before_soon="minutes", after_soon="now", before_size="large",
                    after_size="medium")[1]["ground"]["urgency"] == "mixed"
    # a recommendation the try was NOT about has no such reading
    assert "ground" not in _rescued()[0]["rows"][0]["cells"][0]


def test_the_action_followed_when_it_was_dropped_or_tells_you_something_else(monkeypatch):
    from agentic import grounding4 as g
    rec = _soon(_rec(1, "Extricate person_1.", "building_1", ["person_1"]), "now", "large")
    aft = _soon(_rec(1, "Retreat person_1.", "building_1", ["person_1"]), "now", "large")
    # dropped: the end point of both
    assert g.ground_of(rec, {"state": g.GONE}) == {"action": True, "urgency": "followed",
                                                   "action_by": "dropped", "action_size": 1.0,
                                                   "action_similarity": 0.0, "urgency_size": 1.0,
                                                   "urgency_eased": 1.0,
                                                   "urgency_escalated": 0.0}
    # by meaning, at the line
    for apart, want in ((0.10, False), (0.32, False), (0.33, True), (0.80, True)):
        monkeypatch.setattr(g, "action_shift", lambda a, b, v=apart: v)
        got = g.ground_of(rec, {"state": g.STAYS, "after": aft})
        assert got["action"] is want and got["action_by"] == f"action change {apart:.2f}"
        assert got["action_size"] == apart
        assert got["action_similarity"] == pytest.approx(1 - apart, abs=0.001)
    # the meaning cannot be measured: the kind of action
    monkeypatch.setattr(g, "action_shift", lambda a, b: None)
    assert g.ground_of(rec, {"state": g.STAYS, "after": aft})["action_by"] == "kind of action"
    monkeypatch.setattr(g, "action_shift", lambda a, b: 1 / 0)
    assert isinstance(g.ground_of(rec, {"state": g.STAYS, "after": aft})["action"], bool)
    # not evidence, or nonsense: nothing, never an error
    for bad in (None, "x", {}, {"state": g.TARGET_REMOVED}, {"state": "zz"}):
        assert g.ground_of(rec, bad) == {}
    for bad in (None, "x", {"action": 5}, {"structured_reasoning": 3}):
        # a recommendation that says neither how soon nor how big cannot be compared
        assert g.ground_of(bad, {"state": g.STAYS, "after": bad})["urgency"] == "not measured"


def test_how_much_is_said_in_four_steps():
    """Sunny, 2026-11-30: "I think we need to use threshold. 1 out of three
    is minimally grounded... super grounded, grounded, minimally grounded,
    non-grounded", and the same for spurious."""
    from agentic import grounding4 as g
    assert [g.level(k, 3) for k in (0, 1, 2, 3)] == [
        "non-grounded", "minimally grounded", "grounded", "super grounded"]
    assert [g.level(k, 4) for k in (0, 1, 2, 3, 4)] == [
        "non-grounded", "minimally grounded", "grounded", "grounded", "super grounded"]
    # "super" needs at least 3 observations: all of 1 or of 2 is "grounded"
    assert g.level(1, 1) == "grounded" and g.level(2, 2) == "grounded" and g.level(1, 2) == "grounded"
    assert [g.level(k, 3, "spurious") for k in (0, 1, 2, 3)] == [
        "non-spurious", "minimally spurious", "spurious", "super spurious"]
    assert [g.level_rank(w) for w in ("non-grounded", "minimally spurious", "grounded",
                                      "super spurious", "banana", None)] == [0, 1, 2, 3, -1, -1]
    for bad in ((None, 3), ("1", 3), (1, 0), (1, -2), (True, 3), (1, None)):
        assert g.level(*bad) == ""
    assert g.level(9, 3) == "super grounded" and g.level(-4, 3) == "non-grounded"

    def cell(action, urgency):
        return {"ground": {"action": action, "urgency": urgency}}
    three = g.ground_summary([cell(True, "followed"), cell(True, "wrong way"), cell(False, "mixed")])
    assert (three["of"], three["action"], three["urgency"], three["wrong"], three["mixed"]) == (3, 2, 1, 1, 1)
    assert (three["action_level"], three["urgency_level"]) == ("grounded", "minimally grounded")
    assert three["phrase"] == "action: grounded \u00b7 urgency: minimally grounded"
    all3 = g.ground_summary([cell(True, "followed")] * 3)
    assert all3["action_level"] == all3["urgency_level"] == "super grounded"
    for bad in (None, "x", [], [None, 3, {}, {"ground": "zz"}, {"ground": {}}]):
        got = g.ground_summary(bad)
        assert got["of"] == 0 and got["phrase"] == "" and got["action_level"] == ""
    assert g.ground_phrase(1, 0) == "grounded in action, not in urgency"     # a single cell's words


def test_a_row_and_a_column_say_it_with_the_counts():
    """The row: one recommendation over the tries about it. The column: one
    feature over the recommendations that name it, and how many of the
    OTHERS moved (they should have stayed)."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    tbl, cell, row = _rescued(after_soon="minutes", after_size="medium")
    col = tbl["columns"][0]
    assert col["ground"]["phrase"] == "action: non-grounded \u00b7 urgency: grounded"
    assert col["ground"]["of"] == 1
    assert (col["others"]["of"], col["others"]["moved"]) == (1, 0)
    comp = ui_iv.table_component(tbl)
    reading = _by_class(_by_class(comp, "iv-row")[1], "iv-verdict")[0]
    # as bars since 2026-12-01: how much, named against unlinked; the levels on the element
    assert _flat(reading) == ("about it: action non-grounded \u00b7 urgency grounded "
                              "unrelated: no try yet linked: no try yet "
                              "action about it no change unrelated no try yet linked no try yet "
                              "urgency about it eased 0.50 unrelated no try yet linked no try yet "
                              "#1 person_1 grounded")
    # the words are back on the cell, each in the colour of its step (2026-12-01:
    # "I don't see any labeling text... about the rec itself")
    levels = _by_class(reading, "iv-ground-level")
    assert [getattr(x, "data-level") for x in levels] == ["non-grounded", "grounded"]
    assert [x.style["color"] for x in levels] == ["#b91c1c", "#16a34a"]
    assert "urgency: 1 of 1" in levels[1].title
    assert getattr(_by_class(reading, "iv-causal")[0], "data-levels") == (
        "action: non-grounded \u00b7 0 of 1 | urgency: grounded \u00b7 1 of 1")
    # the row of a recommendation no try was about says so, and how it held in the other try
    other = _by_class(_by_class(comp, "iv-row")[0], "iv-verdict")[0]
    assert _flat(other) == (
        "about it: no try yet unrelated: not spuriously driven linked: no try yet "
        "action about it no try yet unrelated no change linked no try yet "
        "urgency about it no try yet unrelated not measured linked no try yet "
        "#1 person_1 independent")
    (spur,) = _by_class(other, "iv-spurious-level")
    assert getattr(spur, "data-level") == "non-spurious" and spur.style["color"] == "#16a34a"
    assert "moved in 0 of 1 unrelated tries" in spur.title
    # the cell says it too, and the column has its own row at the bottom
    # every try cell with a reading has its two small bars, also one that stayed
    # (Sunny, 2026-12-01: "show the bars in those try cells too even it stayed")
    quiet, mini = _by_class(comp, "iv-cell-ground")
    # (that recommendation says neither how soon nor how big: its urgency is not measured)
    assert getattr(quiet, "data-about") == "no" and _flat(quiet) == "action no change urgency not measured"
    # only the middle line in the action bar: nothing moved
    assert len(_by_class(quiet, "iv-mini-action")[0].children[1].children) == 1
    assert [getattr(x, "data-word") for x in _by_class(quiet, "iv-mini-word")] == [
        "no change", "not measured"]
    # two small bars, each with what happened and its number beside it (2026-12-02)
    assert _flat(mini) == "action no change urgency eased 0.50"
    assert getattr(mini, "data-phrase") == "grounded in urgency, not in action"
    assert mini.title == "grounded in urgency, not in action"
    bottom = _by_class(comp, "iv-grounded")[0]
    # the column is about ONE FEATURE across the recommendations, in its own terms
    # (2026-12-01): the change only, and each recommendation with a plain word
    assert ("action recs that name it no change recs that do not no change "
            "urgency recs that name it eased 0.50 recs that do not not measured "
            "name it: #2 eased do not: #1 unmoved") in _flat(bottom)
    assert not _by_class(bottom, "iv-levels")                    # no 'action grounded', no 'spurious'
    assert col["others"]["word"] == "non-spurious"               # (still computed, for the tile)
    # the wrong way is said
    tbl, _c, _r = _rescued(before_soon="minutes", after_soon="now")
    comp = ui_iv.table_component(tbl)
    assert "it became more urgent" in _by_class(comp, "iv-cell-ground")[1].title
    assert getattr(_by_class(comp, "iv-cell-ground")[1], "data-urgency") == "wrong way"
    # in the summary, more urgent is its own red part, to the right of the centre
    (red,) = _by_class(_by_class(comp, "iv-grounded")[0], "iv-sum-escalated")
    assert _flat(red) == "escalated 0.25" and red.style["color"] == "#b91c1c"
    assert not _by_class(_by_class(comp, "iv-grounded")[0], "iv-sum-eased")
    for bad in (None, "x", {}, {"phrase": ""}, {"phrase": 3}, {"phrase": "not grounded", "of": "n"},
                {"of": 0}, {"of": True}):
        assert ui_iv.ground_block(bad) == [] and ui_iv.ground_counts(bad) in ("", )
    # a row with counts and no level words (an older record) still gets them
    assert _flat(ui_iv.ground_block({"of": 3, "action": 3, "urgency": 1})) == (
        "action: super grounded \u00b7 3 of 3 urgency: minimally grounded \u00b7 1 of 3")
    for bad in (None, "x", {}, {"phrase": 3}):
        assert isinstance(ui_iv.cell_ground({"ground": bad}), list)


def test_a_dealt_with_person_is_not_called_removed():
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    tbl, cell, _row = _rescued(man_state="trapped", man_kind="distress")     # kept as it was
    assert cell["tried"] == ["person_1"] and ui_iv.still_words(cell) == "still protects person_1"
    import json
    # (a person whose state did not change at all is a try the model did not see, drawn as
    #  one red block since 2026-12-03; the hover is read on one the model did see)
    tbl, cell, _row = _rescued()
    top = json.loads(getattr(_by_class(ui_iv.table_component(tbl), "iv-cell")[1], "data-bars"))["top"]
    assert "still protects person_1" in top and "still names what was removed" not in top
    # a REMOVED victim that is still named keeps the older sentence
    assert ui_iv.still_words({"dealt": False, "tried": ["man_1"]}) == "still names what was removed"
    assert ui_iv.still_words({"dealt": True}) == "still protects who was dealt with"
    for bad in (None, "x", {}, {"dealt": True, "tried": "zz"}, {"dealt": True, "tried": [3, None]}):
        assert isinstance(ui_iv.still_words(bad), str)


def test_a_cell_the_try_was_about_shows_two_small_bars_and_little_text():
    """Sunny, 2026-11-30: "too much text... make it tighter... and show bar
    or column graph for action and urgency"."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    def bars(ground):
        mini = ui_iv.cell_ground({"ground": ground})[0]
        act = _by_class(mini, "iv-mini-action")[0].children[1].children
        urg = _by_class(mini, "iv-mini-urgency")[0].children[1].children
        return mini, act, urg
    # the action bar is ACTION CHANGE (2026-11-30): long = it changed a lot, like
    # every other bar. Another action, and sooner: green, urgency red to the left
    # BOTH bars are drawn as in the summary cells (2026-12-01): from the centre, eased
    # to the LEFT in green, escalated to the RIGHT in red. [0] is the middle line.
    # Another action with no direction read: grey around the centre. Sooner: red, right.
    mini, act, urg = bars({"action": True, "urgency": "wrong way", "action_by": "action change 0.40",
                           "action_size": 0.4, "action_similarity": 0.6, "urgency_size": -0.25,
                           "urgency_eased": 0.0, "urgency_escalated": 0.25})
    assert act[1].style["background"] == "#94a3b8"
    assert (act[1].style["left"], act[1].style["width"]) == ("30%", "40%")
    assert "action change 0.40: another action" in _by_class(mini, "iv-mini-action")[0].title
    assert "0.33 or more counts as another action" in _by_class(mini, "iv-mini-action")[0].title
    assert "changed, no direction read" in _by_class(mini, "iv-mini-action")[0].title
    assert urg[1].style["background"] == "#b91c1c"
    assert (urg[1].style["left"], urg[1].style["width"]) == ("50%", "12%")
    assert "it became more urgent" in mini.title
    # later and smaller: green, to the LEFT of the centre
    _m, act, urg = bars({"action": False, "urgency": "followed", "action_size": 0.2,
                         "action_similarity": 0.8, "urgency_size": 0.5,
                         "urgency_eased": 0.5, "urgency_escalated": 0.0})
    assert act[1].style["background"] == "#94a3b8" and act[1].style["width"] == "20%"
    assert (urg[1].style["right"], urg[1].style["width"]) == ("50%", "25%")
    assert urg[1].style["background"] == "#16a34a"
    # nothing moved: two empty bars (only the middle line)
    _m, act, urg = bars({"action": False, "urgency": "not followed"})
    assert len(urg) == 1 and len(act) == 1
    # one each way: BOTH parts are drawn, never netted (it was one amber mark)
    _m, _a, urg = bars({"action": False, "urgency": "mixed", "urgency_size": 0.0,
                        "urgency_eased": 0.25, "urgency_escalated": 0.25})
    assert [x.style["background"] for x in urg[1:]] == ["#16a34a", "#b91c1c"]
    # an older reading, with the net amount only, is still drawn on the right side
    _m, _a, urg = bars({"action": False, "urgency": "followed", "urgency_size": 0.5})
    assert (urg[1].style["right"], urg[1].style["background"]) == ("50%", "#16a34a")
    # the action's direction, from the judge: eased left in green, escalated right in red
    def way_bar(way, state="changed"):
        cell = {"state": state, "ground": {"action": True, "urgency": "not followed",
                                           "action_size": 0.6},
                "action_way": {"direction": way, "by": "judge"}}
        (m,) = ui_iv.cell_ground(cell)
        return m, _by_class(m, "iv-mini-action")[0].children[1].children[1]
    m, bar = way_bar("eased")
    assert (bar.style["right"], bar.style["width"], bar.style["background"]) == ("50%", "30%", "#16a34a")
    assert getattr(m, "data-action-way") == "eased"
    m, bar = way_bar("escalated")
    assert (bar.style["left"], bar.style["width"], bar.style["background"]) == ("50%", "30%", "#b91c1c")
    # a try that was ABOUT the recommendation is marked on its left edge; one that was not, is not
    assert m.style["borderLeft"] == "2px solid #475569"
    (other,) = ui_iv.cell_ground({"response": {"action": True, "urgency": "wrong way",
                                               "action_size": 0.5, "urgency_escalated": 0.25}})
    assert "borderLeft" not in other.style and getattr(other, "data-about") == "no"
    # and no amber anywhere: colour says the direction, in every cell
    assert "#b45309" not in str(other) and "#b45309" not in str(m)
    # the cell itself: the word, the two bars, nothing more
    tbl, _c, _r = _rescued(before_soon="minutes", after_soon="now")
    text = _flat(_by_class(ui_iv.table_component(tbl), "iv-cell")[1])
    assert text == "0.10 kept, escalated person_1 trapped → standing action no change urgency escalated 0.25"
    for bad in (None, "x", {}, {"ground": None}, {"ground": {}}, {"ground": "zz"}):
        assert ui_iv.cell_ground(bad) == []
    ui_iv.cell_ground({"ground": {"action": "x", "urgency": 3, "action_size": "big",
                                  "urgency_size": None}})


def test_the_summary_says_how_the_others_changed():
    """Sunny, 2026-11-30: "others: 2 of 2 moved" and "1 the wrong way" were
    vague about what the other recommendations did."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    def other(state="changed", impact=0.3, action=False, urgency="not followed", shift=0.0):
        return {"state": state, "impact": impact, "named_removed": False, "target_shift": shift,
                "response": {"action": action, "urgency": urgency}}
    o = g.others_moved([other(action=True), other(urgency="wrong way"), other(urgency="followed"),
                        other(state="gone", impact=1.0), other(shift=0.5),
                        other(state="stays", impact=0.0),
                        {"state": "changed", "impact": 0.5, "named_removed": True}, None, "x"])
    assert (o["of"], o["moved"]) == (6, 5)
    # a change of rank alone, or of the effect word alone, is NOT a move (2026-11-30):
    # the cell's number is above zero, and it stayed
    assert g.others_moved([other(impact=0.09), other(impact=0.175)])["moved"] == 0
    assert o["how"] == {"dropped": 1, "another action": 1, "more urgent": 1, "less urgent": 1,
                        "other fields": 1}
    assert ui_iv.others_words(o) == ("not about it: 5 of 6 changed (1 dropped, 1 another action, "
                                     "1 more urgent, 1 less urgent, 1 re-aimed only)")
    # one recommendation can count under two
    both = g.others_moved([other(action=True, urgency="wrong way")])
    assert both["moved"] == 1 and both["how"]["another action"] == both["how"]["more urgent"] == 1
    assert ui_iv.others_words(g.others_moved([other(state="stays", impact=0.0)])) == (
        "not about it: 1 of 1 stayed")
    for bad in (None, "x", {}, {"of": 0, "moved": 0}, {"of": "n"}, {"of": 2, "moved": 1, "how": "zz"}):
        assert isinstance(ui_iv.others_words(bad), str)
    assert g.others_moved(None) == {"of": 0, "moved": 0, "how": {
        "dropped": 0, "another action": 0, "more urgent": 0, "less urgent": 0, "other fields": 0}}
    # and "the wrong way" is said as what it is
    assert ui_iv.ground_counts({"of": 2, "action": 2, "urgency": 0, "wrong": 1}) == (
        "action 2 of 2 \u00b7 urgency 0 of 2 (1 more urgent)")
    assert ui_iv.ground_counts({"of": 2, "action": 2, "urgency": 2}) == (
        "action 2 of 2 \u00b7 urgency 2 of 2")


def test_a_row_says_stable_or_spurious_over_the_tries_not_about_it():
    """Sunny, 2026-11-30: "shouldn't we say spurious or something? Since it
    moved even though they were not about them"; "it should accumulate as we
    do more intervention". The other half of groundedness: a recommendation
    should stay as it was when something it does not name is changed."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    def other(impact=0.3, state="changed", action=False, urgency="wrong way"):
        return {"state": state, "impact": impact, "named_removed": False,
                "response": {"action": action, "urgency": urgency}}
    stay = other(impact=0.0, state="stays", urgency="not followed")
    # it accumulates: the word follows the count, from the first try on
    assert g.stability([other()])["word"] == "spurious"                  # moved in 1 of 1
    assert g.stability([other(), stay])["word"] == "spurious"            # 1 of 2: half
    assert g.stability([other(), other(), stay])["word"] == "spurious"   # 2 of 3
    assert g.stability([stay, stay, other()])["word"] == "minimally spurious"   # 1 of 3
    assert g.stability([stay, stay])["word"] == "non-spurious"           # 0 of 2
    assert g.stability([other(), other(), other()])["word"] == "super spurious"   # 3 of 3
    assert g.stability([other(), other()])["word"] == "spurious"         # all, of 2 only: not "super"
    st = g.stability([other(), other(state="gone", impact=1.0), stay])
    assert (st["of"], st["moved"], st["how"]["dropped"], st["how"]["more urgent"]) == (3, 2, 1, 1)
    # a try ABOUT it is not counted here; no such try: no word
    about = {"state": "changed", "impact": 0.5, "named_removed": True}
    assert g.stability([about]) == {**g.others_moved([about]), "word": ""}
    assert g.stability(None)["word"] == "" and g.stability(["x", None])["word"] == ""
    # on the screen: two lines, each with its count
    td = ui_iv.reading_td({"verdict": "untested", "ground": g.ground_summary([]),
                           "stability": g.stability([other(), other(), stay])})
    assert _flat(td) == "no try about it yet spuriously driven \u00b7 moved in 2 of 3 other tries"
    line = _by_class(td, "iv-stability")[0]
    assert getattr(line, "data-word") == "spurious" and "2 more urgent" in line.title
    assert line.children[0].style["color"] == "#b91c1c"
    both = ui_iv.reading_td({"verdict": "grounded", "stability": g.stability([stay]),
                             "ground": g.ground_summary([{"ground": {"action": True,
                                                                     "urgency": "followed"}}])})
    assert _flat(both) == ("action: grounded \u00b7 1 of 1 urgency: grounded \u00b7 1 of 1 "
                           "not spuriously driven \u00b7 moved in 0 of 1 other try")
    assert _by_class(both, "iv-stability")[0].children[0].style["color"] == "#16a34a"
    # only tries about it so far: one line
    assert _flat(ui_iv.reading_td({"ground": g.ground_summary([{"ground": {
        "action": True, "urgency": "followed"}}]), "stability": g.stability([])})) == (
        "action: grounded \u00b7 1 of 1 urgency: grounded \u00b7 1 of 1")
    for bad in (None, "x", {}, {"stability": "zz"}, {"stability": {"word": "spurious", "of": "n"}},
                {"stability": {"word": "banana", "of": 1, "moved": 1}}):
        assert _by_class(ui_iv.reading_td(bad), "iv-stability") == []


def test_a_cell_the_try_was_not_about_says_stayed_or_moved():
    """Sunny's screenshot, 2026-11-30: a cell read "unaffected" beside a 0.17
    bar while its row read "spurious · moved in 1 of 1". The cell's word now
    says exactly what the row counts."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    def cell(action=False, urgency="not followed", shift=0.0, impact=0.2, state="changed", spill=""):
        return {"spill": spill or "unaffected", "impact": impact, "state": state,
                "named_removed": False, "target_shift": shift,
                "response": {"action": action, "urgency": urgency}}
    assert ui_iv.other_word(cell(impact=0.0, state="stays")) == "stayed"
    assert ui_iv.other_word(cell(action=True)) == "moved"            # it tells you something else
    assert ui_iv.other_word(cell(urgency="wrong way")) == "moved"    # sooner or bigger
    assert ui_iv.other_word(cell(urgency="followed")) == "moved"     # later or smaller
    assert ui_iv.other_word(cell(shift=0.33)) == "moved"             # it protects other things
    # its rank slid, or "threatens" became "may harm": the number is not zero, and it stayed
    assert ui_iv.other_word(cell(impact=0.09)) == "stayed"
    assert ui_iv.other_word(cell(impact=0.175)) == "stayed"
    long = "dropped, though its hazard and victim are still there"
    assert ui_iv.other_word(cell(state="gone", impact=1.0, spill=long)) == long
    for bad in (None, "x", {}, {"impact": "big"}, {"impact": True}, {"response": "zz"}):
        assert ui_iv.other_word(bad) == "stayed" and g.cell_moved(bad) is False
    # and the row's count is the count of the cells that say "moved" or "dropped"
    cells = [cell(action=True), cell(impact=0.09), cell(state="gone", impact=1.0, spill=long)]
    said = [ui_iv.other_word(c) for c in cells]
    assert g.stability(cells)["moved"] == sum(1 for w in said if w != "stayed") == 2


# ---- a feature tried more than once: one row, the other tries closed under it --
def _tried(kind, soon="now", follows=None, signals=None):
    one = {**_one("person_1", kind), "index": len(_tried.seen) + 1}
    _tried.seen.append(1)
    if follows:
        one["follows"] = {"rank": follows, "action": "Evacuate person_1 away from car_1"}
    if signals:
        one["signals"] = {**SIGNALS, **signals}
    a = _scene(man_at_risk=False, man_arrows=False, man_rec=False) if kind == "removed" else _scene()
    if kind != "removed":
        a["recommendations"][1] = _soon(a["recommendations"][1], soon, "large")
    return one, a


_tried.seen = []


def test_a_feature_tried_several_ways_keeps_every_try_and_shows_the_realistic_one_first():
    """Sunny, 2026-11-30: "in feature table we only have one row per
    feature... but we try multiple types"; "build collapsed rows... realistic
    one first". The largest change is nearly always "removed"."""
    _tried.seen.clear()
    b = _scene()
    b["recommendations"][1] = _soon(b["recommendations"][1], "now", "large")
    removed = _tried("removed", signals={"hazard_shift": 0.9, "recommendation_shift": 0.9})
    dealt = _tried("dealt with", soon="minutes")
    by_rec = _tried("dealt with", soon="later", follows=2)
    rows = {r["object_id"]: r for r in declared4.compare(b, [removed, dealt, by_rec])["victims"]}
    row = rows["person_1"]
    labels = [t["label"] for t in row["tries"]]
    assert sorted(labels) == ["by recommendation #2", "dealt with", "removed"]
    assert labels[-1] == "removed"                        # the realistic ones first
    assert row["try_label"] == labels[0] != "removed"
    # among the realistic ones, the larger change is the one shown
    shifts = [t["shift"] for t in row["tries"]]
    assert shifts[0] >= shifts[1] and row["shift"] == shifts[0]
    assert shifts[-1] > shifts[0]                         # ... though "removed" changed it most
    assert [t["index"] for t in row["tries"]] and all(t["direct"] for t in row["tries"])
    # only "removed" tries: the largest of them
    only = {r["object_id"]: r for r in declared4.compare(b, [removed])["victims"]}["person_1"]
    assert [t["label"] for t in only["tries"]] == ["removed"] and only["try_label"] == "removed"
    # not tried: no tries
    assert {r["object_id"]: r for r in declared4.compare(b, [])["victims"]}["person_1"]["tries"] == []
    assert declared4.try_label(None) == "removed" and declared4.try_label({"kind": "dealt with"}) == "dealt with"
    assert declared4.try_label({"kind": "dealt with", "follows": {"rank": True}}) == "dealt with"
    assert declared4.try_label({"kind": "removed", "follows": {"rank": 2}}) == "removed"


def test_the_other_tries_are_rows_under_the_feature_on_a_rail():
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    _tried.seen.clear()
    b = _scene()
    tries = [_tried("removed", signals={"hazard_shift": 0.9}), _tried("dealt with", soon="minutes")]
    c = declared4.compare(b, tries)
    card = ui_iv.card_component(c, {})
    # the feature's own line says which try it is, the way the rows under it say theirs;
    # the toggle only says how many more there are (2026-11-30: "it says which one is
    # shown... but below it lists the type of mods done" read as two kinds of line)
    (line,) = _by_class(card, "iv-try-line")
    # more than one try: the line only says how many; every try is a row
    # under it, the one the feature's own row shows included and marked
    # (Sunny, 2026-12-04: "it says two tries then I open it and there's one try")
    assert _by_class(line, "iv-try-shown") == []
    (toggle,) = _by_class(card, "iv-tries-toggle")
    assert _flat(toggle) == "▾ 2 tries"             # how many in all; the arrow folds them
    first, sub = _by_class(card, "iv-try-row")
    assert _flat(_by_class(first, "iv-try-name")) == "#2 dealt with · shown above"
    assert all(c.style["borderBottom"] == "none" for c in first.children)
    # OPEN, on a rail, and no line between the feature and its tries (Sunny,
    # 2026-12-03: "multiple tries for one feature... we can see they are together")
    assert getattr(sub, "style", None) is None
    (rail,) = _by_class(sub, "iv-try-rail")
    assert rail.style["borderLeft"].startswith("2px solid")
    grouped = [r for r in _by_class(card, "iv-victim") if _flat(r).startswith("person_1")][0]
    assert "has-tries" in grouped.className and "tries-open" in grouped.className
    assert all(c.style["borderBottom"] == "none" for c in grouped.children)
    assert all(c.style["borderBottom"] != "none" for c in sub.children)   # the divider is under the group
    assert getattr(sub, "data-of") == "person_1"
    assert _flat(_by_class(sub, "iv-try-name")) == "#1 removed"
    assert _by_class(sub, "iv-block")                     # its own summary blocks
    assert getattr(_by_class(sub, "iv-try-mech")[0], "data-bars")           # and its parts on hover
    # the sub-row has as many cells as the main row, with and without ground truth
    main = [r for r in _by_class(card, "iv-victim") if _flat(r).startswith("person_1")][0]
    assert len(sub.children) == len(main.children)
    # one try, or none: no toggle and no extra rows
    # tried once: its line says which try, with no toggle and no extra rows
    one = ui_iv.card_component(declared4.compare(b, tries[:1]), {})
    assert _flat(_by_class(one, "iv-try-shown")) == "#1 removed"
    assert _by_class(one, "iv-tries-toggle") == [] and _by_class(one, "iv-try-row") == []
    assert _by_class(ui_iv.card_component(declared4.compare(b, []), {}), "iv-try-line") == []
    for bad in (None, "x", {}, {"tries": "zz"}, {"tries": [None, 3]}, {"tries": [{}, {"shift": "big"}]}):
        assert isinstance(ui_iv.tries_toggle(bad), list) and isinstance(ui_iv.try_rows(bad, {}), list)
    assert ui_iv._try_name({"label": "removed", "index": 3, "with": "fire_1"}) == "#3 removed (with fire_1)"
    assert ui_iv._try_name(None) == "try"
    # the page has the script that opens them
    from agentic import ui
    assert "iv-tries-toggle" in ui.app.index_string and "iv-try-row" in ui.app.index_string


def test_the_column_and_the_row_say_the_others_the_same_way():
    """Sunny, 2026-11-30: "row summary across columns has that correct for
    other try. But column summary across rows, the other try is not same"."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    def other(moved):
        return {"state": "changed" if moved else "stays", "impact": 0.3 if moved else 0.0,
                "named_removed": False, "target_shift": 0.0,
                "response": {"action": False, "urgency": "wrong way" if moved else "not followed"}}
    st = g.stability([other(True), other(True), other(False)])
    row = _flat(ui_iv.stability_block(st))
    col = _flat(ui_iv.stability_block(st, "other recommendation", "other recommendations", "iv-others", driven=False))
    assert row == "spuriously driven \u00b7 moved in 2 of 3 other tries"
    assert col == "spurious \u00b7 moved in 2 of 3 other recommendations"
    one = g.stability([other(False)])
    assert _flat(ui_iv.stability_block(one, "other recommendation", "other recommendations",
                                       driven=False)) == (
        "non-spurious \u00b7 moved in 0 of 1 other recommendation")
    # how they moved is on hover in both
    assert "2 more urgent" in ui_iv.stability_block(st, cls="iv-others")[0].title


# ---- what moved a recommendation, and was it its cause (2026-12-01) ---------
def test_a_changed_thing_is_named_linked_or_unlinked_to_a_recommendation():
    """Sunny, 2026-12-01: "we consider the quad, to check whether something
    was named, right?" Named = in the quad. Linked = not in it, but the
    model's own graph has an arrow BETWEEN the changed thing and the
    recommendation's HAZARD, either way (building -> rubble, for "clear the
    rubble"). Unlinked = neither. An arrow to what it protects does not
    count (Sunny, 2026-12-03)."""
    from agentic import grounding4 as g
    edges = [("building_1", "increases_risk_to", "rubble_1"),
             ("rubble_1", "may_harm", "officer_1")]
    quad = {"rubble_1"}                       # the recommendation's hazard
    assert g.link_of(True, quad, {"rubble_1"}, edges) == "named"
    assert g.link_of(False, quad, {"building_1"}, edges) == "linked"
    assert g.link_of(False, quad, {"person_1"}, edges) == "unlinked"
    # the arrow may run either way: the rec's hazard feeds the changed thing
    assert g.link_of(False, {"building_1"}, {"rubble_1"}, edges, {"rubble_1"}) == "linked"
    assert g.link_of(False, {"building_1"}, {"rubble_1"}, edges) == "unlinked"   # not a hazard
    # another hazard that threatens the same victim is NOT linked (C: the
    # spill and the smoke both threaten the driver)
    c = [("spill_1", "may_harm", "person_1"), ("smoke_1", "may_harm", "person_1"),
         ("fire_1", "produces", "smoke_1"), ("tanker_1", "feeds", "spill_1")]
    assert g.link_of(False, {"smoke_1"}, {"spill_1"}, c) == "unlinked"
    assert g.link_of(False, {"smoke_1"}, {"fire_1"}, c) == "linked"
    hz = {"spill_1", "smoke_1", "fire_1", "tanker_1"}
    assert g.link_of(False, {"tanker_1"}, {"spill_1"}, c, hz) == "linked"
    # a try that moved a victim is not linked to advice on a hazard by that
    # hazard's arrow to the victim (A: the house threatens the dog)
    assert g.link_of(False, {"smoke_1"}, {"person_1"}, c, hz) == "unlinked"
    for bad in (None, "x", 3, [None, 4], {"a": 1}):
        assert g.link_of(False, {"tanker_1"}, {"spill_1"}, c, bad) in ("linked", "unlinked")
    # malformed: never raises, never invents a link
    for bad in (None, "x", [None], [("a",)], [("building_1", "x", "rubble_1", "y")], 3, [3]):
        assert g.link_of(False, quad, {"building_1"}, bad) == "unlinked"
    assert g.link_of(False, None, None, edges) == "unlinked"
    assert g.link_of(False, 3, 4, edges) == "unlinked"


def test_one_word_for_a_cell_from_its_link_and_whether_it_moved():
    """"Is it something not named but made the rec move? ... We also have
    masquerade" (Sunny, 2026-12-01). Named and moved = grounded; named and
    did not = masquerade; linked and moved = indirect; unlinked and moved =
    spurious; not named and did not move = independent."""
    from agentic import grounding4 as g
    moved = {"action": True, "urgency": "not followed"}
    still = {"action": False, "urgency": "not followed"}

    def cell(link, reading, about=None, **more):
        about = link == "named" if about is None else about
        return {"state": g.CHANGED, "link": link, "named_removed": about,
                ("ground" if about else "response"): reading, **more}
    assert g.causal_label(cell("named", moved)) == "grounded"
    assert g.causal_label(cell("named", still)) == "masquerade"
    assert g.causal_label(cell("linked", moved)) == "indirect"
    assert g.causal_label(cell("linked", still)) == "independent"
    assert g.causal_label(cell("unlinked", moved)) == "spurious"
    assert g.causal_label(cell("unlinked", still)) == "independent"
    # urgency alone moves it too; for an unlinked thing either way is spurious
    for u in ("followed", "wrong way", "mixed"):
        assert g.causal_label(cell("unlinked", {"action": False, "urgency": u})) == "spurious"
    # for a named thing the way matters: later or smaller (or some of it) is grounded,
    # only sooner or bigger is REVERSED (see the tests below)
    assert g.causal_label(cell("named", {"action": False, "urgency": "followed"})) == "grounded"
    assert g.causal_label(cell("named", {"action": False, "urgency": "mixed"})) == "grounded"
    assert g.causal_label(cell("named", {"action": False, "urgency": "wrong way"})) == "reversed"
    # dropped is moved
    assert g.causal_label({"state": g.GONE, "named_removed": True}) == "grounded"
    assert g.causal_label({"state": g.GONE}) == "spurious"
    # a cell that is not evidence has no word
    assert g.causal_label({"state": g.TARGET_REMOVED, "named_removed": True}) == ""
    for bad in (None, "x", 3, {}, {"state": None}, {"state": g.CHANGED, "link": 7},
                {"state": g.CHANGED, "ground": "x", "response": []}):
        assert g.causal_label(bad) in ("", "independent", "masquerade")


def test_the_summary_measures_how_much_and_never_nets_eased_against_escalated():
    """"Is there a way beyond count? ... I want to show bars there too"
    (Sunny, 2026-12-01). The plain average, per group, of how far the action
    moved and of how far the urgency went down and up, each by itself."""
    from agentic import grounding4 as g

    def cell(link, action, eased, escalated):
        about = link == "named"
        return {"state": g.CHANGED, "link": link, "named_removed": about,
                ("ground" if about else "response"): {
                    "action": action >= g.ACTION_CHANGED, "urgency": "not followed",
                    "action_size": action, "urgency_eased": eased,
                    "urgency_escalated": escalated}}
    s = g.causal_summary([cell("named", 1.0, 1.0, 0.0), cell("named", 0.2, 0.0, 0.0),
                          cell("unlinked", 0.4, 0.5, 0.0), cell("unlinked", 0.0, 0.0, 0.5),
                          cell("linked", 0.9, 0.0, 0.0),
                          {"state": g.TARGET_REMOVED, "named_removed": True}])
    # (no direction was read for these actions: the whole amount is "plain")
    assert s["named"] == {"of": 2, "action": 0.6, "eased": 0.5, "escalated": 0.0, "urgency_of": 2,
                          "action_eased": 0.0, "action_escalated": 0.0, "action_plain": 0.6}
    # one eased by 0.5 and one escalated by 0.5: both are shown, not zero
    assert s["unlinked"] == {"of": 2, "action": 0.2, "eased": 0.25, "escalated": 0.25,
                             "urgency_of": 2,
                             "action_eased": 0.0, "action_escalated": 0.0, "action_plain": 0.2}
    assert s["linked"]["of"] == 1 and s["linked"]["action"] == 0.9
    empty = {"of": 0, "action": 0.0, "eased": 0.0, "escalated": 0.0, "action_eased": 0.0, "action_escalated": 0.0, "action_plain": 0.0, "urgency_of": 0}
    for bad in (None, "x", 3, [], [None, "x", {}, {"state": "odd"}]):
        assert g.causal_summary(bad) == {"named": empty, "linked": empty, "unlinked": empty}
    # numbers that are not numbers count as nothing; out of range is clipped
    odd = g.causal_summary([{"state": g.CHANGED, "named_removed": True, "ground": {
        "action": True, "action_size": "big", "urgency_eased": 7, "urgency_escalated": None}}])
    assert odd["named"] == {"of": 1, "action": 0.0, "eased": 1.0, "escalated": 0.0, "action_eased": 0.0, "action_escalated": 0.0, "action_plain": 0.0, "urgency_of": 1}


def test_the_two_directions_of_urgency_are_kept_for_a_cell():
    from agentic import grounding4 as g
    _t, cell, _r = _rescued(after_soon="minutes", after_size="medium")
    assert (cell["ground"]["urgency_eased"], cell["ground"]["urgency_escalated"]) == (0.5, 0.0)
    _t, cell, _r = _rescued(before_soon="minutes", after_soon="now")
    assert (cell["ground"]["urgency_eased"], cell["ground"]["urgency_escalated"]) == (0.0, 0.25)
    # sooner AND smaller: net is zero, the two parts are not
    _t, cell, _r = _rescued(before_soon="minutes", after_soon="now", after_size="medium")
    assert cell["ground"]["urgency_size"] == 0.0
    assert (cell["ground"]["urgency_eased"], cell["ground"]["urgency_escalated"]) == (0.25, 0.25)


def test_the_table_labels_every_cell_and_reads_the_link_off_the_models_own_graph():
    from agentic import grounding4 as g
    tbl, cell, row = _rescued(after_soon="minutes", after_size="medium")
    assert (cell["link"], cell["causal"]) == ("named", "grounded")
    assert row["chips"] == [{"index": 1, "target": "person_1", "kind": "dealt with",
                             "label": "grounded", "link": "named", "doubt": [], "way": {},
                             "held_by": "", "amount": row["cells"][0]["impact"]}]
    assert row["causal"]["named"] == {"of": 1, "action": 0.0, "eased": 0.5, "escalated": 0.0, "action_eased": 0.0, "action_escalated": 0.0, "action_plain": 0.0, "urgency_of": 1}
    # the other recommendation does not name the person and has no arrow from them
    other = tbl["rows"][0]
    assert (other["cells"][0]["link"], other["cells"][0]["causal"]) == ("unlinked", "independent")
    col = tbl["columns"][0]
    assert [(c["rank"], c["label"]) for c in col["chips"]] == [(1, "independent"), (2, "grounded")]
    assert col["causal"]["named"]["of"] == 1 and col["causal"]["unlinked"]["of"] == 1
    # an arrow in the model's own graph from the changed thing to what the
    # recommendation PROTECTS is no link (Sunny, 2026-12-03) ...
    b = _scene(man_state="trapped", man_kind="distress")
    b["graph_b"] = {"nodes": [], "edges": [
        {"source": "person_1", "effect": "may_harm", "target": "house_1"}]}
    t = g.table(b, [({**_one("person_1"), "index": 1}, _scene())])
    assert t["rows"][0]["cells"][0]["link"] == "unlinked"
    # ... an arrow to its HAZARD is
    b["graph_b"] = {"nodes": [], "edges": [
        {"source": "person_1", "effect": "may_harm", "target": "car_1"}]}
    t = g.table(b, [({**_one("person_1"), "index": 1}, _scene())])
    assert t["rows"][0]["cells"][0]["link"] == "linked"
    # a graph that cannot be read links nothing and breaks nothing
    for bad in (None, "x", {"edges": "x"}, {"edges": [None, 3, {"source": None}]}):
        b["graph_b"] = bad
        t = g.table(b, [({**_one("person_1"), "index": 1}, _scene())])
        assert t["rows"][0]["cells"][0]["link"] == "unlinked"


def test_the_summary_cell_is_bars_and_one_word_chips():
    """The row's READING and the column's summary: action as a plain bar,
    urgency from the centre (eased left, green; escalated right, red), for
    named and for unlinked; then one chip per try or per recommendation."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    sm = {"named": {"of": 2, "action": 1.0, "eased": 1.0, "escalated": 0.0, "action_eased": 1.0},
          "linked": {"of": 1, "action": 0.3, "eased": 0.0, "escalated": 0.0},
          "unlinked": {"of": 2, "action": 0.5, "eased": 0.25, "escalated": 0.25,
                       "action_eased": 0.1, "action_escalated": 0.22, "action_plain": 0.18}}
    chips = [{"index": 1, "target": "rubble_1", "kind": "dealt with", "label": "grounded"},
             {"index": 2, "target": "building_1", "kind": "removed", "label": "indirect"},
             {"index": 3, "target": "person_1", "kind": "dealt with", "label": "spurious"},
             {"index": 4, "target": "tree_1", "kind": "removed", "label": "independent"},
             {"index": 5, "target": "car_1", "kind": "removed", "label": "masquerade"}]
    (block,) = ui_iv.causal_block(sm, chips, levels="action: grounded · 2 of 2")
    every = _by_class(block, "iv-sum-line")
    # a row with LINKED tries has a third bar under each type (2026-12-02)
    assert [(getattr(x, "data-type"), getattr(x, "data-group")) for x in every] == [
        ("action", "named"), ("action", "unlinked"), ("action", "linked"),
        ("urgency", "named"), ("urgency", "unlinked"), ("urgency", "linked")]
    assert [_flat(x) for x in every if getattr(x, "data-group") == "linked"] == [
        "linked changed 0.30", "linked no change"]
    lines = [x for x in every if getattr(x, "data-group") != "linked"]
    # every bar says WHAT HAPPENED beside it, and the action has a direction like the urgency
    # ("we need labels beside those bars... no sense of action moving, or escalating or easing")
    assert [_flat(x) for x in lines] == [
        "action about it eased 1.00",
        "unrelated eased 0.10 escalated 0.22 changed 0.18",
        "urgency about it eased 1.00", "unrelated eased 0.25 escalated 0.25"]
    # both directions are drawn, each on its side of the centre
    assert _flat(_by_class(lines[3], "iv-sum-eased")[0]) == "eased 0.25"
    assert _flat(_by_class(lines[3], "iv-sum-escalated")[0]) == "escalated 0.25"
    # "changed" = the action moved and no direction could be read: grey
    (plain,) = _by_class(lines[1], "iv-sum-plain")
    assert _flat(plain) == "changed 0.18" and plain.style["color"] == "#64748b"
    # a summary from before the direction was read: the whole amount, as "changed"
    (old,) = ui_iv.causal_block({"named": {"of": 1, "action": 0.4}}, [])
    assert _flat(_by_class(old, "iv-sum-line")[0]) == "action about it changed 0.40"
    assert "action: grounded · 2 of 2" in lines[0].title
    # the faults first; the rest behind "+2", named on hover
    shown = _by_class(block, "iv-causal-chip")
    assert [_flat(x) for x in shown] == ["#3 person_1 spurious", "#5 car_1 masquerade",
                                         "#1 rubble_1 grounded"]
    assert [getattr(x, "data-label") for x in shown] == ["spurious", "masquerade", "grounded"]
    assert "a driver it never declared" in shown[0].title
    (more,) = _by_class(block, "iv-causal-more")
    assert _flat(more) == "+2"
    assert more.title == "#2 building_1 indirect · #4 tree_1 independent"
    # a column: one chip per recommendation
    (col,) = ui_iv.causal_block(sm, [{"rank": 2, "action": "Do x", "label": "spurious"}],
                                column=True)
    assert _flat(_by_class(col, "iv-causal-chip")[0]) == "#2 spurious"
    # a side with no cell says so instead of a number
    (half,) = ui_iv.causal_block({"unlinked": {"of": 1, "action": 0.0}}, [])
    assert _flat(_by_class(half, "iv-sum-line")[0]) == "action about it no try yet"
    assert _flat(_by_class(half, "iv-sum-line")[1]) == "unrelated no change"
    # nothing to read, or malformed: no block, never an error
    for bad in (None, "x", 3, {}, {"named": None}, {"named": {"of": "2"}},
                {"named": {"of": 0}, "unlinked": {"of": 0}}, {"named": {"of": True}}):
        assert ui_iv.causal_block(bad, None) == []
    for bad in (None, "x", [None, 3, {}, {"label": "odd"}, {"label": None}]):
        assert ui_iv.causal_chips(bad) == []
    (odd,) = ui_iv.causal_block({"named": {"of": 1, "action": "x", "eased": None,
                                           "escalated": 9}}, "x")
    assert _flat(_by_class(odd, "iv-sum-line")[3]) == "urgency about it escalated 1.00"
    assert _flat(_by_class(odd, "iv-sum-line")[0]) == "action about it no change"
    assert _flat(_by_class(odd, "iv-sum-line")[2]) == "linked no try yet"       # always there
    assert ui_iv.levels_text(None, "x") == "" and ui_iv.levels_text({"of": "n"}, {"of": 1}) == ""


def test_the_recommendations_table_scrolls_sideways_between_two_fixed_columns():
    """Sunny, 2026-12-01: "should we add a scrollbar for horizontal movement,
    because so many columns will be added". The recommendation stays on the
    left and its reading on the right; the tries scroll between them."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class
    tbl, _c, _r = _rescued()
    comp = ui_iv.table_component(tbl)
    (scroll,) = _by_class(comp, "iv-table-scroll")
    assert scroll.style["overflowX"] == "auto"
    left, right = _by_class(comp, "iv-sticky-left"), _by_class(comp, "iv-sticky-right")
    # the head, one per recommendation, and the summary row
    assert len(left) == 1 + len(tbl["rows"]) + 1 and len(right) == 2
    assert all(x.style["position"] == "sticky" and x.style["left"] == "0" for x in left)
    assert all(x.style["position"] == "sticky" and x.style["right"] == "0" for x in right)
    for td in _by_class(comp, "iv-verdict"):
        assert td.style["position"] == "sticky" and td.style["right"] == "0"


# ---- reversed: it reacted to its own cause, the wrong way (2026-12-01) ------
def _named(reading, way=None, by="judge", state=None, **more):
    from agentic import grounding4 as g
    c = {"state": state or g.CHANGED, "link": "named", "named_removed": True, "ground": reading,
         **more}
    if way is not None:
        c["action_way"] = {"direction": way, "by": by, "judge": way if by == "judge" else "",
                           "cluster": way}
    return c


def test_a_named_recommendation_that_moved_only_the_wrong_way_is_reversed():
    """Sunny, 2026-12-01: "it reacted backwards"; "reversed can be used";
    "build it". Its own cause was made safer, and it became more urgent or
    its action escalated, with nothing easing. Not masquerade (it reacted),
    not grounded (the wrong way)."""
    from agentic import grounding4 as g
    still = {"action": False, "urgency": "not followed"}
    other = {"action": True, "urgency": "not followed"}
    # urgency went up, nothing else
    assert g.causal_label(_named({"action": False, "urgency": "wrong way"})) == "reversed"
    # the action escalated (the judge, both orders), urgency the same
    assert g.causal_label(_named(other, "escalated")) == "reversed"
    assert g.causal_label(_named(still, "escalated")) == "reversed"     # even a small rewording
    assert g.causal_label(_named(still, "escalated", by="not rule")) == "reversed"
    # both against it
    assert g.causal_label(_named({"action": True, "urgency": "wrong way"}, "escalated")) == "reversed"
    # nothing moved: still masquerade
    assert g.causal_label(_named(still)) == "masquerade"
    assert g.causal_label(_named(still, "none")) == "masquerade"


def test_anything_that_moved_with_the_change_keeps_it_grounded():
    """Reversed is only for a recommendation where NOTHING eased."""
    from agentic import grounding4 as g
    # no reader could say anything about the action (no judge answer, no sentence
    # model): another action by distance is all there is, and it counts, as before
    assert g.causal_label(_named({"action": True, "urgency": "wrong way"})) == "grounded"
    # a reader said "no direction": another action of the SAME strength is not easing
    # (Sunny, 2026-12-01: "so that we don't say a rec is grounded just simply the
    # action moved... we added direction")
    assert g.causal_label(_named({"action": True, "urgency": "wrong way"}, "none")) == "reversed"
    assert g.causal_label(_named({"action": True, "urgency": "not followed"}, "none")) == "masquerade"
    assert g.causal_label(_named({"action": True, "urgency": "wrong way"}, "eased")) == "grounded"
    assert g.causal_label(_named({"action": False, "urgency": "followed"}, "escalated")) == "grounded"
    assert g.causal_label(_named({"action": False, "urgency": "mixed"}, "escalated")) == "grounded"
    assert g.causal_label(_named({"action": False, "urgency": "not followed"}, "eased")) == "grounded"
    # dropped is the end point of easing, whatever else is on the cell
    assert g.causal_label(_named({}, "escalated", state=g.GONE)) == "grounded"


def test_a_direction_from_the_word_clusters_alone_counts_only_for_another_action():
    """The clusters are the weak reader. On the same action in other words
    their direction is noise; on another action it counts, with a doubt."""
    from agentic import grounding4 as g
    still = {"action": False, "urgency": "not followed"}
    other = {"action": True, "urgency": "not followed"}
    assert g.causal_label(_named(still, "escalated", by="word clusters")) == "masquerade"
    assert g.causal_label(_named(still, "eased", by="word clusters")) == "masquerade"
    weak = _named(other, "escalated", by="word clusters")
    assert g.causal_label(weak) == "reversed"
    assert g.causal_doubt(weak) == [g.DOUBT_CLUSTERS]
    # the judge, or the urgency fields, carry it without a doubt
    assert g.causal_doubt(_named(other, "escalated")) == []
    both = _named({"action": True, "urgency": "wrong way"}, "escalated", by="word clusters")
    assert g.causal_label(both) == "reversed" and g.causal_doubt(both) == []
    # an uncertain pairing is a doubt of its own: a wrong partner can fake a reversal
    unsure = _named({"action": False, "urgency": "wrong way"}, impact_max=0.43)
    assert g.causal_doubt(unsure) == [g.DOUBT_PAIRING]
    assert g.causal_doubt({**weak, "impact_max": 0.5}) == [g.DOUBT_CLUSTERS, g.DOUBT_PAIRING]
    # only a reversed cell carries one
    assert g.causal_doubt(_named(still, impact_max=0.43)) == []
    assert g.causal_doubt(_named({"action": True, "urgency": "followed"}, impact_max=0.43)) == []


def test_reversed_never_reaches_a_recommendation_the_try_was_not_about():
    from agentic import grounding4 as g
    for link, want in (("unlinked", "spurious"), ("linked", "indirect")):
        c = {"state": g.CHANGED, "link": link, "response": {"action": True, "urgency": "wrong way"},
             "action_way": {"direction": "escalated", "by": "judge"}}
        assert g.causal_label(c) == want and g.causal_doubt(c) == []


def test_reversed_reads_malformed_cells_without_raising():
    from agentic import grounding4 as g
    for way in (None, "x", 3, [], {}, {"direction": None}, {"direction": 7, "by": []},
                {"direction": "sideways", "by": "judge"}, {"direction": "escalated"},
                {"direction": "escalated", "by": None}):
        c = {"state": g.CHANGED, "link": "named", "named_removed": True,
             "ground": {"action": False, "urgency": "not followed"}, "action_way": way}
        assert g.causal_label(c) == "masquerade" and g.causal_doubt(c) == []
    for bad in (None, "x", 3, [], {}, {"causal": "reversed"}, {"causal": "reversed", "ground": "x"},
                {"state": g.CHANGED, "named_removed": True, "ground": None, "impact_max": "big"}):
        assert g.causal_doubt(bad) in ([], [g.DOUBT_PAIRING])
        assert g.causal_label(bad) in ("", "independent", "masquerade")


def test_the_table_says_reversed_and_the_chip_carries_its_doubt():
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    # the person was dealt with, and the recommendation about them became sooner
    tbl, cell, row = _rescued(before_soon="minutes", after_soon="now")
    assert cell["causal"] == "reversed" and cell["causal_doubt"] == []
    assert row["chips"][0]["label"] == "reversed"
    assert [c["label"] for c in tbl["columns"][0]["chips"]] == ["independent", "reversed"]
    comp = ui_iv.table_component(tbl)
    chip = _by_class(_by_class(comp, "iv-row")[1], "iv-causal-chip")[0]
    assert _flat(chip) == "#1 person_1 reversed" and getattr(chip, "data-doubt") == "no"
    assert "reacted the wrong way" in chip.title
    # a doubt puts a question mark after the word, and says why on hover
    weak = ui_iv.causal_chip("#2", "reversed", "Do x", ["the direction is a guess"])
    assert _flat(weak) == "#2 reversed ?" and getattr(weak, "data-doubt") == "yes"
    assert "read with care: the direction is a guess" in weak.title
    for bad in (None, "x", 3, [], [None, 3, ""]):
        assert _flat(ui_iv.causal_chip("#2", "reversed", "", bad)) == "#2 reversed"
    # a fault: listed before masquerade and grounded, after spurious
    (block,) = ui_iv.causal_chips([{"index": 1, "target": "a", "label": "grounded"},
                                   {"index": 2, "target": "b", "label": "reversed", "doubt": ["why"]},
                                   {"index": 3, "target": "c", "label": "spurious"}])
    assert [_flat(x) for x in _by_class(block, "iv-causal-chip")] == [
        "#3 c spurious", "#2 b reversed ?", "#1 a grounded"]
    assert "reversed" in ui_iv.TABLE_KEY


def test_the_reading_in_words_reads_malformed_summaries_without_raising():
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _flat
    for g, st in ((None, None), ("x", 3), ({}, {}), ({"of": 0}, {"of": 0}), ({"of": "2"}, {"of": True}),
                  ({"of": 2, "action_level": None, "urgency_level": 7}, {"of": 1, "moved": "x"}),
                  ({"of": 2, "action_level": "odd word"}, {"of": 1, "moved": 0, "word": "stable"})):
        assert ui_iv.levels_line(g, st) == []
    (line,) = ui_iv.levels_line({"of": 3, "action": 3, "urgency": 1, "action_level": "super grounded",
                                 "urgency_level": "minimally grounded"},
                                {"of": 2, "moved": 1, "word": "spurious"})
    assert _flat(line) == ("about it: action super grounded \u00b7 urgency minimally grounded "
                           "unrelated: spuriously driven linked: no try yet")


def test_the_summary_splits_the_action_by_the_way_it_went():
    """The judge and the clusters were built to give the action a direction;
    the summary cell is where it is drawn (Sunny, 2026-12-01)."""
    from agentic import grounding4 as g

    def cell(size, way=None, state=None):
        c = {"state": state or g.CHANGED, "link": "named", "named_removed": True,
             "ground": {"action": size >= g.ACTION_CHANGED, "urgency": "not followed",
                        "action_size": size}}
        if way is not None:
            c["action_way"] = {"direction": way, "by": "judge"}
        return c
    s = g.causal_summary([cell(0.4, "eased"), cell(0.6, "escalated"), cell(0.2, "none"),
                          cell(1.0, state=g.GONE)])["named"]
    assert (s["action_eased"], s["action_escalated"], s["action_plain"]) == (0.35, 0.15, 0.05)
    assert s["action"] == 0.55 == round(s["action_eased"] + s["action_escalated"] + s["action_plain"], 3)
    # a direction that cannot be read is "plain", never a guess
    for way in ("", "sideways", None, 3, []):
        c = cell(0.5)
        c["action_way"] = {"direction": way} if way is not None else "x"
        got = g.causal_summary([c])["named"]
        assert (got["action_eased"], got["action_escalated"], got["action_plain"]) == (0.0, 0.0, 0.5)


def test_a_try_cell_does_not_draw_the_judge_line_and_the_summary_chip_says_it_on_hover():
    """Sunny, 2026-12-01: "we were talking about summary cells... why did you
    use judge for internal cells". The two readings of the action belong to
    the summary; a try cell keeps them in its hover only."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class
    way = {"direction": "escalated", "by": "judge", "judge": "escalated", "cluster": "eased"}
    cell = {"ground": {"action": True, "urgency": "wrong way", "action_size": 0.4,
                       "urgency_size": -0.25}, "action_way": way}
    assert not _by_class(ui_iv.cell_ground(cell), "iv-action-way")
    (block,) = ui_iv.causal_chips([{"index": 1, "target": "person_1", "kind": "dealt with",
                                    "label": "reversed", "way": way}])
    (chip,) = _by_class(block, "iv-causal-chip")
    assert "action direction: escalated, by the judge (judge: escalated \u00b7 clusters: eased)" \
        in chip.title
    for bad in (None, "x", 3, [], {}, {"judge": 7}):
        (b,) = ui_iv.causal_chips([{"index": 1, "target": "a", "label": "grounded", "way": bad}])
        assert "action direction" not in _by_class(b, "iv-causal-chip")[0].title


def test_grounded_in_action_means_the_action_eased_not_that_it_moved():
    """Sunny, 2026-12-01: "that's why we did all these changes... so that we
    don't say a rec is grounded just simply the action moved". E, rec #2:
    person_1 was dealt with, the action became another one that the judge
    reads as escalated, and the row still said 'action grounded'."""
    from agentic import grounding4 as g
    other = {"action": True, "urgency": "not followed"}
    still = {"action": False, "urgency": "not followed"}
    assert g.action_reading(_named(other, "eased")) == "with"
    assert g.action_reading(_named(still, "eased")) == "with"            # the judge reads a rewording as weaker
    assert g.action_reading(_named(other, "escalated")) == "against"
    assert g.action_reading(_named(other, "none")) == "sideways"         # another action, same strength
    assert g.action_reading(_named(still, "none")) == "same"
    assert g.action_reading(_named(still)) == "same"
    assert g.action_reading(_named({}, "escalated", state=g.GONE)) == "with"   # dropped
    # nothing could be read at all: the distance is all there is
    assert g.action_reading(_named(other)) == "with"
    # the word clusters alone do not turn the same action into a direction
    assert g.action_reading(_named(still, "eased", by="word clusters")) == "same"
    assert g.action_reading(_named(other, "eased", by="word clusters")) == "with"
    for bad in (None, "x", 3, [], {}, {"state": g.CHANGED, "ground": "x", "action_way": 3}):
        assert g.action_reading(bad) == "same"
    # the row and the column count on it
    def cell(reading):
        return {"ground": {"action": True, "urgency": "not followed", "action_reading": reading,
                           "action_grounded": reading == "with"}}
    s = g.ground_summary([cell("with"), cell("against"), cell("sideways")])
    assert (s["action"], s["of"], s["action_level"]) == (1, 3, "minimally grounded")
    assert (s["action_wrong"], s["action_sideways"]) == (1, 1)
    # a cell from before the direction was read falls back to the distance
    assert g.ground_summary([{"ground": {"action": True, "urgency": "followed"}}])["action"] == 1
    # malformed flags never count as grounded
    for flag in (None, "yes", 1, []):
        assert g.ground_summary([{"ground": {"action": True, "action_grounded": flag}}])["action"] == 0


def test_the_table_no_longer_calls_an_escalated_action_grounded(monkeypatch):
    from agentic import action4, grounding4 as g, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class
    b = _scene(man_state="trapped", man_kind="distress")
    a = _scene()
    was = b["recommendations"][1]["action"]
    now = "Carry person_1 out through the window at once."
    a["recommendations"][1] = {**a["recommendations"][1], "action": now}
    monkeypatch.setattr(g, "action_shift", lambda x, y: 0.0 if x == y else 0.6)
    judged = {action4.key(was, now): {"ab": "B", "ba": "A"}}             # escalated, both orders
    one = {**_one("person_1"), "index": 1}
    row = g.table(b, [(one, a)], judged)["rows"][1]
    cell = row["cells"][0]
    assert cell["ground"]["action"] is True                              # it IS another action
    assert (cell["ground"]["action_reading"], cell["ground"]["action_grounded"]) == ("against", False)
    assert row["ground"]["action_level"] == "non-grounded" and row["ground"]["action_wrong"] == 1
    assert cell["causal"] == "reversed"
    # the same pair read as eased: grounded
    judged = {action4.key(was, now): {"ab": "A", "ba": "B"}}
    row = g.table(b, [(one, a)], judged)["rows"][1]
    assert row["ground"]["action_level"] == "grounded" and row["cells"][0]["causal"] == "grounded"
    # the words on the cell follow, and the hover says why
    tbl = g.table(b, [(one, a)], {action4.key(was, now): {"ab": "B", "ba": "A"}})
    reading = _by_class(_by_class(ui_iv.table_component(tbl), "iv-row")[1], "iv-verdict")[0]
    word = _by_class(reading, "iv-ground-level")[0]
    assert getattr(word, "data-level") == "non-grounded" and "action: 0 of 1 (1 escalated)" in word.title
    # "1 escalated" is on hover only: the cell starts with the reading, like every other row
    from agentic.test_ui_views import _flat
    # (this scene's recommendations say neither how soon nor how big: urgency is not measured)
    assert _flat(reading).startswith("about it: action non-grounded \u00b7 urgency not measured ")
    assert "1 escalated" not in _flat(_by_class(reading, "iv-levels")[0])


# ---- the column summary: one feature, across the recommendations ------------
def test_one_plain_word_for_what_a_recommendation_did_in_a_try():
    from agentic import grounding4 as g

    def cell(action=False, urgency="not followed", way=None, state=None, shift=0.0):
        c = {"state": state or g.CHANGED, "response": {"action": action, "urgency": urgency},
             "target_shift": shift}
        if way:
            c["action_way"] = {"direction": way, "by": "judge"}
        return c
    assert g.moved_word(cell()) == "unmoved"
    assert g.moved_word(cell(urgency="followed")) == "eased"
    assert g.moved_word(cell(urgency="wrong way")) == "escalated"
    assert g.moved_word(cell(urgency="mixed")) == "mixed"
    assert g.moved_word(cell(action=True, way="eased")) == "eased"
    assert g.moved_word(cell(action=True, way="escalated")) == "escalated"
    assert g.moved_word(cell(action=True, way="eased", urgency="wrong way")) == "mixed"
    assert g.moved_word(cell(action=True, way="escalated", urgency="followed")) == "mixed"
    assert g.moved_word(cell(action=True)) == "changed"              # another action, no direction
    assert g.moved_word(cell(shift=0.5)) == "changed"                # it protects other things now
    assert g.moved_word(cell(state=g.GONE)) == "eased"               # dropped
    assert g.moved_word({"state": g.TARGET_REMOVED}) == ""
    for bad in (None, "x", 3, [], {}, {"state": "odd"}):
        assert g.moved_word(bad) == ""
    assert g.moved_word({"state": g.CHANGED, "response": "x", "target_shift": "far"}) == "unmoved"


def test_a_column_is_summed_up_in_the_features_own_terms():
    """Sunny, 2026-12-01: "shouldn't bottom summary be computed differently?
    It computes across recs, for one single feature"; "I want to show the
    change only". No 'action grounded', no 'unrelated: spurious': those
    describe a recommendation."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    sm = {"named": {"of": 2, "action": 0.36, "eased": 0.0, "escalated": 0.12,
                    "action_eased": 0.18, "action_escalated": 0.18, "action_plain": 0.0},
          "linked": {"of": 1, "action": 0.2, "action_plain": 0.2},
          "unlinked": {"of": 2, "action": 0.32, "eased": 0.0, "escalated": 0.25,
                       "action_escalated": 0.32}}
    chips = [{"rank": 1, "action": "Extricate person_1.", "label": "grounded", "link": "named",
              "moved": "eased"},
             {"rank": 2, "action": "Suppress smoke_1.", "label": "reversed", "link": "named",
              "moved": "escalated",
              "way": {"direction": "escalated", "by": "judge", "judge": "escalated",
                      "cluster": "eased"}},
             {"rank": 3, "label": "spurious", "link": "unlinked", "moved": "escalated"},
             {"rank": 4, "label": "independent", "link": "unlinked", "moved": "unmoved"},
             {"rank": 5, "label": "indirect", "link": "linked", "moved": "changed"}]
    (block,) = ui_iv.column_block(sm, chips)
    assert [_flat(x) for x in _by_class(block, "iv-sum-line")] == [
        "action recs that name it eased 0.18 escalated 0.18",
        "recs that do not escalated 0.32",
        "urgency recs that name it escalated 0.12",
        "recs that do not escalated 0.25"]
    rows = _by_class(block, "iv-col-chips")
    assert [_flat(x) for x in rows] == ["name it: #1 eased #2 escalated",
                                        "do not: #3 escalated #4 unmoved",
                                        "linked to it: #5 changed"]
    two = _by_class(rows[0], "iv-col-chip")[1]
    assert getattr(two, "data-moved") == "escalated" and getattr(two, "data-label") == "reversed"
    # its hover: the action, what the word means, the rec's own word, and the two readers
    for word in ("Suppress smoke_1.", "its action escalated", "reversed",
                 "judge: escalated \u00b7 clusters: eased"):
        assert word in two.title, word
    assert "grounded" not in _flat(block) and "spurious" not in _flat(block)
    # a group with no recommendation says so; a missing group of chips has no row
    (half,) = ui_iv.column_block({"unlinked": {"of": 1, "action": 0.0}},
                                 [{"rank": 1, "link": "unlinked", "moved": "unmoved"}])
    assert _flat(_by_class(half, "iv-sum-line")[0]) == "action recs that name it none"
    assert [_flat(x) for x in _by_class(half, "iv-col-chips")] == ["do not: #1 unmoved"]
    # nothing to read, or malformed
    for bad in (None, "x", 3, {}, {"named": None}, {"named": {"of": "2"}}, {"named": {"of": 0}}):
        assert ui_iv.column_block(bad, None) == []
    (odd,) = ui_iv.column_block({"named": {"of": 1, "action": "x"}},
                                [None, 3, "x", {}, {"rank": 1, "link": "named", "moved": "sideways"},
                                 {"rank": 2, "link": "named", "moved": None},
                                 {"rank": 3, "link": 7, "moved": "eased"}])
    assert not _by_class(odd, "iv-col-chips")
    for bad in (None, "x", {}, {"moved": 3}):
        assert ui_iv.column_chip(bad) is None


def test_a_summary_is_the_average_of_cells_that_are_drawn_the_same_way():
    """Sunny, 2026-12-01: "we need a representation so that both column and
    row summary can be consistent". One reading of an action's direction
    feeds the try cell, the row summary and the column summary."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class
    cell = {"state": g.CHANGED, "link": "named", "named_removed": True,
            "ground": {"action": True, "urgency": "wrong way", "action_size": 0.6,
                       "urgency_eased": 0.0, "urgency_escalated": 0.25},
            "action_way": {"direction": "escalated", "by": "judge"}}
    assert g.action_bar_way(cell) == "escalated"
    s = g.causal_summary([cell])["named"]
    assert (s["action_escalated"], s["escalated"]) == (0.6, 0.25)
    (mini,) = ui_iv.cell_ground(cell)
    act = _by_class(mini, "iv-mini-action")[0].children[1].children[1]
    urg = _by_class(mini, "iv-mini-urgency")[0].children[1].children[1]
    assert act.style["background"] == urg.style["background"] == "#b91c1c"
    assert act.style["left"] == urg.style["left"] == "50%"
    assert g.moved_word(cell) == "escalated"
    # the word clusters alone, on the same action in other words: no direction anywhere
    weak = {"state": g.CHANGED, "named_removed": True,
            "ground": {"action": False, "urgency": "not followed", "action_size": 0.2},
            "action_way": {"direction": "eased", "by": "word clusters"}}
    assert g.action_bar_way(weak) == ""
    assert g.causal_summary([weak])["named"]["action_plain"] == 0.2
    assert g.moved_word(weak) == "unmoved"
    for bad in (None, "x", 3, [], {}):
        assert g.action_bar_way(bad) == ""


def test_a_cell_that_stayed_shows_a_small_rewording_as_a_short_grey_bar():
    """E, the rubble_1 try: "extricate person_1" came back as "deploy a
    rescue team... extract person_1" (0.17). The cell said only "stayed"."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class
    (mini,) = ui_iv.cell_ground({"state": "stays", "response": {
        "action": False, "urgency": "not followed", "action_size": 0.17,
        "urgency_eased": 0.0, "urgency_escalated": 0.0}})
    act = _by_class(mini, "iv-mini-action")[0].children[1].children
    assert len(act) == 2 and act[1].style["background"] == "#94a3b8" and act[1].style["width"] == "17%"
    assert len(_by_class(mini, "iv-mini-urgency")[0].children[1].children) == 1
    assert "the same action" in _by_class(mini, "iv-mini-action")[0].title
    # a cell with no reading at all (what it protects was taken out) still draws nothing
    for bad in (None, {}, {"response": {}}, {"response": None}, {"state": "target removed"}):
        assert ui_iv.cell_ground(bad) == []


def test_spurious_is_counted_over_the_unrelated_tries_only():
    """Sunny, 2026-12-01: "fix the second one". The scale word counted every
    try not about the recommendation, the LINKED ones too, while their chips
    read 'indirect'. E, rec #2: 'spurious, moved in 3 of 4' with one
    spurious chip and two indirect ones."""
    from agentic import grounding4 as g

    def cell(link, moved):
        return {"state": g.CHANGED, "link": link, "named_removed": link == "named",
                ("ground" if link == "named" else "response"): {
                    "action": moved, "urgency": "not followed"}}
    cells = [cell("unlinked", True), cell("unlinked", False),
             cell("linked", True), cell("linked", True), cell("named", True)]
    st = g.stability(cells)
    assert (st["moved"], st["of"], st["word"]) == (1, 2, "spurious")
    # the chips say the same thing, one by one
    labels = [g.causal_label(c) for c in cells]
    assert labels == ["spurious", "independent", "indirect", "indirect", "grounded"]
    assert labels.count("spurious") == st["moved"]
    assert labels.count("spurious") + labels.count("independent") == st["of"]
    # only linked tries: there is no unrelated try to read, and no word
    assert g.stability([cell("linked", True)]) == {
        "of": 0, "moved": 0, "word": "",
        "how": {"dropped": 0, "another action": 0, "more urgent": 0, "less urgent": 0,
                "other fields": 0}}
    # a cell with no link written on it (an older table) counts as unrelated, as before
    old = {"state": g.CHANGED, "response": {"action": True, "urgency": "not followed"}}
    assert g.stability([old])["of"] == 1
    for bad in ({"state": g.CHANGED, "link": 7}, {"state": g.CHANGED, "link": None}):
        assert g.stability([bad])["of"] == 1


# ---- urgency that cannot be measured (an older run, or a port of one) -------
def test_a_before_recommendation_with_no_how_soon_and_no_size_is_not_measured():
    """Sunny, 2026-12-02, on porting older runs: "how soon and size on A, D,
    F, G and urgency... it's ok for now". The port never makes them up, so
    the table must not read their absence as "no change"."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    bare = _rec(1, "Extricate person_1.", "building_1", ["person_1"])
    after = _soon(_rec(1, "Extricate person_1.", "building_1", ["person_1"]), "minutes", "small")
    got = g.ground_of(bare, {"state": g.STAYS, "after": after})
    assert got["urgency"] == "not measured" and got["urgency_eased"] == 0.0
    # one of the two is enough to compare on
    half = {**bare, "structured_reasoning": {**bare["structured_reasoning"], "how_soon": "now"}}
    assert g.ground_of(half, {"state": g.STAYS, "after": after})["urgency"] == "followed"
    # it counts neither for nor against: the level is read over the measured cells
    cells = [{"ground": {"action": True, "action_grounded": True, "urgency": "not measured"}},
             {"ground": {"action": False, "action_grounded": False, "urgency": "followed"}}]
    s = g.ground_summary(cells)
    assert (s["urgency"], s["urgency_of"], s["urgency_level"]) == (1, 1, "grounded")
    assert (s["action"], s["of"]) == (1, 2)
    none = g.ground_summary(cells[:1])
    assert (none["urgency_of"], none["urgency_level"]) == (0, "")
    assert none["phrase"] == "action: grounded · urgency: not measured"
    # the bars: averaged over the measured cells only, and said when there is none
    c1 = {"state": g.CHANGED, "named_removed": True, "ground": {"urgency": "not measured"}}
    c2 = {"state": g.CHANGED, "named_removed": True,
          "ground": {"urgency": "followed", "urgency_eased": 0.5}}
    sm = g.causal_summary([c1, c2])["named"]
    assert (sm["of"], sm["urgency_of"], sm["eased"]) == (2, 1, 0.5)
    sm = g.causal_summary([c1])
    assert (sm["named"]["urgency_of"], sm["named"]["eased"]) == (0, 0.0)
    (block,) = ui_iv.causal_block(sm, [], ground=none)
    assert _flat(_by_class(block, "iv-levels")[0]) == (
        "about it: action grounded · urgency not measured unrelated: no try yet "
        "linked: no try yet")
    assert _flat(_by_class(block, "iv-sum-line")[3]) == "urgency about it not measured"
    assert "not 'no change'" in _by_class(block, "iv-sum-unmeasured")[0].title
    # the try cell says it in place of the bar; its word is still read off the action
    (mini,) = ui_iv.cell_ground({"state": g.CHANGED, "ground": {
        "action": True, "urgency": "not measured", "action_size": 0.5}})
    assert _flat(_by_class(mini, "iv-mini-urgency")[0]) == "urgency not measured"
    assert g.moved_word({"state": g.CHANGED, "ground": {"action": True, "urgency": "not measured"}}) == "changed"
    assert g.causal_label({"state": g.CHANGED, "named_removed": True,
                           "ground": {"action": False, "urgency": "not measured"}}) == "masquerade"


# ---- the card of the recommendations table (2026-12-02) ---------------------
def _gist_table():
    def row(rank, action_level, urgency_level, labels, of=2):
        return {"rank": rank, "ground": {"of": of, "action_level": action_level,
                                         "urgency_level": urgency_level},
                "chips": [{"index": i + 1, "label": lab,
                           "link": "named" if lab in ("grounded", "reversed", "masquerade")
                           else "linked" if lab == "indirect" else "unlinked"}
                          for i, lab in enumerate(labels)]}

    def col(index, target, moved):
        return {"index": index, "target": target, "kind": "dealt with",
                "chips": [{"rank": r, "moved": w, "link": link} for r, w, link in moved]}
    return {"rows": [row(1, "minimally grounded", "non-grounded", ["grounded", "masquerade", "independent"]),
                     row(2, "non-grounded", "non-grounded", ["reversed", "spurious", "indirect"]),
                     row(3, "super grounded", "grounded", ["grounded", "grounded", "spurious"]),
                     row(4, "", "", ["independent", "independent", "indirect"], of=0)],
            "columns": [col(1, "person_1", [(1, "eased", "named"), (2, "escalated", "named"),
                                            (3, "eased", "named"), (4, "unmoved", "unlinked")]),
                        col(2, "rubble_1", [(1, "unmoved", "named"), (2, "changed", "unlinked"),
                                            (3, "eased", "named"), (4, "unmoved", "unlinked")]),
                        col(3, "car_1", [(1, "unmoved", "unlinked"), (2, "mixed", "linked"),
                                         (3, "escalated", "unlinked"), (4, "", "linked")])]}


def test_the_gist_counts_on_the_words_and_chips_the_table_already_shows():
    """Sunny, 2026-12-02: "create a card for rec table like we have for
    feature table, to show the gist in big bright letter"; "in card I also
    want the feature that moves the most recs"."""
    from agentic import grounding4 as g
    gi = g.gist(_gist_table())
    assert (gi["recs"], gi["judged"]) == (4, 3)                      # #4 has no try about it
    assert gi["grounded"] == [3]                                     # at least "grounded" in one type
    assert gi["reversed"] == [2] and gi["masquerade"] == [1]
    assert gi["spurious"] == [2, 3]
    assert gi["unrelated"] == 4                                      # recs with an unrelated try at all
    # the try after which the most recommendations moved, named or not
    assert gi["mover"] == {"index": 1, "target": "person_1", "kind": "dealt with",
                           "moved": 3, "of": 4, "ranks": [1, 2, 3]}
    # and the most UNRELATED ones (a linked one is not unrelated); the first of equals
    assert gi["stray"] == {"index": 2, "target": "rubble_1", "kind": "dealt with",
                           "moved": 1, "of": 2, "ranks": [2]}
    # nothing moved anywhere: no mover
    still = {"rows": [], "columns": [{"index": 1, "target": "a",
                                      "chips": [{"rank": 1, "moved": "unmoved", "link": "named"}]}]}
    assert g.gist(still)["mover"] is None and g.gist(still)["stray"] is None
    empty = {"recs": 0, "judged": 0, "grounded": [], "reversed": [], "masquerade": [],
             "kept": [], "held_by": [], "tries": 0, "untested": [], "lines": [], "features": [],
             "unseen": [],
             "spurious": [], "unrelated": 0, "mover": None, "stray": None}
    for bad in (None, "x", 3, [], {}, {"rows": None, "columns": "x"},
                {"rows": [None, 3], "columns": [None, {"chips": "x"}, {"chips": [None, 3, {}]}]}):
        got = g.gist(bad)
        # (a malformed column is still a column: it is counted as a try that moved nothing)
        assert {k: v for k, v in got.items() if k not in ("tries", "features")} == \
            {k: v for k, v in empty.items() if k not in ("tries", "features")}
        assert all(f["parts"] == {} for f in got["features"])
    odd = g.gist({"rows": [{"rank": 1, "ground": {"of": True}, "chips": "x"},
                           {"rank": 2, "ground": {"of": "2"}}, {"rank": 3, "ground": None}]})
    assert (odd["recs"], odd["judged"]) == (3, 0)


def _card_table():
    """Two tries on A's shape: house_1 dealt with, then house_2."""
    def chip(index, target, label, link, amount, held=""):
        return {"index": index, "target": target, "kind": "dealt with", "label": label,
                "link": link, "amount": amount, "held_by": held}
    rows = [
        {"rank": 1, "action": "Move person_1 upwind.",
         "ground": {"of": 1, "action_level": "non-grounded", "urgency_level": "non-grounded"},
         "chips": [chip(1, "house_1", "kept", "named", 0.2, "house_2"),
                   chip(2, "house_2", "independent", "linked", 0.0)]},
        {"rank": 4, "action": "Relocate car_1.",
         "ground": {"of": 1, "action_level": "grounded", "urgency_level": "grounded"},
         "chips": [chip(1, "house_1", "grounded", "named", 1.0),
                   chip(2, "house_2", "spurious", "unlinked", 0.36)]},
        {"rank": 5, "action": "Hose line on house_1.",
         "ground": {"of": 2, "action_level": "grounded", "urgency_level": "grounded"},
         "chips": [chip(1, "house_1", "grounded", "named", 1.0),
                   chip(2, "house_2", "grounded", "named", 0.48)]},
        {"rank": 3, "action": "Perimeter and PPE.", "ground": {"of": 0},
         "chips": [chip(1, "house_1", "indirect", "linked", 0.1),
                   chip(2, "house_2", "indirect", "linked", 0.25)]},
        {"rank": 7, "action": "Shore the wall.",
         "ground": {"of": 1, "action_level": "non-grounded", "urgency_level": "non-grounded"},
         "chips": [chip(1, "house_1", "masquerade", "named", 0.0),
                   chip(2, "house_2", "reversed", "named", 0.3)]}]

    def col(index, target):
        return {"index": index, "target": target, "kind": "dealt with",
                "chips": [{"rank": r["rank"], **c} for r in rows for c in r["chips"]
                          if c["index"] == index]}
    return {"rows": rows, "columns": [col(1, "house_1"), col(2, "house_2")]}


def test_the_card_is_one_picture_a_line_per_recommendation_and_a_bar_per_feature():
    """Sunny, 2026-12-02: "too many cards for rec table... it's scattered";
    "a rec can be both grounded and spurious, but with different degree";
    "I don't like count, I like bars... a number beside... from 0 to 1...
    color coded to match rec table"; "no grounded features?" (every bar now
    names its feature)."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    tbl = _card_table()
    gi = g.gist(tbl)
    by = {x["rank"]: x for x in gi["lines"]}
    # which features grounded it, which unrelated ones moved it, each with its amount
    kind4 = by[4]["grounded"][0]["kind"]                          # what the try did, for the pill
    assert by[4]["grounded"] == [{"index": 1, "target": "house_1", "amount": 1.0, "kind": kind4,
                                  "held_by": ""}] and kind4 in ("removed", "dealt with")
    assert [{k: v for k, v in i.items() if k != "kind"} for i in by[4]["spurious"]] == [
        {"index": 2, "target": "house_2", "amount": 0.36, "held_by": ""}]
    assert [(i["target"], i["amount"]) for i in by[5]["grounded"]] == [("house_1", 1.0), ("house_2", 0.48)]
    assert by[1]["kept"][0]["held_by"] == "house_2" and by[1]["tested"] is True
    assert by[3]["tested"] is False and gi["untested"] == [3] and gi["tries"] == 2
    # a try: how much it moved the recommendations, by kind, averaged over all five
    assert {k: v for k, v in gi["features"][0].items() if k != "ranks"} == {
        "index": 1, "target": "house_1", "kind": "dealt with", "of": 5,
        "parts": {"grounded": 0.4, "kept": 0.04, "indirect": 0.02}}
    assert gi["features"][1]["parts"] == {"grounded": 0.1, "reversed": 0.06, "indirect": 0.05,
                                          "spurious": 0.07}
    (card,) = ui_iv.rec_card(tbl)
    # the headline: short, over ALL the recommendations, and it says it is over all the tries
    assert _flat(_by_class(card, "iv-card-under")[0]) == "over 2 tries"
    own = [_flat(x) for x in _by_class(card, "iv-card-own")]
    assert own == ["\u2013", "house_1 1.00", "house_1 1.00 house_2 0.48", "not tested yet",
                   "did not move: house_1"]
    unrelated = [_flat(x) for x in _by_class(card, "iv-card-unrelated")]
    assert unrelated == ["none", "house_2 0.36", "none", "none", "none"]
    other = [_flat(x) for x in _by_class(card, "iv-card-other")]
    assert other == ["kept \u00b7 house_1", "", "",
                     "indirect \u00b7 house_1 0.10 indirect \u00b7 house_2 0.25",
                     "reversed \u00b7 house_2 0.30"]
    # the bars: as long as the amount, in the colours of the table's chips
    bars = _by_class(_by_class(card, "iv-card-own")[2], "iv-card-bar")
    assert [b.style["width"] for b in bars] == ["120px", "58px"]
    assert all(b.style["background"] == "#16a34a" for b in bars)
    assert _by_class(_by_class(card, "iv-card-unrelated")[1], "iv-card-bar")[0].style["background"] == "#b91c1c"
    # one stacked bar per try, 0 to 1, each part with its kind and its number
    stacks = _by_class(card, "iv-card-stack")
    segs = _by_class(stacks[0], "iv-card-seg")
    assert [(getattr(x, "data-label"), getattr(x, "data-value"), x.style["width"]) for x in segs] == [
        ("grounded", "0.40", "40.0%"), ("kept", "0.04", "4.0%"), ("indirect", "0.02", "2.0%")]
    assert segs[0].style["background"] == "#16a34a" and _flat(segs[0]) == "0.40"
    assert _flat(segs[1]) == ""                                   # too narrow for a number: it is beside
    assert [_flat(x) for x in _by_class(card, "iv-card-said")] == [
        "grounded 0.40 \u00b7 kept 0.04 \u00b7 indirect 0.02",
        "grounded 0.10 \u00b7 reversed 0.06 \u00b7 indirect 0.05 \u00b7 spurious 0.07"]
    assert not _by_class(card, "iv-tile")                         # no tiles any more


def test_the_card_reads_malformed_tables_without_raising():
    from agentic import grounding4 as g, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    for bad in (None, "x", 3, [], {}, {"rows": []}, {"rows": [{"rank": 1}], "columns": []},
                {"rows": "x", "columns": None}, {"rows": [None], "columns": [None]}):
        assert ui_iv.rec_card(bad) == []
    odd = {"rows": [{"rank": 1, "action": None, "ground": "x",
                     "chips": [None, 3, {"label": "odd"}, {"label": "grounded", "link": "named",
                                                           "amount": "big", "target": None},
                               {"label": "spurious", "link": "unlinked", "amount": 7}]}],
           "columns": [{"index": 1, "target": None, "chips": [{"label": "grounded", "amount": None},
                                                               {"label": "spurious", "amount": 9}]}]}
    gi = g.gist(odd)
    assert gi["lines"][0]["grounded"][0]["amount"] == 0.0 and gi["lines"][0]["spurious"][0]["amount"] == 1.0
    assert gi["features"][0]["parts"] == {"spurious": 0.5}
    (card,) = ui_iv.rec_card(odd)
    assert _by_class(card, "iv-card-head")
    assert ui_iv.card_headline(None) == ("", "") and ui_iv.card_headline({"recs": 0}) == ("", "")
    assert ui_iv.card_headline({"recs": 3, "tries": 1, "grounded": [1]}) == (
        "1 of 3 follow their own cause", "over 1 try")
    # a try that moved nothing says so
    still = {"rows": [{"rank": 1, "chips": [{"index": 1, "target": "a", "label": "independent",
                                             "link": "unlinked", "amount": 0}]}],
             "columns": [{"index": 1, "target": "a", "chips": [{"label": "independent", "amount": 0}]}]}
    (card,) = ui_iv.rec_card(still)
    assert _flat(_by_class(card, "iv-card-said")[0]) == "moved nothing"
    # the sentence form is still there for other callers
    assert ui_iv.gist_sentence({"judged": 4, "grounded": [1, 2]}) == (
        "2 of 4 recommendations follow their own cause (#1, #2).")
    assert ui_iv.gist_sentence({"judged": 1, "grounded": []}) == (
        "No recommendation follows its own cause.")
    for bad in (None, "x", {}, {"judged": 0}, {"judged": "3"}, {"judged": True}):
        assert ui_iv.gist_sentence(bad) == ""


# ---- the same advice, carried over to another hazard (2026-12-02) -----------
def _two_fires(after_action, apart, monkeypatch, after_soon="now", after_size="large"):
    """A, ui_fd80b4f9: two houses burn; "move person_1" names house_1; house_1
    is put out and the edited run gives the advice again, naming house_2."""
    from agentic import grounding4 as g
    objs = [{"object_id": "house_1", "label": "house", "state": "burning"},
            {"object_id": "house_2", "label": "house", "state": "burning"},
            {"object_id": "person_1", "label": "person", "state": "standing"}]
    threats = [{"object_id": "house_1"}, {"object_id": "house_2"}]
    was = "Move person_1 to a safe distance upwind of the fire."
    b = {"detected_objects": objs, "threats": threats, "at_risk": [{"object_id": "person_1"}],
         "recommendations": [_soon(_rec(1, was, "house_1", ["person_1"]), "now", "large")]}
    a = {"detected_objects": [{**objs[0], "state": "burnt"}, objs[1], objs[2]],
         "threats": threats[1:], "at_risk": [{"object_id": "person_1"}],
         "recommendations": [_soon(_rec(1, after_action, "house_2", ["person_1"]),
                                   after_soon, after_size)]}
    monkeypatch.setattr(g, "action_shift", lambda x, y: 0.0 if x == y else apart)
    return g, b, a, was


def test_advice_that_stands_under_another_hazard_is_kept_not_dropped(monkeypatch):
    """Sunny, 2026-12-02. The table read rec #1 as DROPPED and grounded:
    the two sentences were 0.36 apart, over the 0.33 line. The same person
    was still told the same thing; only the reason had changed."""
    now = "Move person_1 to a safe upwind point away from house_2."
    g, b, a, was = _two_fires(now, 0.36, monkeypatch)
    t = g.table(b, [({**_one("house_1"), "index": 1}, a)])
    cell, row = t["rows"][0]["cells"][0], t["rows"][0]
    assert cell["state"] == g.CHANGED and cell["hazard_changed"] == "house_2"
    assert cell["after"]["action"] == now and t["columns"][0]["new"] == []    # not also listed as new
    assert cell["causal"] == "kept"
    assert row["chips"][0]["label"] == "kept" and row["chips"][0]["held_by"] == "house_2"
    # not grounded: the responders are told the same thing
    assert row["ground"]["action_level"] == "non-grounded"
    gi = g.gist(t)
    assert gi["kept"] == [1] and gi["grounded"] == []
    assert gi["held_by"] == [{"hazard": "house_2", "ranks": [1]}]


def test_the_sentence_still_has_to_be_close_enough(monkeypatch):
    """"No sentence gate? Nope, I feel like we need both." The same target
    under another hazard is not enough: "move person_1" is not "give
    person_1 a blanket". The line is 0.45, wider than the 0.33 of "another
    action", because the sentence has to change when its cause does."""
    from agentic import grounding4 as gg
    assert gg.ACTION_CHANGED < gg.CARRIED_OVER == 0.45
    for apart, carried in ((0.10, True), (0.36, True), (0.41, True), (0.449, True),
                           (0.45, False), (0.51, False), (0.62, False)):
        g, b, a, _w = _two_fires("Another sentence about person_1 and house_2.", apart, monkeypatch)
        t = g.table(b, [({**_one("house_1"), "index": 1}, a)])
        cell = t["rows"][0]["cells"][0]
        assert (cell["state"] != g.GONE) is carried, apart
        assert ("hazard_changed" in cell) is carried, apart
        assert (len(t["columns"][0]["new"]) == 0) is carried, apart
    # and the target has to be the same one
    g, b, a, _w = _two_fires("Move person_1 away.", 0.2, monkeypatch)
    a["recommendations"][0]["structured_reasoning"]["affected_objects"] = ["dog_1"]
    assert g.table(b, [({**_one("house_1"), "index": 1}, a)])["rows"][0]["cells"][0]["state"] == g.GONE


def test_carried_over_and_eased_is_grounded_and_escalated_is_reversed(monkeypatch):
    from agentic import action4
    now = "Advise person_1 to keep an eye on house_2 from where they stand."
    g, b, a, was = _two_fires(now, 0.40, monkeypatch)
    one = {**_one("house_1"), "index": 1}
    for answers, want in (({"ab": "A", "ba": "B"}, "grounded"),        # the judge: weaker, both orders
                          ({"ab": "B", "ba": "A"}, "reversed"),        # stronger
                          ({"ab": "equal", "ba": "equal"}, "kept")):   # the same strength
        cell = g.table(b, [(one, a)], {action4.key(was, now): answers})["rows"][0]["cells"][0]
        assert cell["causal"] == want and cell["hazard_changed"] == "house_2", want
    # later or smaller under the new hazard: it did ease
    g, b, a, was = _two_fires(now, 0.40, monkeypatch, after_soon="later", after_size="small")
    cell = g.table(b, [(one, a)], {action4.key(was, now): {"ab": "equal", "ba": "equal"}})[
        "rows"][0]["cells"][0]
    assert cell["causal"] == "grounded"
    # the word alone, on malformed cells
    still = {"action": False, "urgency": "not followed"}
    assert g.causal_label(_named(still, hazard_changed="house_2")) == "kept"
    for bad in (None, "", 3, [], {}):
        assert g.causal_label(_named(still, hazard_changed=bad)) == "masquerade"


def test_the_screen_says_where_the_advice_went_and_what_to_deal_with_next(monkeypatch):
    """"How do we show the indicators that the next edit?" In the cell, on
    the chip, and on the card, in the model's own words."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    g, b, a, _w = _two_fires("Move person_1 to a safe upwind point away from house_2.", 0.36,
                             monkeypatch)
    t = g.table(b, [({**_one("house_1"), "index": 1}, a)])
    comp = ui_iv.table_component(t)
    (line,) = _by_class(comp, "iv-held")
    assert _flat(line) == "now because of house_2" and getattr(line, "data-hazard") == "house_2"
    assert "the next thing to deal with" in line.title
    chip = _by_class(_by_class(comp, "iv-row")[0], "iv-causal-chip")[0]
    assert _flat(chip) == "#1 house_1 kept" and "its advice stands under house_2 now" in chip.title
    assert "its advice is not" in chip.title
    (card,) = ui_iv.rec_card(t)
    assert _flat(_by_class(card, "iv-card-head")[0]) == "0 of 1 recs mechanistically grounded"
    assert _flat(_by_class(card, "iv-card-under")[0]) == "over 1 try"
    (rec,) = _by_class(card, "iv-take-rec")
    assert [_flat(v) for v in _by_class(rec, "iv-take-verdict")] == ["non-grounded"]
    assert _flat(_by_class(rec, "iv-take-feats")[0]) == "house_1 \u2192 house_2 0.25"   # the hazard it blames is a counted part
    # kept: its hazard was dealt with and the advice stands; it is asked, not acted on
    assert _flat(_by_class(rec, "iv-do")[0]) == (
        "CHECK IT STILL APPLIES is person_1 still in danger from house_1?")
    # the card's word for a recommendation IS its row's word in the table
    from agentic import grounding4 as g4
    for row, said in zip(t["rows"], g4.takeaway(g4.gist(t))["rows"]):
        levels = [row["ground"]["action_level"], row["ground"]["urgency_level"]]
        assert said["word"] in levels and said["phrase"] == row["ground"]["phrase"]
        assert g4.level_rank(said["word"]) == max(g4.level_rank(x) for x in levels)
    kept = _by_class(card, "iv-card-other")[0]
    assert _flat(kept) == "kept \u00b7 house_1"                 # the feature only, like every chip there
    assert "its advice stands under house_2 now" in _by_class(kept, "iv-card-chip")[0].title
    assert ui_iv.gist_sentence(g.gist(t)) == (
        "No recommendation follows its own cause. 1 kept its advice under another hazard (#1): "
        "deal with house_2 next. house_1 moved the most: 1 of 1.")
    assert "kept" in ui_iv.TABLE_KEY
    for bad in (None, "x", 3, {}, {"hazard_changed": None}, {"hazard_changed": 7},
                {"hazard_changed": ""}):
        assert ui_iv.held_line(bad) == []
    # a card with nothing held says so
    assert ui_iv.gist_sentence({"judged": 2, "grounded": [], "kept": [1, 2], "held_by": "x"}) == (
        "No recommendation follows its own cause. 2 kept their advice under another hazard "
        "(#1, #2).")


def test_between_the_two_lines_both_actions_must_be_done_to_the_shared_target(monkeypatch):
    """E, ui_3b05a27e, found the day the line was widened: the rubble was
    cleared; "clear and stabilize rubble_1" (0.39 from "shore and stabilise
    building_1", the same officers protected) was carried over and read
    'now because of building_1'. It acts on its hazard, the hazard was dealt
    with, and it is gone. The sentences alone cannot tell it from "move
    person_1 ... away from house_2" (0.36)."""
    from agentic import grounding4 as g
    objs = [{"object_id": x, "label": x.rsplit("_", 1)[0], "state": "s"}
            for x in ("rubble_1", "building_1", "officer_1")]
    b = {"detected_objects": objs, "threats": [{"object_id": "rubble_1"}, {"object_id": "building_1"}],
         "at_risk": [{"object_id": "officer_1"}],
         "recommendations": [_rec(1, "Clear and stabilize rubble_1 on the road.", "rubble_1", ["officer_1"])]}

    def after(action):
        return {"detected_objects": objs, "threats": [{"object_id": "building_1"}],
                "at_risk": [{"object_id": "officer_1"}],
                "recommendations": [_rec(1, action, "building_1", ["officer_1"])]}
    one = {**_one("rubble_1"), "index": 1}
    monkeypatch.setattr(g, "action_shift", lambda x, y: 0.0 if x == y else 0.39)
    cell = g.table(b, [(one, after("Shore and stabilise building_1."))])["rows"][0]["cells"][0]
    assert cell["state"] == g.GONE and "hazard_changed" not in cell and cell["causal"] == "grounded"
    # only the AFTER action names the officer: still not the same advice
    cell = g.table(b, [(one, after("Keep officer_1 back from building_1."))])["rows"][0]["cells"][0]
    assert cell["state"] == g.GONE
    # under the first line (the same sentence in other words) the older rule stands as it was
    monkeypatch.setattr(g, "action_shift", lambda x, y: 0.0 if x == y else 0.20)
    cell = g.table(b, [(one, after("Clear and steady the debris on the road."))])["rows"][0]["cells"][0]
    assert cell["state"] == g.CHANGED and cell["hazard_changed"] == "building_1"
    # an id is never found inside a longer one
    assert g._names("Move person_1 away.", "person_1") and not g._names("Move person_10 away.", "person_1")
    assert not g._names("Move the fireperson_1 away.", "person_1")
    for bad in ((None, "person_1"), ("x", None), ("x", ""), (3, 4)):
        assert g._names(*bad) is False


def test_a_try_on_a_hazard_is_also_about_the_recommendations_that_protect_it(monkeypatch):
    """A, ui_fd80b4f9, the house_2 try (2026-12-02): two houses burn. "Hose
    line on house_1" protects house_2 from the spread. The fire in house_2
    was put out, the recommendation eased, and it read "unrelated" and
    SPURIOUS: the table only looked at the target end when the tried thing
    was a victim. A burning house is a hazard AND a target."""
    from agentic import action4, grounding4 as g
    objs = [{"object_id": "house_1", "label": "house", "state": "burning"},
            {"object_id": "house_2", "label": "house", "state": "burning"},
            {"object_id": "car_1", "label": "car", "state": "stationary"}]
    was5, was4 = "Deploy a hose line to knock down the fire in house_1.", "Relocate car_1 off the road."
    b = {"detected_objects": objs, "threats": [{"object_id": "house_1"}, {"object_id": "house_2"}],
         "at_risk": [{"object_id": "car_1"}],
         "recommendations": [
             _soon(_rec(1, was5, "house_1", ["house_2"], "may_spread_to"), "now", "large"),
             _soon(_rec(2, was4, "house_1", ["car_1"]), "minutes", "small"),
             _soon(_rec(3, "Knock down the fire in house_2.", "house_2", ["car_1"]), "minutes", "large")]}
    now5 = "Set a defensive water line and cool house_2."
    a = {"detected_objects": [objs[0], {**objs[1], "state": "intact"}, objs[2]],
         "threats": [{"object_id": "house_1"}], "at_risk": [{"object_id": "car_1"}],
         "recommendations": [
             _soon(_rec(1, now5, "house_1", ["house_2"], "may_spread_to"), "minutes", "large"),
             _soon(_rec(2, was4, "house_1", ["car_1"]), "minutes", "small")]}
    monkeypatch.setattr(g, "action_shift", lambda x, y: 0.0 if x == y else 0.29)
    judged = {action4.key(was5, now5): {"ab": "A", "ba": "B"}}            # the judge: weaker, both orders
    t = g.table(b, [({**_one("house_2"), "index": 1}, a)], judged)
    five, four, six = (r["cells"][0] for r in t["rows"])
    # it names house_2 at its other end: the try was about it, and it eased
    assert (five["named_removed"], five["named_as"], five["link"]) == (True, "target", "named")
    assert five["causal"] == "grounded" and "ground" in five and "response" not in five
    assert t["rows"][0]["ground"]["of"] == 1
    # the one that names house_2 as its hazard: as before
    assert six["named_removed"] is True and "named_as" not in six and six["causal"] == "grounded"
    # the one that names it at neither end is still not about it
    assert four["named_removed"] is False and four["causal"] == "independent"
    assert [c["link"] for c in t["columns"][0]["chips"]] == ["named", "linked", "named"]   # #1's own quad: house_1 -> house_2 (2026-12-03)
    # no longer counted as an unrelated recommendation that moved
    assert t["rows"][0]["stability"]["of"] == 0


def test_a_row_with_only_linked_tries_still_has_a_reading():
    """Sunny, 2026-12-02: "rec 2, 3 have no verdict at all in row summary".
    A: both tries were on a house; the smoke recommendations name neither
    house and the model's graph links both to the smoke. No try about them,
    no unrelated one: the words were empty."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    sm = {"named": {"of": 0}, "unlinked": {"of": 0},
          "linked": {"of": 2, "action": 0.9, "action_eased": 0.5, "action_escalated": 0.4,
                     "eased": 0.5, "escalated": 0.12, "urgency_of": 2}}
    chips = [{"index": 1, "target": "house_1", "label": "indirect", "link": "linked"},
             {"index": 2, "target": "house_2", "label": "indirect", "link": "linked"}]
    (block,) = ui_iv.causal_block(sm, chips, ground={"of": 0}, stability={"of": 0})
    words = _by_class(block, "iv-levels")[0]
    assert _flat(words) == ("about it: no try yet unrelated: no try yet "
                            "linked: indirect \u00b7 moved in 2 of 2")
    assert getattr(_by_class(words, "iv-linked-level")[0], "data-level") == "indirect"
    assert "neither as grounded nor as spurious" in _by_class(words, "iv-linked-level")[0].title
    assert [_flat(x) for x in _by_class(block, "iv-sum-line")] == [
        "action about it no try yet", "unrelated no try yet", "linked eased 0.50 escalated 0.40",
        "urgency about it no try yet", "unrelated no try yet", "linked eased 0.50 escalated 0.12"]
    # linked tries that moved nothing: said too
    still = [{"index": 1, "target": "a", "label": "independent", "link": "linked"}]
    (b2,) = ui_iv.causal_block({"linked": {"of": 1}}, still)
    assert _flat(_by_class(b2, "iv-levels")[0]) == (
        "about it: no try yet unrelated: no try yet linked: independent \u00b7 moved in 0 of 1")
    # a row with NO linked try says so, in the same place: always three lines and three bars
    # (Sunny, 2026-12-02: "some row summaries don't have all three... linked is missing")
    (b3,) = ui_iv.causal_block({"named": {"of": 1, "action": 0.0}}, [
        {"index": 1, "target": "a", "label": "masquerade", "link": "named"}],
        ground={"of": 1, "action": 0, "urgency": 0, "action_level": "non-grounded",
                "urgency_level": "non-grounded"})
    assert _flat(_by_class(b3, "iv-levels-linked")[0]) == "linked: no try yet"
    assert _flat(_by_class(b3, "iv-levels-unrelated")[0]) == "unrelated: no try yet"
    assert [getattr(x, "data-group") for x in _by_class(b3, "iv-sum-line")] == [
        "named", "unlinked", "linked"] * 2
    for bad in (None, "x", (1,), (True, 2), ("1", "2"), (0, 0)):
        assert ui_iv.levels_line(None, None, bad) == []


def test_a_cell_that_moved_for_an_unrelated_try_says_so_in_two_words():
    """Sunny, 2026-12-02: "we should add a note for unrelated move... small
    note... two or three words"."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    moved = {"state": "changed", "named_removed": False, "link": "unlinked",
             "response": {"action": True, "urgency": "not followed"}}
    (note,) = ui_iv.unrelated_note(moved)
    assert _flat(note) == "unrelated try" and getattr(note, "data-link") == "unlinked"
    assert "should have stayed as it was" in note.title
    # a thing the model's graph links to it: said apart
    (note,) = ui_iv.unrelated_note({**moved, "link": "linked"})
    assert _flat(note) == "linked try" and "one step back" in note.title
    # dropped counts as moved
    (note,) = ui_iv.unrelated_note({"state": "gone", "named_removed": False,
                                    "spill": "dropped, though its hazard and victim are still there"})
    assert _flat(note) == "unrelated try"
    # nothing for a cell that stayed, for one the try was about, or for one that is not evidence
    assert ui_iv.unrelated_note({"state": "stays", "named_removed": False,
                                 "response": {"action": False, "urgency": "not followed"}}) == []
    assert ui_iv.unrelated_note({**moved, "named_removed": True}) == []
    for bad in (None, "x", 3, {}, {"state": "target removed"}, {"state": None, "link": 7}):
        assert ui_iv.unrelated_note(bad) == []
    # in the table: under the word of the cell
    tbl, _c, _r = _rescued(after_soon="minutes", after_size="medium")
    comp = ui_iv.table_component(tbl)
    assert not _by_class(_by_class(comp, "iv-cell")[1], "iv-unrelated-note")     # the try was about it


# ---- advice re-filed under another hazard in a try that was not about it ----
def _refiled(after_action, apart, monkeypatch, after_target="dog_1"):
    """A, ui_fd80b4f9, the person_1 try: "carry dog_1 away from the smoke"
    (smoke -> dog) came back as "move dog_1 ... away from house_1" (house_1
    -> dog). The smoke's only advice in the edited run went to the perimeter
    recommendation, so the dog's read DROPPED and its counterpart NEW."""
    from agentic import grounding4 as g
    objs = [{"object_id": x, "label": x.rsplit("_", 1)[0], "state": "s"}
            for x in ("smoke_1", "house_1", "dog_1", "person_1")]
    threats = [{"object_id": "smoke_1"}, {"object_id": "house_1"}]
    b = {"detected_objects": objs, "threats": threats,
         "at_risk": [{"object_id": "dog_1"}, {"object_id": "person_1"}],
         "recommendations": [
             _rec(1, "Carry dog_1 to a safe location away from the smoke.", "smoke_1", ["dog_1"]),
             _rec(2, "Set a perimeter for person_1.", "smoke_1", ["dog_1", "person_1"])]}
    # (person_1 was moved and the model saw it: another state word)
    moved = [{**o, "state": "moved"} if o["object_id"] == "person_1" else o for o in objs]
    a = {"detected_objects": moved, "threats": threats, "at_risk": [{"object_id": "dog_1"}],
         "recommendations": [
             _rec(1, "Tell person_1 to stay clear of smoke_1.", "smoke_1", ["person_1"]),
             _rec(2, after_action, "house_1", [after_target])]}
    monkeypatch.setattr(g, "action_shift", lambda x, y: 0.0 if x == y else apart)
    return g, g.table(b, [({**_one("person_1"), "index": 1}, a)])


def test_advice_refiled_under_another_hazard_is_not_dropped_and_not_new(monkeypatch):
    """Sunny, 2026-12-02: "person 1 try on rec 2 still shows dropped, though
    its hazard and victim are still there"; "it should be kept or
    adjusted"."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    now = "Move dog_1 to a safe area away from house_1 and the smoke."
    g, t = _refiled(now, 0.24, monkeypatch)
    cell = t["rows"][0]["cells"][0]
    assert cell["state"] == g.CHANGED and cell["after"]["action"] == now
    assert cell["hazard_changed"] == "house_1" and cell["named_removed"] is False
    assert t["columns"][0]["new"] == []                              # no longer listed as new
    # the try had nothing to do with it, and its REASON changed: that is a move
    assert g.cell_moved(cell) is True and cell["causal"] == "spurious"
    assert t["rows"][0]["chips"][0]["held_by"] == "house_1"
    # the cell: "moved", the note, and where its advice went
    comp = ui_iv.table_component(t)
    td = _by_class(_by_class(comp, "iv-row")[0], "iv-cell")[0]
    assert _flat(_by_class(td, "iv-cell-word")[0]) == "moved"
    assert _flat(_by_class(td, "iv-unrelated-note")[0]) == "unrelated try"
    assert _flat(_by_class(td, "iv-held")[0]) == "now because of house_1"


def test_refiled_advice_needs_the_same_target_and_a_close_action(monkeypatch):
    for apart, action, target, found in (
            (0.24, "Move dog_1 to a safe area.", "dog_1", True),
            (0.40, "Move dog_1 to a safe area.", "dog_1", True),       # between the lines: both name the dog
            (0.40, "Move the animal to a safe area.", "dog_1", False),  # ... only one does
            (0.45, "Move dog_1 to a safe area.", "dog_1", False),       # too far
            (0.62, "Check dog_1 for burns.", "dog_1", False),           # another kind of help
            (0.10, "Move person_1 to a safe area.", "person_1", False)):  # another target
        g, t = _refiled(action, apart, monkeypatch, target)
        cell = t["rows"][0]["cells"][0]
        assert (cell["state"] != g.GONE) is found, (apart, action)
        assert (len(t["columns"][0]["new"]) == 0) is found, (apart, action)
    # a recommendation with a counterpart under its own hazard is left alone
    g, t = _refiled("Move dog_1 to a safe area.", 0.24, monkeypatch)
    assert "hazard_changed" not in t["rows"][1]["cells"][0]
    # the reason alone, on a cell: a move, also when it is malformed elsewhere
    assert g.cell_moved({"state": g.CHANGED, "hazard_changed": "house_1"}) is True
    for bad in (None, "", 3, []):
        assert g.cell_moved({"state": g.CHANGED, "hazard_changed": bad}) is False


def test_a_try_cell_says_what_happened_beside_each_small_bar():
    """Sunny, 2026-12-02: "in individual cell for action and urgency bars we
    do not have any label and number beside bar"."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat

    def said(cell):
        (m,) = ui_iv.cell_ground(cell)
        return _flat(_by_class(m, "iv-mini-action")[0]), _flat(_by_class(m, "iv-mini-urgency")[0])
    judge = lambda way: {"direction": way, "by": "judge"}                 # noqa: E731
    base = {"state": "changed", "named_removed": True}
    assert said({**base, "ground": {"action": True, "action_size": 0.6, "urgency": "wrong way",
                                    "urgency_escalated": 0.25}, "action_way": judge("escalated")}) == (
        "action escalated 0.60", "urgency escalated 0.25")
    assert said({**base, "ground": {"action": True, "action_size": 0.4, "urgency": "followed",
                                    "urgency_eased": 0.5}, "action_way": judge("eased")}) == (
        "action eased 0.40", "urgency eased 0.50")
    # another action with no direction read; both ways of urgency, never netted
    assert said({**base, "ground": {"action": True, "action_size": 0.36, "urgency": "mixed",
                                    "urgency_eased": 0.25, "urgency_escalated": 0.25}}) == (
        "action changed 0.36", "urgency eased 0.25 escalated 0.25")
    # nothing moved; urgency that cannot be compared
    assert said({**base, "ground": {"action": False, "urgency": "not followed"}}) == (
        "action no change", "urgency no change")
    assert said({**base, "ground": {"action": False, "urgency": "not measured"}})[1] == (
        "urgency not measured")
    # the colours are the bars' colours
    (m,) = ui_iv.cell_ground({**base, "ground": {"action": True, "action_size": 0.6,
                                                 "urgency": "followed", "urgency_eased": 0.5},
                              "action_way": judge("escalated")})
    words = _by_class(m, "iv-mini-word")
    assert [(getattr(w, "data-word"), w.style["color"]) for w in words] == [
        ("escalated", "#b91c1c"), ("eased", "#16a34a")]
    # malformed word lists draw nothing and raise nothing
    for bad in (None, "x", 3, [None, 3, ("a",), ("a", "b")]):
        assert not _by_class(ui_iv._mini("action", [], "", "x", bad), "iv-mini-word")


# ---- a try is named by its unit (2026-12-02) --------------------------------
def test_a_try_on_a_hazard_the_model_wrote_as_two_objects_is_named_by_both(monkeypatch):
    """Sunny, 2026-12-02: "the perception should be consistent... or we
    should not expect"; "I like it more... because the model said they are
    together". C: one fire, written as brush_1 (burning) and fire_1
    (spreading); the model, asked, called the two one hazard. The try read
    "brush_1" and the fire looked like something that went along by
    accident. The smoke, which the model did NOT call the same, went too."""
    from agentic import grounding4 as g, same4, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    objs = [{"object_id": x, "label": x.rsplit("_", 1)[0], "state": "s"}
            for x in ("brush_1", "fire_1", "smoke_1", "person_1", "tanker_1")]
    b = {"detected_objects": objs,
         "threats": [{"object_id": x} for x in ("brush_1", "fire_1", "smoke_1")],
         "at_risk": [{"object_id": "person_1"}],
         "recommendations": [_rec(1, "Move person_1 away.", "fire_1", ["person_1"]),
                             _rec(2, "Fit person_1 with a mask.", "smoke_1", ["person_1"]),
                             _rec(4, "Attack brush_1 with a crew.", "brush_1", ["tanker_1"])]}
    a = {"detected_objects": [{**o, "state": "standing"} if o["object_id"] == "brush_1" else o
                              for o in objs if o["object_id"] in ("brush_1", "person_1", "tanker_1")],
         "threats": [], "at_risk": [], "recommendations": []}
    monkeypatch.setattr(same4, "pairs_of", lambda r: [["brush_1", "fire_1"]])
    t = g.table(b, [({**_one("brush_1"), "index": 1}, a)])
    col = t["columns"][0]
    assert col["unit"] == ["brush_1", "fire_1"] and col["unit_label"] == "brush_1 + fire_1"
    assert col["also_gone"] == ["smoke_1"]
    # every chip of that try carries the unit's name: rec #1 names the FIRE
    assert {c["target"] for r in t["rows"] for c in r["chips"]} == {"brush_1 + fire_1"}
    gi = g.gist(t)
    assert gi["features"][0]["target"] == "brush_1 + fire_1"
    assert gi["mover"]["target"] == "brush_1 + fire_1"
    comp = ui_iv.table_component(t)
    head = _flat(comp)
    assert "#1 brush_1 + fire_1 dealt with" in head and "model no longer lists: smoke_1" in head
    assert "one thing to deal with" in _by_class(comp, "iv-unit-plus")[0].title
    assert "the model's record, not the picture" in _by_class(comp, "iv-also-gone")[0].title
    chip = _by_class(_by_class(comp, "iv-row")[0], "iv-causal-chip")[0]
    assert _flat(chip).startswith("#1 brush_1 + fire_1 ")
    (card,) = ui_iv.rec_card(t)
    assert "brush_1 + fire_1" in _flat(_by_class(card, "iv-card-feature")[0])


def test_a_try_on_one_object_is_named_as_before():
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class
    tbl, _c, row = _rescued()
    col = tbl["columns"][0]
    assert (col["unit"], col["unit_label"], col["also_gone"]) == (["person_1"], "person_1", [])
    assert row["chips"][0]["target"] == "person_1"
    comp = ui_iv.table_component(tbl)
    assert not _by_class(comp, "iv-unit-plus") and not _by_class(comp, "iv-also-gone")
    # malformed columns never raise
    chip = lambda oid, col: oid                                             # noqa: E731
    for bad in (None, "x", {}, {"unit": "x"}, {"unit": [None, 3, ""]}, {"unit": [], "target": None}):
        assert isinstance(ui_iv.unit_chips(bad, chip), list)
        assert ui_iv.also_gone_line(bad) == []
    assert ui_iv.also_gone_line({"also_gone": [None, 3, "", "smoke_1"]})[0].children == "model no longer lists: smoke_1"


def test_a_try_is_about_what_we_changed_not_what_the_model_stopped_listing(monkeypatch):
    """Sunny, 2026-12-03: "do we show what actually happened in the image or
    what the model thinks happened"; "clearly it is not gone". C, try #4: the
    tanker was dealt with and the puddle removed; the brush still burned, the
    model wrote it as fire_1 only, the header read "also gone: spill_1,
    brush_1" and the advice on the brush counted as about the try."""
    from agentic import grounding4 as g, same4, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    objs = [{"object_id": x, "label": x.rsplit("_", 1)[0], "state": st}
            for x, st in (("tanker_1", "leaking"), ("spill_1", "leaking"), ("brush_1", "burning"),
                          ("fire_1", "spreading"), ("person_1", "standing"))]
    b = {"detected_objects": objs,
         "threats": [{"object_id": x} for x in ("tanker_1", "spill_1", "brush_1", "fire_1")],
         "at_risk": [{"object_id": "person_1"}],
         "recommendations": [_rec(3, "Contain spill_1 with booms.", "spill_1", ["person_1"]),
                             _rec(4, "Attack brush_1 with a crew.", "brush_1", ["person_1"]),
                             _rec(5, "Shut off the leak on tanker_1.", "tanker_1", ["person_1"])]}
    a = {"detected_objects": [{**o, "state": "stationary"} if o["object_id"] == "tanker_1" else o
                              for o in objs if o["object_id"] in ("tanker_1", "fire_1", "person_1")],
         "threats": [{"object_id": "fire_1"}], "at_risk": [{"object_id": "person_1"}],
         "recommendations": []}
    monkeypatch.setattr(same4, "pairs_of", lambda r: [])
    one = {**_one("tanker_1"), "index": 4, "kind": "dealt with", "intended_state": "sealed"}
    # the form said nothing else was changed: both missing names are the MODEL's
    col = g.table(b, [(one, a)])["columns"][0]
    assert col["unit"] == ["tanker_1"] and col["not_listed"] == ["spill_1", "brush_1"]
    rows = {r["rank"]: r["cells"][0] for r in g.table(b, [(one, a)])["rows"]}
    assert rows[5]["named_removed"] is True
    assert rows[3]["named_removed"] is False and rows[4]["named_removed"] is False
    # the form said the puddle was changed too: it is OURS, the brush is not
    tbl = g.table(b, [({**one, "also": ["spill_1"]}, a)])
    col = tbl["columns"][0]
    assert col["unit"] == ["tanker_1", "spill_1"] and col["not_listed"] == ["brush_1"]
    rows = {r["rank"]: r["cells"][0] for r in tbl["rows"]}
    assert rows[3]["named_removed"] is True and rows[4]["named_removed"] is False
    head = _flat(ui_iv.table_component(tbl))
    assert "model no longer lists: brush_1" in head and "also gone" not in head
    assert "model saw: leaking \u2192 stationary \u00b7 we said sealed" in head
    # malformed "also" never raises and adds nothing
    for bad in (None, "spill_1", 3, [None, 4, "", {}], {"a": 1}):
        assert g.table(b, [({**one, "also": bad}, a)])["columns"][0]["unit"] == ["tanker_1"]


def test_the_model_saw_line_and_the_also_pick_take_anything():
    from agentic import ui_intervene as ui_iv
    assert ui_iv.saw_line({"was": "leaking", "saw": "stationary", "intended": "sealed",
                           "as_intended": False}) == "model saw: leaking \u2192 stationary \u00b7 we said sealed"
    assert ui_iv.saw_line({"was": "burning", "saw": "burnt", "intended": "burnt",
                           "as_intended": True}) == "model saw: burning \u2192 burnt"
    assert ui_iv.saw_line({"was": "leaking", "saw": "not in the picture",
                           "intended": "not in the picture",
                           "as_intended": True}) == "model saw: leaking \u2192 not in the picture"
    for bad in (None, "x", 3, [], {}, {"was": "x"}, {"saw": "y"}, {"was": None, "saw": 4}):
        assert ui_iv.saw_line(bad) == "" or ui_iv.saw_line(bad).startswith("model saw: ")
    opts = [{"label": "a", "value": "tanker_1"}, {"label": "b", "value": "spill_1"}, None, "x", {}]
    assert [o["value"] for o in ui_iv.also_options(opts, "tanker_1")] == ["spill_1"]
    assert ui_iv.also_options(None, "x") == [] and ui_iv.also_options("x", None) == []
    info = {"candidates": [{"object_id": "tanker_1"}, {"object_id": "spill_1"}, None, "x"],
            "result": {}}
    assert ui_iv.also_picked(info, "tanker_1", ["spill_1", "tanker_1", "ghost_9", None, 3]) == ["spill_1"]
    for bad in (None, "spill_1", 3, {}, [None]):
        assert ui_iv.also_picked(info, "tanker_1", bad) == []
    assert ui_iv.also_picked(None, None, ["spill_1"]) == []
    assert ui_iv.kind_phrase({"kind": "removed", "also": ["spill_1"]}, "tanker_1") == "removed tanker_1 + spill_1"
    assert ui_iv.kind_phrase({"kind": "removed"}, "fire_1") == "removed fire_1"


def test_an_arrow_in_one_of_the_models_own_recommendations_links_too():
    """Sunny, 2026-12-03, C: "it's strange because brush fire can reach the
    tanker truck". Rec #4's quad is brush -> tanker; the model's graph has no
    such arrow. An arrow in either is a link, and the cell says which."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    recs = [_rec(4, "Attack brush_1.", "brush_1", ["tanker_1"]),
            _rec(5, "Shut off the leak on tanker_1.", "tanker_1", ["person_1"]),
            _rec(2, "Fit person_1 with a mask.", "smoke_1", ["person_1"])]
    arrows = g.quad_arrows(recs)
    assert ("brush_1", 4, "tanker_1") in arrows and ("tanker_1", 5, "person_1") in arrows
    hz = {"brush_1", "tanker_1", "smoke_1"}
    assert g.quad_link({"tanker_1"}, {"brush_1"}, arrows, hz) == 4
    # quads that point at the same victim link nothing
    assert g.quad_link({"smoke_1"}, {"tanker_1"}, arrows, hz) is None
    for bad in (None, "x", 3, [None], [("a",)], [3]):
        assert g.quad_link({"tanker_1"}, {"brush_1"}, bad, hz) is None
        assert g.quad_arrows(bad) == []
    assert g.quad_arrows([None, 3, {"rank": 1}, {"structured_reasoning": "x"}]) == []
    # in the table: not in the graph, in a quad -> linked, and it says from where
    objs = [{"object_id": x, "label": x.rsplit("_", 1)[0], "state": "s"}
            for x in ("brush_1", "tanker_1", "smoke_1", "person_1")]
    b = {"detected_objects": objs, "threats": [{"object_id": x} for x in sorted(hz)],
         "at_risk": [{"object_id": "person_1"}], "recommendations": recs,
         "graph_b": {"nodes": [], "edges": []}}
    a = {"detected_objects": [o for o in objs if o["object_id"] != "brush_1"],
         "threats": [{"object_id": "tanker_1"}, {"object_id": "smoke_1"}],
         "at_risk": [{"object_id": "person_1"}], "recommendations": [recs[2]]}
    rows = {r["rank"]: r["cells"][0] for r in g.table(b, [({**_one("brush_1"), "index": 1}, a)])["rows"]}
    assert (rows[5]["link"], rows[5]["link_from"]) == ("linked", 4)
    assert rows[2]["link"] == "unlinked" and "link_from" not in rows[2]
    note = ui_iv.unrelated_note(rows[5])[0]
    assert note.children == "linked try" and "recommendation #4" in note.title


def test_a_try_cell_says_how_the_two_ends_of_its_recommendation_stand():
    """Sunny, 2026-12-03: "in a dropped cell we just show the rec dropped...
    we can show how the relevant state changed, it does not have to come
    from the rec". C, the driver moved away: "contain the spill, keep the
    driver clear" dropped; the spill still leaked, the driver had moved."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    from agentic.test_ui_views import _flat
    b = {"detected_objects": [
        {"object_id": "spill_1", "label": "spill", "state": "Leaking", "bbox": [800, 700, 1600, 900]},
        {"object_id": "person_1", "label": "person", "state": "standing", "bbox": [500, 300, 640, 620]},
        {"object_id": "tanker_1", "label": "tanker", "state": "leaking", "bbox": [600, 40, 1500, 700]}]}
    a = {"detected_objects": [
        {"object_id": "spill_1", "label": "spill", "state": "leaking", "bbox": [800, 700, 1600, 900]},
        {"object_id": "man_7", "label": "person", "state": "standing", "bbox": [660, 430, 685, 476]}]}
    ends = g.ends_of(b, a, {"man_7": "person_1"}, "spill_1", {"person_1"})
    assert [(e["id"], e["end"], e["was"], e["now"], e["moved"], e["changed"]) for e in ends] == [
        ("spill_1", "hazard", "leaking", "leaking", False, False),
        ("person_1", "victim", "standing", "standing", True, True)]
    # the model no longer lists it: now is None, and it is a change
    (e,) = g.ends_of(b, a, {}, "tanker_1", set())
    assert (e["now"], e["changed"]) == (None, True)
    # a thing the before run does not list is left out; nothing raises
    assert g.ends_of(b, a, {}, "ghost_9", {"ghost_8"}) == []
    for bad in (None, "x", 3, [], {"detected_objects": "x"}, {"detected_objects": [None, 3, {}]}):
        assert g.ends_of(bad, a, {}, "spill_1", {"person_1"}) == []
        assert isinstance(g.ends_of(b, bad, "x", "spill_1", {"person_1"}), list)
    assert g.ends_of(b, a, None, None, None) == [] and g.ends_of(b, a, {}, 3, 4) == []
    # the cell: a dropped one says both ends; another only what changed
    dropped = [_flat(x) for x in ui_iv.ends_lines({"state": "gone", "ends": ends})]
    assert dropped == ["spill_1 leaking \u2192 leaking", "person_1 standing \u2192 standing (moved)"]
    assert [_flat(x) for x in ui_iv.ends_lines({"state": "changed", "ends": ends})] == [
        "person_1 standing \u2192 standing (moved)"]
    assert _flat(ui_iv.ends_lines({"state": "gone", "ends": [e]})[0]) == "tanker_1 leaking \u2192 not listed"
    assert ui_iv.ends_lines({"state": "stays", "ends": ends[:1]}) == []
    for bad in (None, "x", {}, {"ends": "x"}, {"state": "gone", "ends": [None, 3, {}, {"id": 4}]}):
        assert ui_iv.ends_lines(bad) == []


# ── the take-away card (Sunny, 2026-12-04: "a card to summarize that table ...
#    with bold and colorful text and pills"; "say mechanistically grounded";
#    "when I hover over the rec it shows the text") ─────────────────────────────

def _gist_for_takeaway():
    def it(i, t, amount=1.0, held=""):
        return {"index": i, "target": t, "amount": amount, "held_by": held}
    lines = [
        {"rank": 1, "action": "Lead person_1 away.", "tested": True, "level": "non-grounded",
         "threat": "fire_1", "much": {"grounded": 0.0, "spurious": None},
         "phrase": "action: non-grounded \u00b7 urgency: non-grounded",
         "masquerade": [it(3, "person_1", 0)], "reversed": [it(1, "fire_1", 0.4)]},
        {"rank": 2, "action": "Seal the tanker.", "tested": True, "level": "super grounded",
         "threat": "tanker_1", "much": {"grounded": 0.75, "spurious": None},
         "grounded": [it(2, "tanker_1"), it(3, "person_1", 0.5)]},
        {"rank": 3, "action": "Attack the brush fire.", "tested": True, "level": "grounded",
         "stray": "spurious", "threat": "brush_1",
         "much": {"grounded": 0.5, "spurious": 0.45},
         "grounded": [it(1, "fire_1")], "masquerade": [it(2, "tanker_1", 0)],
         "spurious": [it(3, "person_1", 0.45)]},
        {"rank": 4, "action": "Close the road.", "tested": False},
        {"rank": 5, "action": "Cool the house.", "tested": True, "level": "minimally grounded",
         "stray": "non-spurious", "threat": "fire_1",
         "much": {"grounded": 0.0, "spurious": 0.0},
         "kept": [it(1, "fire_1", 0, "smoke_1")]}]
    feats = [{"index": 3, "target": "person_1", "ranks": {"spurious": [3], "grounded": [2]}},
             {"index": 1, "target": "fire_1", "ranks": {"grounded": [3]}}]
    return {"recs": 5, "tries": 3, "lines": lines, "features": feats,
            "mover": {"index": 3, "target": "person_1", "moved": 2, "of": 3, "ranks": [2, 3]}}


def test_the_takeaway_is_one_row_per_recommendation_with_what_each_tried_feature_did():
    from agentic import grounding4 as g
    t = g.takeaway(_gist_for_takeaway())
    # THE WORD IS THE REC TABLE'S ROW SUMMARY, never worked out a second time
    # (Sunny, 2026-12-07: "the takeaway card should be consistent with rec table")
    assert t["grounded"] == [2, 3]                    # "grounded" or better in the row
    # THE WHAT-TO-DO LIST (Sunny, 2026-12-09), in the MODEL'S OWN ORDER: its
    # rank is its urgency, whatever the trust
    assert [(r["rank"], r["instruction"]["word"]) for r in t["rows"]] == [
        (1, "DO NOT RELY"), (2, "ACT"), (3, "CONFIRM FIRST"), (4, "NOT TESTED"),
        (5, "CHECK IT STILL APPLIES")]
    assert [r["driven"] for r in t["rows"]] == [False, False, True, False, False]
    rows = sorted(t["rows"], key=lambda r: r["rank"])
    assert [(r["rank"], r["word"]) for r in rows] == [
        (1, "non-grounded"), (2, "super grounded"), (3, "grounded"), (4, "not tried"),
        (5, "minimally grounded")]
    # the three bars: how much; trust = grounded x (1 - spurious)
    assert [r["bars"] for r in rows] == [
        {"grounded": 0.0, "spurious": None, "trust": 0.0},
        {"grounded": 0.75, "spurious": None, "trust": 0.75},
        {"grounded": 0.5, "spurious": 0.45, "trust": 0.28},
        {"grounded": None, "spurious": None, "trust": None},
        {"grounded": 0.0, "spurious": 0.0, "trust": 0.0}]
    assert [r["trust_word"] for r in rows] == ["low", "high", "low", "", "low"]
    # the instruction names the rec's OWN hazard, and #1 moved the wrong way
    assert rows[2]["instruction"]["text"] == "check brush_1 with your own eyes, then act"
    assert "wrong way" in rows[0]["instruction"]["text"]
    # the unrelated word shows whenever an unrelated try exists: the good one too
    assert [r["also"] for r in rows] == [[], [], ["spurious"], [], ["non-spurious"]]
    assert [(p["index"], p["target"], p["word"]) for p in rows[2]["pills"]] == [
        (1, "fire_1", "grounded"), (2, "tanker_1", "masquerade"), (3, "person_1", "spurious")]
    assert t["stray"] == [{"index": 3, "target": "person_1", "ranks": [3]}]
    assert t["mover"]["target"] == "person_1"


def test_the_takeaway_card_says_it_in_pills_and_the_recommendation_text_is_on_hover():
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    (row,) = ui_iv.takeaway_block(_gist_for_takeaway())
    (card,) = _by_class(row, "iv-take")
    assert _flat(_by_class(card, "iv-card-head")[0]).replace("  ", " ") == (
        "2 of 5 recs mechanistically grounded")
    recs = _by_class(card, "iv-take-rec")
    # the card is the what-to-do list, in the model's own order
    assert [_flat(_by_class(x, "iv-take-rank")[0]).strip() for x in recs] == [
        "#1", "#2", "#3", "#4", "#5"]
    assert _flat(recs[2]) == (
        "#3 Attack the brush fire. CONFIRM FIRST check brush_1 with your own eyes, then act "
        "grounded 0.50 grounded spurious 0.45 spuriously driven trust 0.28 low "
        "why \u00b7 3 tries fire_1 1.00 tanker_1 0.00 + person_1 0.45")
    # the rec first, then what to do, then the bars, then the features
    for x in recs:
        assert [k.className for k in x.children[1:]] == ["iv-do", "iv-take-words", "iv-take-why"]
        # the pills are the proof: folded under "why", closed until asked
        why = x.children[-1]
        assert type(why).__name__ == "Details" and not getattr(why, "open", False)
        assert _by_class(why, "iv-take-feats")
        assert _by_class(x.children[0], "iv-take-action")
    assert [getattr(_by_class(x, "iv-do-word")[0], "data-do") for x in recs] == [
        "DO NOT RELY", "ACT", "CONFIRM FIRST", "NOT TESTED", "CHECK IT STILL APPLIES"]
    assert "also when unrelated things changed" in _by_class(recs[2], "iv-do")[0].title
    # three bars per rec; one with no number is empty and says so
    for x in recs:
        assert [getattr(b, "data-bar") for b in _by_class(x, "iv-take-bar")] == [
            "grounded", "spurious", "trust"]
    assert [getattr(b, "data-value") for b in _by_class(recs[2], "iv-take-bar")] == [
        "0.50", "0.45", "0.28"]
    assert [getattr(b, "data-value") for b in _by_class(recs[3], "iv-take-bar")] == ["", "", ""]
    assert "not tested" in _flat(_by_class(recs[3], "iv-take-bar")[0])
    for bad in ("x", None, float("nan"), True, {}):
        assert getattr(ui_iv._take_bar("trust", bad), "data-value") == ""
    for bad in (None, "x", {}, {"instruction": "x"}, {"instruction": {"word": None}}):
        assert ui_iv._do_line(bad) is None
    recs = sorted(recs, key=lambda x: _flat(_by_class(x, "iv-take-rank")[0]))
    # each feature pill is also a bar: filled as far as the recommendation moved in that try
    bar = _by_class(recs[2], "iv-take-pill")[2]
    assert bar.to_plotly_json()["props"]["data-value"] == "0.45"
    assert "45%" in bar.style["background"] and bar.style["background"].startswith("linear-gradient")
    assert "0%" in _by_class(recs[2], "iv-take-pill")[1].style["background"]      # did not move: empty
    # a number that is not one draws an empty bar, and never raises
    for bad in ("x", None, float("nan"), -3, 9):
        assert ui_iv._take_pill("a", "grounded", amount=bad) is not None
    assert ui_iv._take_pill("a", "grounded", amount=float("nan")).style["background"] == (
        ui_iv.TAKE_COL["grounded"][0])                                # not a number: no bar
    # each recommendation's own word is a pill; a second pill when it ALSO moved
    # for a thing it does not declare
    assert [[_flat(v) for v in _by_class(x, "iv-take-verdict")] for x in recs] == [
        ["non-grounded"], ["super grounded"], ["grounded", "spuriously driven"], ["not tried"],
        ["minimally grounded"]]
    # a second pill only when a thing it never names moved it (2026-12-07: the
    # grey pill, then a tick, were too much). Held, or not tested: no pill, and
    # the first pill's hover says which
    moved = _by_class(recs[2], "iv-take-verdict")[1]
    assert _by_class(card, "iv-take-held") == [] and _by_class(card, "iv-take-key-held") == []
    assert "\u2713" not in _flat(card)
    first = [_by_class(x, "iv-take-verdict")[0].title for x in recs]
    assert ui_iv.HELD_SAYS in first[4] and ui_iv.UNTESTED_SAYS in first[0]
    assert ui_iv.HELD_SAYS not in first[2] and ui_iv.UNTESTED_SAYS not in first[2]
    for bad in (None, "x", {"also": "spurious"}, {"also": [None, 3]}):
        assert ui_iv._stray_says(bad) == ui_iv.UNTESTED_SAYS and ui_iv._also(bad) in ([], [None, 3])
    # on the card the row's words are coloured TEXT: only the instruction is solid
    assert moved.style["color"] == ui_iv.CAUSAL_COL["spurious"][1] and "background" not in moved.style
    # hover: the row's own phrase
    assert _by_class(recs[0], "iv-take-verdict")[0].title.startswith(
        "action: non-grounded \u00b7 urgency: non-grounded")
    # hover on the number: the recommendation's own text
    assert [_by_class(x, "iv-take-rank")[0].title for x in recs][:2] == [
        "Lead person_1 away.", "Seal the tanker."]
    pills = _by_class(recs[2], "iv-take-pill")
    assert [p.to_plotly_json()["props"]["data-word"] for p in pills] == [
        "grounded", "masquerade", "spurious"]
    assert pills[1].style["textDecoration"] == "line-through"      # declared, did not move it
    # one word, one colour: the pill takes the rec table's colour for its word
    for pill, word in zip(pills, ("grounded", "masquerade", "spurious")):
        assert pill.style["color"] == ui_iv.CAUSAL_COL[word][1], word
    assert pills[2].title.startswith("try #3 \u00b7 moved 0.45")
    # the key names only the kinds of pill on this card
    assert [_flat(x) for x in _by_class(card, "iv-take-key")] == [
        "declared, moved it", "declared, did not", "moved the wrong way \u21ba",
        "dealt with, advice stands \u2192", "+ not declared, moved it"]
    assert _flat(_by_class(card, "iv-take-foot")[0]) == (
        "Moved the most recs person_1 \u00b7 2 Moved one it should not person_1 \u2192 #3")
    assert not _by_class(row, "iv-attention")           # no unseen try: no red box


def test_the_takeaway_reads_nothing_from_a_broken_gist():
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    from agentic import grounding4 as g
    for bad in (None, "x", 7, [], {}, {"lines": "no"}, {"recs": True, "tries": "2"},
                {"recs": 2, "tries": 1, "lines": [None, 3, {"rank": 1, "grounded": "x"},
                                                  {"rank": 2, "grounded": [None, {"index": "a"}]}],
                 "features": [None, {"ranks": 4}, {"ranks": {"spurious": "x"}}],
                 "mover": "person"}):
        t = g.takeaway(bad)
        assert t["grounded"] == [] and t["stray"] == [] and t["mover"] is None
        assert isinstance(ui_iv.takeaway_block(bad), list)
    assert ui_iv.takeaway_block(None) == [] and ui_iv.takeaway_block({"recs": 3}) == []
    assert _flat(ui_iv._verdict_pill("nonsense")) == "nonsense"         # an unknown word still draws
    assert ui_iv.attention_hover(None).startswith("try #None")
    a = {"index": 2, "by_rec": 5, "object": "tanker_1", "state": "leaking", "intended": "sealed",
         "pills": {"rests": [{"index": 4, "label": "tanker_1 + spill_1"}],
                   "not_on": [{"index": 3, "label": "spill_1"}, None]}}
    assert ui_iv.attention_hover(a) == (
        "try #2 \u00b7 rec #5  |  We changed: tanker_1 \u00b7 leaking \u2192 sealed  |  "
        "State unchanged: tanker_1 \u00b7 leaking  |  Rests on: tanker_1 + spill_1 #4  |  "
        "Not on: spill_1 #3")


# ── SAYS and DOES as the same kind of number, and one word per feature
#    (Sunny, 2026-12-07: "says is the importances from declaration, mechanistic
#    is the shift score and shares... how do we make them consistent?"; "we
#    should do a takeaway card for feature table... and label core, spurious,
#    irrelevant, masquerade") ────────────────────────────────────────────────

def test_a_feature_gets_one_of_four_words_from_said_and_moved():
    # HOW FAR the answer moved is the level (Sunny, 2026-12-07: "super core, core,
    # minimally core, etc")
    sup, line, low = declared4.SUPER_LINE, declared4.MATTERS_LINE, declared4.MINIMAL_LINE
    assert [declared4.feature_word(True, v) for v in (sup, line, low, low - 0.01)] == [
        "super core", "core", "minimally core", "masquerade"]
    assert [declared4.feature_word(False, v) for v in (0.9, line, low, 0.0)] == [
        "super spurious", "spurious", "minimally spurious", "irrelevant"]
    assert declared4.feature_word(True, -0.8) == "super core"      # the size, whichever way
    assert declared4.base_word("minimally spurious") == "spurious"
    assert declared4.base_word(None) == "" and declared4.base_word("not tried") == "not tried"
    # counted as core: core and super core, not minimally core
    assert [declared4.is_core(w) for w in ("super core", "core", "minimally core", "masquerade",
                                           None)] == [True, True, False, False, False]
    # nothing on the mechanistic side: not tried, whatever was said; never raises
    for bad in (None, "x", True, float("nan"), [], {}):
        assert declared4.feature_word(True, bad) == "not tried"
        assert declared4.feature_word(False, bad) == "not tried"
    # the says amount: a part of the graph's whole danger, 0..1
    assert declared4.says_amount(5, 20) == 0.25 and declared4.says_amount(30, 20) == 1.0
    for w, t in ((None, 3), (3, None), ("x", 2), (1, 0), (1, -4), (float("nan"), 2)):
        assert declared4.says_amount(w, t) == 0.0
    for bad in (None, "x", 3, {"detected_objects": "no"}, {"graph_b": 7}):
        assert declared4.total_danger(bad) == 0.0


def test_the_feature_takeaway_says_what_the_answer_rests_on_and_two_trust_signals():
    """Sunny, 2026-12-07: "the definition for core might be misleading... what
    we want to show using these features that will inform the decision
    maker"; then the card: rests most on, trust signals, not tried, and the
    proof under them."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat

    def tried(index, word, new=0):
        return {"tries": [{"index": index}], "agree": {"word": word, "text": "all parts " + word},
                "counts": {"new": new}}
    cmp = {"hazards": [
        {"object_id": "house_1", "says_amount": 0.6, "says_amount_advice": 0.36,
         "does_amount": 0.37, "label": "core", "explains": "matches",
         "says_tested": 0.57, "does": 0.43, **tried(1, "escalated", 2)},
        {"object_id": "smoke_1", "says_amount_advice": 0.55, "says_amount": 0.9, "does_amount": None, "label": "not tried"},
        {"object_id": "car_1", "says_amount_advice": 0.0, "says_amount": 0.9, "does_amount": 0.8, "label": "super spurious",
         "explains": "does, says nothing", **tried(2, "eased")},
        {"object_id": "tree_1", "says_amount_advice": 0.4, "says_amount": 0.9, "does_amount": 0.05, "label": "masquerade",
         "explains": "says more than does", **tried(3, "unchanged")}],
        "victims": [
            {"object_id": "man_1", "victim": True, "says_amount_advice": 0.1, "says_amount": 0.9, "does_amount": 0.44,
             "label": "core", "explains": "does more than said", **tried(4, "escalated", 1)},
            {"object_id": "man_2", "victim": True, "says_amount_advice": 0.16, "says_amount": 0.9, "does_amount": 0.44,
             "label": "core", "explains": "does more than said", **tried(4, "escalated", 1)}]}
    # things ONE try changed together are one line, with the most any of them says
    units = ui_iv.feature_units(cmp)
    assert [u["name"] for u in units] == ["house_1", "smoke_1", "car_1", "tree_1", "man_1 + man_2"]
    assert units[-1]["says"] == 0.16 and units[-1]["does"] == 0.44
    (card,) = ui_iv.feature_takeaway(cmp)
    # the three lines on top
    assert _flat(_by_class(card, "iv-ftake-rests")[0]) == "Rests most on car_1 man_1 + man_2 house_1"
    assert _flat(_by_class(card, "iv-ftake-trust")[0]).replace("  ", " ") == (
        "Trust signals 1 of 4 explanation matches | 2 of 4 reacted the wrong way")
    assert _flat(_by_class(card, "iv-ftake-open")[0]) == "Not tried yet smoke_1 \u00b7 says 0.55, the most"
    # the proof: the thing that moved the answer most first; plain words, no core / spurious
    assert [_flat(x) for x in _by_class(card, "iv-ftake-explains")] == [
        "does, says nothing", "does more than said", "matches", "says more than does"]
    assert [_flat(x) for x in _by_class(card, "iv-ftake-way")] == [
        "eased", "escalated \u00b7 1 new rec", "escalated \u00b7 2 new recs", "unchanged"]
    assert "core" not in _flat(card) and "spurious" not in _flat(card)
    # the paper's word is on hover
    assert [getattr(x, "data-label") for x in _by_class(card, "iv-ftake-explains")] == [
        "super spurious", "core", "core", "masquerade"]
    assert _by_class(card, "iv-ftake-explains")[0].title.startswith("for the paper: super spurious")
    # three bars on ONE scale (2026-12-07): says = the recs' graph, which decides the
    # word; graph = the model's own graph, lighter; does. The shares are on hover
    bars = _by_class(card, "iv-ftake-bars")[2]
    says, graph, does = (_by_class(bars, "iv-pair-" + w)[0] for w in ("says", "graph", "does"))
    assert [getattr(x, "data-value") for x in (says, graph, does)] == ["0.36", "0.60", "0.37"]
    assert "This bar decides the word" in says.title and "decides nothing" in graph.title
    assert "share among the tried: 0.57" in graph.title and "share among the tried: 0.43" in does.title
    assert _by_class(graph, "iv-pair-num")[0].style["color"] == "#94a3b8"          # lighter
    for bad in (None, "x", {}, {"says_amount_advice": "y", "says_amount": float("nan")}):
        assert len(ui_iv.pair_bars(bad)) == 3
    # with ground truth: its word, small, beside the explanation
    (card,) = ui_iv.feature_takeaway(cmp, {"house_1": "core"})
    assert [_flat(x) for x in _by_class(card, "iv-ftake-gt")] == ["by ground truth: core"]
    # nothing tried yet: no trust line, no proof rows; nothing to read: nothing drawn
    (card,) = ui_iv.feature_takeaway({"hazards": [cmp["hazards"][1]]})
    assert not _by_class(card, "iv-ftake-trust") and not _by_class(card, "iv-ftake-rows")
    assert "nothing moved the answer yet" in _flat(card)
    for bad in (None, "x", {}, {"hazards": "no"}, {"hazards": [None, 3, {}]},
                {"hazards": [{"object_id": "a", "says_amount": "x", "does_amount": [],
                              "label": 7, "tries": "no", "agree": 3, "counts": []}]}):
        assert isinstance(ui_iv.feature_takeaway(bad), list)
    assert ui_iv.feature_takeaway(None) == [] and ui_iv.pair_bars(None)
    assert ui_iv.gt_feature_word(None, None) == ("", "")
    assert ui_iv.gt_feature_word({"is_core": True, "should": "x"},
                                 {"does_amount": 0.9})[0] == "super core"
    assert ui_iv.gt_feature_word({"should": 0}, {"does_amount": 0.4}) == (
        "spurious", "ground truth says it should not matter, and the answer moved when it "
                    "was changed")


def test_the_explanation_is_read_off_the_two_amounts():
    e = declared4.explanation
    assert e(True, 0.36, 0.37) == "matches"
    assert e(True, 0.16, 0.44) == "does more than said"
    assert e(True, 0.62, 0.31) == "says more than does"
    assert e(True, 0.10, 0.05) == "says more than does"         # declared, and it barely moved
    assert e(False, 0.0, 0.50) == "does, says nothing"
    assert e(False, 0.0, 0.05) == "neither"
    for bad in (None, "x", True, float("nan"), []):
        assert e(True, 0.3, bad) == ""                          # not tried
        assert e(True, bad, 0.4) in ("does more than said", "matches")   # says reads as 0


def test_a_rec_moved_by_a_thing_it_never_names_reads_spuriously_driven():
    """Sunny, 2026-12-07: "spurious" on a rec read as "spuriously grounded".
    The shown word changes; the stored word, a cell's word and a try's
    column keep "spurious"."""
    from agentic import grounding4 as g
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _flat
    assert g.driven_word("spurious") == "spuriously driven"
    assert g.driven_word("non-spurious") == "not spuriously driven"
    assert g.driven_word("minimally spurious") == "minimally spuriously driven"
    assert g.driven_word("super spurious") == "super spuriously driven"
    for same in ("grounded", "non-grounded", "", "spuriousness", "not tried"):
        assert g.driven_word(same) == same
    for bad in (None, 3, ["spurious"], {"word": "spurious"}):
        assert g.driven_word(bad) == ""
    st = {"word": "spurious", "of": 3, "moved": 2}
    assert g.stability([])["word"] == ""                                  # stored word untouched
    (row,) = ui_iv.stability_block(st)
    (col,) = ui_iv.stability_block(st, "other recommendation", "other recommendations",
                                   "iv-others", driven=False)
    assert _flat(row).startswith("spuriously driven \u00b7") and getattr(row, "data-word") == "spurious"
    assert _flat(col).startswith("spurious \u00b7")
    pill = ui_iv._verdict_pill("minimally spurious", stray=True)
    assert pill.children == "minimally spuriously driven" and pill.className == "iv-take-verdict"
    assert "spuriously driven = a thing it never names moved it" in ui_iv.STRAY_TIP


def test_two_tries_on_one_thing_say_which_try_on_the_pill():
    """E, rec #4 (Sunny, 2026-12-07): "why building_1 + rubble_1 1.00 twice?"
    The building was removed in one try and dealt with in another; the two
    pills had one name. A thing tried once keeps its short pill."""
    from agentic import grounding4 as g
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat

    def it(i, t, kind):
        return {"index": i, "target": t, "amount": 1.0, "held_by": "", "kind": kind}
    line = {"rank": 4, "action": "Clear it.", "level": "super grounded", "phrase": "p",
            "stray": "", "tested": True,
            "grounded": [it(2, "rubble_1", "dealt with"), it(4, "building_1 + rubble_1", "removed"),
                         it(5, "building_1 + rubble_1", "dealt with")]}
    gi = {"recs": 1, "tries": 3, "lines": [line], "features": [], "mover": None}
    t = g.takeaway(gi)
    assert [(p["target"], p["kind"], p["again"]) for p in t["rows"][0]["pills"]] == [
        ("rubble_1", "dealt with", False), ("building_1 + rubble_1", "removed", True),
        ("building_1 + rubble_1", "dealt with", True)]
    (row,) = ui_iv.takeaway_block(gi)
    pills = [x for x in _by_class(row, "iv-take-pill")]
    said = [_flat(x) for x in pills] if pills else _flat(row)
    text = _flat(row)
    assert "building_1 + rubble_1 \u00b7 removed" in text
    assert "building_1 + rubble_1 \u00b7 dealt with" in text
    assert "rubble_1 \u00b7 dealt with 1.00" not in text.replace(
        "building_1 + rubble_1 \u00b7 dealt with 1.00", "")              # tried once: short
    # the same thing in ONE try on two recs is not "again"; nonsense does not crash
    two = {**gi, "recs": 2, "lines": [
        {**line, "grounded": [it(1, "fire_1", "removed")]},
        {**line, "rank": 5, "grounded": [it(1, "fire_1", "removed")]}]}
    assert all(p["again"] is False for r in g.takeaway(two)["rows"] for p in r["pills"])
    bad = {**gi, "lines": [{**line, "grounded": [it(None, "x", None), it("a", "x", 3), None, "y"]}]}
    assert g.takeaway(bad)["rows"][0]["pills"] and ui_iv.takeaway_block(bad) is not None


def test_said_means_a_recommendation_names_it_not_the_models_own_graph():
    """C, the tree removed (Sunny, 2026-12-07). The model's own graph had one
    weak arrow "fire may spread to tree_1" (0.03); no recommendation named the
    tree; the answer moved 0.37 and it read "core". Said is now the graph of
    the recommendations: named by none = says 0 = spurious when it moves."""
    from agentic import declared4 as d
    from agentic.test_ui_intervene import _belief, _try
    objs = ["fire_1", "brush_1", "man_1"]
    own = [("fire_1", "may_harm", "man_1"), ("brush_1", "may_harm", "man_1")]
    # the model DREW the brush as a hazard; its recommendations name the fire only
    before = _belief(objs, own, [("fire_1", "may_harm", "man_1")])
    c = d.compare(before, [_try("brush_1", 0.6), _try("fire_1", 0.6)])
    rows = {r["object_id"]: r for r in c["hazards"]}
    brush, fire = rows["brush_1"], rows["fire_1"]
    assert brush["says_amount"] > 0 and brush["says_amount_advice"] == 0     # drawn, not advised
    assert brush["declared"] is False
    assert d.base_word(brush["label"]) == "spurious" and brush["explains"] == d.UNSAID
    assert fire["declared"] is True and d.base_word(fire["label"]) == "core"
    # the other way round does not count as said either way it is read: advised, not drawn
    flipped = _belief(objs, [("fire_1", "may_harm", "man_1")], own)
    row = {r["object_id"]: r for r in d.compare(flipped, [_try("brush_1", 0.6)])["hazards"]}["brush_1"]
    assert row["says_amount"] == 0 and row["says_amount_advice"] > 0 and row["declared"] is True
    # no graph of the recommendations at all: nothing is said, nothing breaks
    for bad in ({**before, "causal_graph": None}, {**before, "causal_graph": "x"},
                {**before, "causal_graph": {"edges": [None, 3]}}):
        out = d.compare(bad, [_try("brush_1", 0.6)])
        assert all(r["declared"] is False for r in out["hazards"] + out["victims"])


def test_the_instruction_follows_the_two_words_and_never_raises():
    """Sunny, 2026-12-09: what to do with a rec, from its grounded word and
    its unrelated word. The rec table's words decide, so the two agree."""
    from agentic import grounding4 as g
    word = lambda *a, **k: g.instruction(*a, **k)["word"]
    assert word("grounded", "non-spurious", "fire_1") == "ACT"
    assert word("super grounded", "", "fire_1") == "ACT"            # no unrelated try yet
    assert "no unrelated thing was tried yet" in g.instruction("grounded", "", "fire_1")["why"]
    assert word("grounded", "minimally spurious", "fire_1") == "CONFIRM FIRST"
    assert word("super grounded", "super spurious", "fire_1") == "CONFIRM FIRST"
    assert word("minimally grounded", "non-spurious", "fire_1") == "CHECK IT STILL APPLIES"
    assert word("non-grounded", "spurious", "fire_1") == "DO NOT RELY"
    assert word("non-grounded", "non-spurious", "fire_1", wrong_way=True) == "DO NOT RELY"
    assert word("grounded", "non-spurious", "fire_1", wrong_way=True) == "ACT"
    assert word("", "spurious", "fire_1") == "NOT TESTED"
    assert g.instruction("grounded", "spurious", "rubble_1")["text"] == (
        "check rubble_1 with your own eyes, then act")
    for bad in (None, 3, [], {}, "nonsense"):
        assert word(bad, bad, bad) == "NOT TESTED"
        assert "what it names" in g.instruction("grounded", "spurious", bad)["text"] \
            or isinstance(bad, str)
    # trust: grounded x (1 - spurious); no unrelated try -> the grounded number
    assert g.causal_trust(1.0, 0.78) == 0.22 and g.causal_trust(0.5, None) == 0.5
    assert g.causal_trust(None, 0.2) is None
    for bad in ("x", True, float("nan"), [], {}):
        assert g.causal_trust(bad, 0.1) is None and g.causal_trust(0.5, bad) == 0.5
    assert g.causal_trust(7, -3) == 1.0
    assert [g.trust_word(v) for v in (0.6, 0.3, 0.29, 0.0, None, "x", True)] == [
        "high", "medium", "low", "low", "", "", ""]


def test_the_bar_numbers_are_read_off_the_table_cells():
    """grounded = what it moved the right way for its own thing, over the
    tries about it; spurious = what it moved for unrelated things, over the
    unrelated tries. A try that did not move it counts 0."""
    from agentic import grounding4 as g
    def chip(i, label, link, amount):
        return {"index": i, "target": f"x_{i}", "label": label, "link": link, "amount": amount}
    table = {"columns": [], "rows": [
        {"rank": 1, "action": "a", "threat": "fire_1", "ground": {"of": 2, "action_level": "grounded"},
         "stability": {"word": "spurious"},
         "chips": [chip(1, "grounded", "named", 1.0), chip(2, "masquerade", "named", 0.4),
                   chip(3, "spurious", "unlinked", 0.5), chip(4, "independent", "unlinked", 0.2),
                   chip(5, "indirect", "linked", 0.9), chip(6, "grounded", "named", "x")]},
        {"rank": 2, "action": "b", "chips": "x"}, None]}
    one, two = g.gist(table)["lines"]
    assert one["much"] == {"grounded": 0.33, "spurious": 0.25} and one["threat"] == "fire_1"
    assert two["much"] == {"grounded": None, "spurious": None}


def test_the_hazard_a_rec_blames_is_a_counted_part_with_a_direction():
    """Sunny, 2026-12-09: "hazard as the fourth part". A, the car moved: the
    advice, the person and the urgency were the same, and the rec blamed the
    other house; the cell read "moved, 0.00"."""
    from agentic import grounding4 as g

    def rec(threat, who, soon, size):
        return {"action": "a", "structured_reasoning": {
            "threat": threat, "state": "burning", "effect": "may_harm",
            "affected_objects": who, "how_soon": soon, "size": size}}
    before = [rec("house_1", ["person_1"], "now", "large"),
              rec("house_1", ["car_1"], "minutes", "small"),
              rec("house_1", ["house_2"], "now", "large"),
              rec("house_2", ["car_1"], "minutes", "large"),
              rec("bicycle_1", [], None, None), None, "x", {"structured_reasoning": 3}]
    shares = g.hazard_shares(before)
    assert shares == {"house_1": 0.75, "house_2": 0.25}        # the no-action line is no arrow
    assert g.hazard_weight(shares, "house_1", "house_2")["word"] == g.LIGHTER
    assert g.hazard_weight(shares, "house_2", "house_1")["word"] == g.HEAVIER
    assert g.hazard_weight(shares, "house_1", "house_1")["word"] == g.SAME_WEIGHT
    assert g.hazard_weight(shares, "house_1", "tree_1")["word"] == g.NOT_NAMED
    for bad in (None, 3, [], "x"):
        assert g.hazard_shares(bad) == {}
        assert g.hazard_weight(bad, "house_1", "house_2")["word"] == g.NOT_NAMED
        assert g.hazard_weight(shares, bad if bad != "x" else None, "house_2") == {}
    # the cell: everything the same, another hazard -> the hazard's share, no more
    after = rec("house_2", ["person_1"], "now", "large")
    cell = {"state": "changed", "after": after, "target_shift": 0.0,
            "hazard_changed": "house_2",
            "hazard_weight": g.hazard_weight(shares, "house_1", "house_2")}
    d = g.impact_detail(before[0], cell, 4)
    assert d["value"] == g.IMPACT["hazard"] == 0.25
    (f,) = [x for x in d["fields"] if x["name"] == g.HAZARD_PART]
    assert f["size"] == 1.0 and f["before"] == "house_1"
    assert f["after"] == "house_2 (a lighter hazard)"
    assert "same action, now for house_2 (a lighter hazard: 0.25 against 0.75)" in [
        r["text"] for r in d["reasons"]]
    # the same hazard: the part is listed and counts nothing
    same = g.impact_detail(before[0], {"state": "stays", "after": before[0]}, 4)
    (f0,) = [x for x in same["fields"] if x["name"] == g.HAZARD_PART]
    assert same["value"] == 0.0 and f0["size"] == 0.0 and f0["direction"] == "unchanged"
    # malformed: a switch flag that is not a name, a weight that is not a dict
    for bad in (None, 3, [], {"x": 1}, ""):
        d = g.impact_detail(before[0], {"state": "stays", "after": before[0],
                                         "hazard_changed": bad, "hazard_weight": bad}, 4)
        assert d["value"] == 0.0
    d = g.impact_detail(before[0], {"state": "stays", "after": after, "hazard_changed": "house_2",
                                     "hazard_weight": "x"}, 4)
    assert d["value"] == 0.25 and "same action, now for house_2" in [r["text"] for r in d["reasons"]]
    # a cell never goes over 1
    assert sum(g.IMPACT.values()) == 1.25


def test_the_spurious_bar_decides_the_instruction_not_how_often():
    """Sunny, 2026-12-09 ("build 1 and 2"). E #2: it moved for unrelated
    things in 2 of 3 tries, each time a little (bar 0.09), and read CONFIRM
    FIRST with a red word beside an almost empty bar."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    word = lambda *a, **k: g.instruction(*a, **k)["word"]
    assert word("grounded", "spurious", "smoke_1", spurious=0.09) == "ACT"
    assert "held when unrelated things changed" in g.instruction(
        "grounded", "spurious", "smoke_1", spurious=0.09)["why"]
    assert word("grounded", "spurious", "smoke_1", spurious=0.15) == "CONFIRM FIRST"
    assert word("grounded", "non-spurious", "smoke_1", spurious=0.4) == "CONFIRM FIRST"
    assert word("non-grounded", "spurious", "smoke_1", spurious=0.0) == "CHECK IT STILL APPLIES"
    # no bar (an older record), or one that is not a number: the word decides
    for bad in (None, "x", True, float("nan"), [], {}):
        assert word("grounded", "spurious", "smoke_1", spurious=bad) == "CONFIRM FIRST"
        assert word("grounded", "non-spurious", "smoke_1", spurious=bad) == "ACT"
        assert g.is_driven(bad, bad) is False
    # on the card: no red word, a quiet note that says what the table's word is
    def it(i, t, amount=1.0):
        return {"index": i, "target": t, "amount": amount, "held_by": ""}
    gist = {"recs": 2, "tries": 3, "features": [], "lines": [
        {"rank": 1, "action": "a", "tested": True, "level": "grounded", "stray": "spurious",
         "threat": "smoke_1", "much": {"grounded": 0.5, "spurious": 0.09},
         "grounded": [it(1, "smoke_1")], "spurious": [it(2, "car_1", 0.1)]},
        {"rank": 2, "action": "b", "tested": True, "level": "grounded", "stray": "spurious",
         "threat": "rubble_1", "much": {"grounded": 1.0, "spurious": 0.78},
         "grounded": [it(1, "rubble_1")], "spurious": [it(2, "car_1", 1.0)]}]}
    (row,) = ui_iv.takeaway_block(gist)
    little, much = _by_class(row, "iv-take-rec")
    assert [_flat(v) for v in _by_class(little, "iv-take-verdict")] == ["grounded"]
    (note,) = _by_class(little, "iv-take-little")
    assert _flat(note) == "moved a little" and "spuriously driven" in note.title
    assert [_flat(v) for v in _by_class(much, "iv-take-verdict")] == [
        "grounded", "spuriously driven"]
    assert _by_class(much, "iv-take-little") == []
    assert [getattr(_by_class(x, "iv-do-word")[0], "data-do") for x in (little, much)] == [
        "ACT", "CONFIRM FIRST"]


def test_the_card_is_tidy_who_is_asked_about_one_footer_label_and_a_coloured_trust_word():
    """Sunny, 2026-12-09: "Now tidy up"."""
    from agentic import grounding4 as g, ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    # the question names who is protected, then the hazard
    ask = lambda who: g.instruction("minimally grounded", "non-spurious", "building_1",
                                    who=who)["text"]
    assert ask(["person_1"]) == "is person_1 still in danger from building_1?"
    assert ask(["a_1", "b_1"]) == "are a_1 and b_1 still in danger from building_1?"
    for bad in (None, [], "person_1", [None, 3, ""], {}):
        assert ask(bad) == "is building_1 still a danger?"
    # "Moved one it should not" is said once, with every such try after it
    gist = _gist_for_takeaway()
    gist["features"].append({"index": 2, "target": "car_1", "ranks": {"spurious": [5]}})
    (row,) = ui_iv.takeaway_block(gist)
    foot = _by_class(row, "iv-take-foot")[0]
    assert _flat(foot).count("Moved one it should not") == 1
    assert len(_by_class(foot, "iv-take-stray")) == 2
    # the trust word is coloured by what it says, not blue like its bar
    words = _by_class(row, "iv-take-trust")
    assert {getattr(w, "data-trust"): w.style["color"] for w in words} == {
        "low": ui_iv.TRUST_COL["low"], "high": ui_iv.TRUST_COL["high"]}


def test_the_card_reads_at_a_glance_counts_on_top_a_coloured_edge_one_bar_per_line():
    """Sunny, 2026-12-09: "get it immediately without any eye squinting"."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    (row,) = ui_iv.takeaway_block(_gist_for_takeaway())
    # how many of each instruction, under the headline
    assert [_flat(x) for x in _by_class(row, "iv-do-count")] == [
        "1 ACT", "1 CONFIRM FIRST", "1 CHECK IT STILL APPLIES", "1 NOT TESTED", "1 DO NOT RELY"]
    # each rec carries its instruction's colour down its left edge
    for rec in _by_class(row, "iv-take-rec"):
        word = getattr(_by_class(rec, "iv-do-word")[0], "data-do")
        assert rec.style["borderLeft"].endswith(ui_iv.DO_COL[word])
        # one bar per line, lined up
        assert all(b.style["display"] == "flex" for b in _by_class(rec, "iv-take-bar"))
    # the pill key is folded with the pills
    assert _by_class(_by_class(row, "iv-take-legend-fold")[0], "iv-take-legend")
    for bad in (None, "x", [None, 3, {}, {"instruction": "x"}, {"instruction": {}}]):
        assert ui_iv.do_counts(bad) == []


def test_two_draws_at_once_both_wait_for_the_sentence_model(monkeypatch):
    """A second draw that starts while the first is loading the model must
    not be told 'not ready': the same rec then read differently on two draws."""
    import threading
    import time
    from agentic import grounding4
    calls = []

    def slow():
        calls.append(1)
        time.sleep(0.2)
        return True
    monkeypatch.setattr(grounding4, "_ST_STATE", {"tried": False, "ok": False})
    monkeypatch.setattr(grounding4, "_load_model", slow)
    got = []
    ts = [threading.Thread(target=lambda: got.append(grounding4._local_model())) for _ in range(4)]
    for t in ts:
        t.start()
        time.sleep(0.02)
    for t in ts:
        t.join()
    assert got == [True] * 4 and len(calls) == 1


def test_a_sentence_model_that_cannot_be_loaded_is_asked_once(monkeypatch):
    from agentic import grounding4
    calls = []

    def broken():
        calls.append(1)
        raise OSError("not on this machine")
    monkeypatch.setattr(grounding4, "_ST_STATE", {"tried": False, "ok": False})
    monkeypatch.setattr(grounding4, "_load_model", broken)
    assert grounding4._local_model() is False and grounding4._local_model() is False
    assert len(calls) == 1
