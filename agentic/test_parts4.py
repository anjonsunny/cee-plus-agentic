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


def test_a_removed_thing_has_no_such_part():
    b, a = _scene(), _scene(man_listed=False, man_at_risk=False, man_arrows=False, man_rec=False)
    assert parts4.itself(b, (_one("person_1", "removed"), a)) is None
    assert parts4.itself(b, ({"target": "person_1", "signals": SIGNALS}, a)) is None   # an older try
    # and the shift is the average of the other four
    rd = declared4.try_reading(b, (_one("person_1", "removed"), a))
    assert "itself" not in [p["name"] for p in rd["parts"]]
    assert rd["size"] == pytest.approx(sum(p["size"] for p in rd["parts"]) / len(rd["parts"]),
                                       abs=0.002)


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
    assert foot.endswith("shown, not counted: action, target state")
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
    # the same things protected: the same effect word is closer
    b = _pair_scene([_rec(1, "Extricate person_1.", "building_1", ["person_1"], effect="traps")])
    a = _pair_scene([_rec(1, "Watch person_1.", "building_1", ["person_1"], effect="may_harm"),
                     _rec(2, "Free person_1.", "building_1", ["person_1"], effect="traps")])
    assert _paired(grounding4.table(b, [({"target": "road_1"}, a)]))[1] == (2, "stays")
    # nothing in common but the hazard: still its counterpart (hazard first), re-aimed in full
    b = _pair_scene([_rec(1, "Extricate person_1.", "building_1", ["person_1"])])
    a = _pair_scene([_rec(1, "Close road_1.", "building_1", ["road_1"])])
    cell = grounding4.table(b, [({"target": "officer_1"}, a)])["rows"][0]["cells"][0]
    assert cell["state"] == "changed" and cell["target_shift"] == 1.0
    # another hazard is never a counterpart
    a = _pair_scene([_rec(1, "Extricate person_1.", "rubble_1", ["person_1"])])
    assert _paired(grounding4.table(b, [({"target": "officer_1"}, a)]))[1] == (None, "gone")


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
    tbl = grounding4.table(_pair_scene([before]), [({"target": "road_1", "index": 1},
                                                    _pair_scene([far, near]))])
    cell = tbl["rows"][0]["cells"][0]
    assert cell["after"]["action"] == "Retreat person_1." and cell["impact"] == 0.0   # the closest
    assert cell["pair_of"] == 2 and cell["pair_max_rank"] == 2
    assert cell["impact_max"] == pytest.approx(0.2 + 0.15 + 0.15, abs=0.002)        # soon, size, rank
    comp = ui_iv.table_component(tbl)
    assert _flat(_by_class(comp, "iv-pair-range")) == "up to 0.50 \u00b7 uncertain pairing"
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


def test_how_soon_size_and_target_state_vote_on_the_way():
    """Sunny, 2026-11-30, E #1: "the problem is kept otherwise... even though
    the rec eased". The recommendation kept "now" and "large", and its
    target went from trapped (distress) to standing (proximity): it read
    masquerade. The three that carry a direction now vote."""
    # the urgency words stayed, the target eased: eased, so grounded
    _t, cell, row = _rescued()
    assert cell["way"] == "eased" and cell["label"] == "grounded" and row["verdict"] == "grounded"
    assert cell["why"][-1] == "target state eased"
    assert cell["impact"] == 0.0                          # the target state is not in the number
    # nothing eased at all: kept as it was, the masquerade stands
    _t, cell, row = _rescued(man_state="trapped", man_kind="distress")
    assert cell["way"] == "" and cell["label"] == "masquerade" and row["verdict"] == "masquerade"
    # two against one: the larger side wins
    _t, cell, _r = _rescued(after_soon="minutes", after_size="medium", man_state="unconscious",
                            man_kind="distress")
    assert cell["way"] == "eased"                         # later, smaller; the target got worse
    _t, cell, _r = _rescued(before_soon="minutes", before_size="medium", after_soon="now",
                            after_size="large")
    assert cell["way"] == "escalated" and cell["label"] == "masquerade"   # sooner, bigger; target eased
    # one each way: mixed, and not grounded
    _t, cell, _r = _rescued(before_soon="minutes", after_soon="now")
    assert cell["way"] == "mixed" and cell["label"] == "masquerade"
    # a recommendation the try was NOT about keeps its urgency-only reading
    tbl, _c, _r = _rescued()
    other = tbl["rows"][0]["cells"][0]
    assert other["named_removed"] is False and other["way"] == "" and "target state" not in " ".join(other["why"])


def test_a_dealt_with_person_is_not_called_removed():
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    tbl, cell, _row = _rescued(man_state="trapped", man_kind="distress")     # kept as it was
    assert cell["tried"] == ["person_1"] and ui_iv.still_words(cell) == "still protects person_1"
    text = _flat(ui_iv.table_component(tbl))
    assert "still protects person_1" in text and "still names what was removed" not in text
    # a REMOVED victim that is still named keeps the older sentence
    assert ui_iv.still_words({"dealt": False, "tried": ["man_1"]}) == "still names what was removed"
    assert ui_iv.still_words({"dealt": True}) == "still protects who was dealt with"
    for bad in (None, "x", {}, {"dealt": True, "tried": "zz"}, {"dealt": True, "tried": [3, None]}):
        assert isinstance(ui_iv.still_words(bad), str)
