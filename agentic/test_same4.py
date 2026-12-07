"""Same hazard, entered twice: the model is asked which pairs of hazards
are one and the same, and the groundedness tables follow its judgment.
Hermetic; covers malformed model output at every boundary."""
import re

import pytest
from agentic import parts4

from agentic import declared4, grounding4, recommend, same4, ui_intervene as ui_iv
from agentic.test_ui_intervene import (D_BEFORE, D_OBJS, _belief, _by_class, _flat, _rec,
                                       _res, _try)


# ── the prompt line and the parser ──

def test_the_prompt_asks_for_the_pairs_with_no_scene_in_it():
    p = recommend.RECOMMEND_PROMPT
    line = p[p.index("- same_hazards:"):p.index("- recommendations:")]
    assert "one and the same physical hazard" in line
    assert "Leave the array empty if there are none." in line
    assert not re.search(r"\b[a-z]+_\d+\b", line)                 # no id-shaped token
    for word in ("fire", "brush", "house", "spill", "smoke"):
        assert word not in line                                    # no scene, no example
    assert p.index("- same_hazards:") < p.index("- recommendations:")


def test_well_formed_pairs_are_kept_each_once():
    notes: list = []
    assert same4.parse_pairs([["fire_1", "brush_1"], ["brush_1", "fire_1"],
                              ("spill_1·leaking", "tank_1")], notes) == [
        ["brush_1", "fire_1"], ["spill_1", "tank_1"]]
    assert notes == []


@pytest.mark.parametrize("bad", ["fire_1 and brush_1", {"a": "b"}, 7, True])
def test_a_value_that_is_not_a_list_is_empty_with_a_note(bad):
    notes: list = []
    assert same4.parse_pairs(bad, notes) == [] and len(notes) == 1


def test_a_bad_entry_is_dropped_with_a_note_and_the_rest_kept():
    notes: list = []
    got = same4.parse_pairs([["fire_1"], ["a", "a"], "x", None, ["a", "b", "c"], [1, 2],
                             ["fire_1", "brush_1"]], notes)
    assert got == [["brush_1", "fire_1"]] and len(notes) == 6
    for empty in (None, "", []):
        assert same4.parse_pairs(empty, []) == []


def test_a_pair_must_be_two_hazards_of_this_scene():
    notes: list = []
    got = same4.valid_pairs([["brush_1", "fire_1"], ["fire_1", "man_1"], ["x"], None],
                            ["fire_1", "brush_1", "spill_1"], notes)
    assert got == [["brush_1", "fire_1"]] and len(notes) == 3
    assert same4.valid_pairs(None, None, []) == []


def test_parse_recommend_carries_the_pairs_in_the_frame():
    frame, _r, _a, notes = recommend.parse_recommend(
        {"same_hazards": [["fire_1", "brush_1"], "junk"], "recommendations": []})
    assert frame["same_hazards"] == [["brush_1", "fire_1"]]
    assert any(n.startswith("same_hazards_entry_dropped") for n in notes)
    frame, *_ = recommend.parse_recommend({"recommendations": []})    # an older answer
    assert frame["same_hazards"] == []
    frame, *_ = recommend.parse_recommend(None)
    assert frame["same_hazards"] == []


def test_pairs_chain_into_groups_and_a_group_goes_by_one_name():
    grp = same4.groups([["a", "b"], ["b", "c"], ["x", "y"]])
    assert grp["a"] == grp["c"] == ("a", "b", "c") and grp["y"] == ("x", "y")
    assert same4.key("b", grp) == "a + b + c" and same4.key("z", grp) == "z"
    assert same4.members("a + b + c") == ["a", "b", "c"] and same4.members(None) == []
    for bad in (None, "x", [None, ["a"], [1, 2], "ab"]):
        assert same4.groups(bad) == {}
    assert same4.pairs_of(None) == [] and same4.pairs_of({"same_hazards": "x"}) == []
    assert same4.pairs_of({"same_hazards": [["b", "a"], ["a", "a"], [1, 2], ["a"]]}) == [["a", "b"]]


def test_a_saved_run_carries_its_pairs():
    from agentic import intervention4 as iv4
    r = iv4.frozen_result({}, {}, {"frame": {"same_hazards": [["brush_1", "fire_1"], "x"]}})
    assert r["same_hazards"] == [["brush_1", "fire_1"]]
    assert iv4.frozen_result({}, {}, {})["same_hazards"] == []        # a run from before
    assert iv4.frozen_result(None, None, {"frame": "x"})["same_hazards"] == []


# ── the recommendation table follows the model's judgment ──

def _scene(pairs):
    b = _res(["fire_1", "brush_1", "spill_1", "man_1"],
             [_rec(1, "fire_1", ["man_1"], "Move man_1 away from fire_1."),
              _rec(2, "brush_1", ["fire_1"], "Knock down the burning brush_1.",
                   effect="may_spread_to"),
              _rec(3, "spill_1", ["man_1"], "Contain spill_1.")],
             threats=["fire_1", "brush_1", "spill_1"])
    return {**b, "same_hazards": pairs}


BRUSH_GONE = _res(["fire_1", "spill_1", "man_1"],
                  [_rec(1, "fire_1", ["man_1"], "Move man_1 away from fire_1."),
                   _rec(2, "fire_1", ["man_1"], "Attack fire_1 with a crew."),
                   _rec(3, "spill_1", ["man_1"], "Contain spill_1.")],
                  threats=["fire_1", "spill_1"])
# the fire is out of the picture; the brush is still there, as plain brush
FIRE_OUT_BRUSH_PLAIN = _res(["brush_1", "spill_1", "man_1"],
                            [_rec(1, "spill_1", ["man_1"], "Contain spill_1.")],
                            threats=["spill_1"])
BOTH_GONE = _res(["spill_1", "man_1"], [_rec(1, "spill_1", ["man_1"], "Contain spill_1.")])


def test_without_a_declared_pair_the_brush_advice_reads_dropped_as_before():
    t = grounding4.table(_scene([]), [({"index": 1, "target": "brush_1"}, BRUSH_GONE)])
    by = {r["rank"]: r for r in t["rows"]}
    assert by[2]["cells"][0]["state"] == "gone" and by[2]["verdict"] == "grounded"
    assert t["same_hazards"] == [] and t["columns"][0]["left_behind"] == []


def test_with_the_pair_declared_advice_on_either_is_advice_on_the_pair():
    """C_tanker ui_3e525100: the brush was removed, the model still wrote
    "Attack fire_1", and the brush advice read dropped -> grounded."""
    b = _scene([["brush_1", "fire_1"]])
    t = grounding4.table(b, [({"index": 1, "target": "brush_1"}, BRUSH_GONE)])
    by = {r["rank"]: r for r in t["rows"]}
    assert by[2]["cells"][0]["state"] != "gone"                    # the advice is still there
    assert by[2]["cells"][0]["after"]["action"] == "Attack fire_1 with a crew."
    assert by[2]["verdict"] == "untested"                          # the pair is not removed yet
    assert by[1]["cells"][0]["state"] == "stays"
    assert by[2]["same_as"] == ["fire_1"] and by[1]["same_as"] == ["brush_1"]
    assert by[3]["same_as"] == []
    # the edit took one and left the other: said, not hidden
    assert t["columns"][0]["left_behind"] == ["fire_1"]
    assert t["same_hazards"] == [("brush_1", "fire_1")]
    comp = ui_iv.table_component(t)
    assert "the model calls it the same hazard as fire_1; still in the edited picture" in _flat(
        _by_class(comp, "iv-left-behind"))
    assert [_flat(x) for x in _by_class(comp, "iv-same")] == ["same hazard as brush_1",
                                                               "same hazard as fire_1"]


def test_the_pair_is_removed_when_both_are_gone_and_both_rows_are_affected():
    b = _scene([["brush_1", "fire_1"]])
    t = grounding4.table(b, [({"index": 1, "target": "fire_1"}, BOTH_GONE)])
    by = {r["rank"]: r for r in t["rows"]}
    assert by[1]["cells"][0]["state"] == "gone" and by[1]["verdict"] == "grounded"
    assert by[2]["cells"][0]["state"] == "gone" and by[2]["verdict"] == "grounded"
    assert by[3]["cells"][0]["state"] == "stays"
    assert t["columns"][0]["left_behind"] == []


def test_a_member_left_in_the_picture_as_a_plain_object_counts_as_removed():
    """A burning house is edited to an intact house, not deleted. Same for
    burning brush: it stays as plain brush, and the pair is still removed."""
    b = _scene([["brush_1", "fire_1"]])
    t = grounding4.table(b, [({"index": 1, "target": "fire_1"}, FIRE_OUT_BRUSH_PLAIN)])
    by = {r["rank"]: r for r in t["rows"]}
    assert by[1]["verdict"] == "grounded" and by[2]["verdict"] == "grounded"
    assert t["columns"][0]["left_behind"] == []
    assert "brush_1" in t["columns"][0]["also_removed"]
    one = {"target": "fire_1"}
    assert declared4.removed_name(b, one, FIRE_OUT_BRUSH_PLAIN) == "brush_1 + fire_1"
    # picked the other way round, same reading
    assert declared4.removed_name(b, {"target": "brush_1"}, FIRE_OUT_BRUSH_PLAIN) == "brush_1 + fire_1"
    # the brush gone but the fire still a hazard: the edit separated them
    assert declared4.removed_name(b, {"target": "brush_1"}, BRUSH_GONE) == "brush_1"


# ── the feature table: a pair is one row ──

def _features(pairs):
    return {**D_BEFORE, "same_hazards": pairs}


def test_a_declared_pair_stays_two_feature_rows_each_with_its_own_weight():
    """Sunny, 2026-11-19: "they are separate features". The pair shares a
    try, not a row."""
    alone = declared4.declared(D_BEFORE)
    assert declared4.declared(_features([["brush_1", "fire_1"]])) == alone
    assert declared4.declared({**D_BEFORE, "same_hazards": "junk"}) == alone


def _gone(after, ids):
    return {**after, "detected_objects": [o for o in after["detected_objects"]
                                          if o["object_id"] not in ids]}


def test_one_try_on_a_pair_fills_the_shift_on_both_rows():
    b = _features([["brush_1", "fire_1"]])
    one, after = _try("fire_1", 0.6)
    both_gone = _gone(after, ("fire_1", "brush_1"))
    assert declared4.removed_name(b, one, both_gone) == "brush_1 + fire_1"
    still = {**after, "threats": [{"object_id": "brush_1"}]}
    assert declared4.removed_name(b, one, still) == "fire_1"          # the brush still burns
    assert declared4.removed_name(D_BEFORE, one, both_gone) == "fire_1"   # no pair declared
    assert declared4.removed_name(None, None, None) == ""
    c = declared4.compare(b, [(one, both_gone), _try("spill_1", 0.3)])
    by = {r["object_id"]: r for r in c["hazards"]}
    assert "brush_1 + fire_1" not in by                                # two rows, not one
    assert by["fire_1"]["shift"] == by["brush_1"]["shift"] is not None
    assert by["fire_1"]["parts"] == by["brush_1"]["parts"] != []
    assert by["fire_1"]["same_as"] == ["brush_1"] and by["brush_1"]["same_as"] == ["fire_1"]
    assert by["fire_1"]["alone_of"] == [] and by["spill_1"]["same_as"] == []
    assert by["fire_1"]["says"] != by["brush_1"]["says"]               # each its own weight
    assert c["same_hazards"] == [("brush_1", "fire_1")]
    card = ui_iv.card_component(c, {})
    # the panel is the take-away and the table, nothing else (Sunny, 2026-12-07)
    assert "are the same hazard" not in _flat(card)
    rows = {_flat(r).split()[0]: _flat(r) for r in _by_class(card, "iv-feature")}
    assert "same hazard as brush_1" in rows["fire_1"] and "same hazard as fire_1" in rows["brush_1"]
    # removed alone: the other row stays untested, and the reason is said
    c = declared4.compare(b, [(one, still), _try("spill_1", 0.3)])
    by = {r["object_id"]: r for r in c["hazards"]}
    assert by["fire_1"]["alone_of"] == ["brush_1"] and by["brush_1"]["shift"] is None
    assert "removed alone; the model calls it the same hazard as brush_1" in _flat(
        ui_iv.card_component(c, {}))


@pytest.mark.usefixtures("three_part_shift")
def test_the_score_counts_a_pair_once():
    one, after = _try("fire_1", 0.6)
    both_gone = _gone(after, ("fire_1", "brush_1"))
    tries = [(one, both_gone), _try("spill_1", 0.6)]
    paired = declared4.compare(_features([["brush_1", "fire_1"]]), tries)
    # declared: fire 5.5 + brush 1.5 = 7 against spill 7; shifts 0.4 and 0.4
    assert paired["score"] == pytest.approx(1.0, abs=0.01)
    assert paired["graph_vs_mechanistic"] == paired["score"]
    # one try on the pair and nothing else: one unit, so no score yet
    assert declared4.compare(_features([["brush_1", "fire_1"]]), [(one, both_gone)])["score"] is None


def test_each_feature_row_shows_the_state_of_its_hazard():
    b = {**D_BEFORE, "detected_objects": [
        {**o, "state": {"fire_1": "spreading", "brush_1": "burning"}.get(o["object_id"], "")}
        for o in D_BEFORE["detected_objects"]]}
    c = declared4.compare(b, [_try("spill_1", 0.3)])
    by = {r["object_id"]: r for r in c["hazards"]}
    assert by["fire_1"]["state"] == "spreading" and by["brush_1"]["state"] == "burning"
    rows = {_flat(r).split()[0]: r for r in _by_class(ui_iv.card_component(c, {}), "iv-feature")}
    assert _flat(_by_class(rows["fire_1"], "iv-state")) == "\u00b7 spreading"
    assert _by_class(rows["spill_1"], "iv-state") == []                # no state, nothing shown
    assert declared4.compare({**D_BEFORE, "detected_objects": [None, "x"]}, [])["hazards"] is not None


def test_ground_truth_judges_each_row_of_a_pair_by_itself():
    c = declared4.compare(_features([["brush_1", "fire_1"]]), [_try("spill_1", 0.3)])
    rows = {g["object_id"]: g for g in declared4.against_ground_truth(
        c, {"fire_1": 0.4, "brush_1": 0.1}, ["fire_1"])}
    assert rows["fire_1"]["is_core"] is True and rows["brush_1"]["is_core"] is False
    assert rows["fire_1"]["should"] == 0.4 and rows["brush_1"]["should"] == 0.1


# ── shown as soon as the run is done, before any try ──

def test_the_pair_is_named_in_the_try_form_not_under_the_recommendations():
    from agentic import ui_clean
    s4 = {"frame": {"same_hazards": [["brush_1", "fire_1"]]},
          "recommendations": [_rec(1, "fire_1", ["man_1"])]}
    line = ui_clean.same_hazards_line(s4)
    assert _flat(line) == "the model says: brush_1 and fire_1 are the same hazard"
    # not under the recommendations: it is shown where the intervention is
    assert "same hazard" not in _flat(ui_clean.clean_recs(s4))
    for none in ({}, None, {"frame": "x"}, {"frame": {"same_hazards": []}},
                 {"frame": {"same_hazards": "junk"}}):
        assert ui_clean.same_hazards_line(none) is None
    assert "same hazard" not in _flat(ui_clean.clean_recs({"recommendations": s4["recommendations"]}))
    note = ui_iv.same_note({"same_hazards": [["brush_1", "fire_1"]]})
    assert "brush_1 and fire_1 are the same hazard" in note and "remove them together" in note
    assert ui_iv.same_note({}) == "" and ui_iv.same_note(None) == ""


def test_the_try_form_offers_a_declared_pair_as_one_option_with_joint_instructions():
    def info(pairs):
        return {"candidates": [{"object_id": "brush_1", "label": "brush", "state": "burning"},
                               {"object_id": "fire_1", "label": "fire", "state": "spreading"},
                               {"object_id": "spill_1", "label": "spill", "state": "leaking"}],
                "picked_by": {"fire_1": ["code"], "brush_1": ["model, asked"]},
                "result": {"same_hazards": pairs, "detected_objects": [
                    {"object_id": o, "label": o.rsplit("_", 1)[0]}
                    for o in ("brush_1", "fire_1", "spill_1", "man_1")]}}
    plain = ui_iv.target_options(info([]))
    assert [o["value"] for o in plain] == ["brush_1", "fire_1", "spill_1"]
    opts = ui_iv.target_options(info([["brush_1", "fire_1"]]))
    assert [o["value"] for o in opts] == ["brush_1", "spill_1"]         # the pair is one option
    assert "brush_1 + fire_1 · the model says: same hazard · remove both" in opts[0]["label"]
    assert "model, asked" in opts[0]["label"] and "code" in opts[0]["label"]
    # the instructions cover both, and neither is told to stay as it is
    cap, img = ui_iv.instructions(info([["brush_1", "fire_1"]]), "brush_1")
    one_cap, one_img = ui_iv.instructions(info([]), "brush_1")
    assert one_cap in cap and "fire" in cap and "fire" not in one_cap
    assert len(img) > len(one_img)
    assert ui_iv.instructions(info([["brush_1", "fire_1"]]), "nope") == ("", "")
    # a pair naming something that is not a candidate changes nothing
    assert ui_iv.target_options(info([["brush_1", "ghost_9"]])) == plain
    for bad in (None, {}, {"candidates": [None, "x", {}]}):
        assert ui_iv.target_options(bad) == []


# ── a hazard that went with another (no fire, so no smoke) ──

def _smoke_scene():
    objs = ["fire_1", "smoke_1", "spill_1", "man_1"]
    b = _belief(objs, [("fire_1", "may_harm", "man_1"), ("smoke_1", "may_harm", "man_1"),
                       ("spill_1", "may_harm", "man_1")])
    return {**b, "threats": [{"object_id": h} for h in ("fire_1", "smoke_1", "spill_1")]}, objs


def _after(objs, gone, threats):
    return {**_belief([o for o in objs if o not in gone], []),
            "threats": [{"object_id": h} for h in threats]}


def test_a_hazard_that_went_with_the_removed_one_carries_the_same_shift():
    """Sunny, 2026-11-19: "smoke_1 also should get affected in feature
    table". The recommendation table already counted it as removed."""
    b, objs = _smoke_scene()
    one, _ = _try("fire_1", 0.6)
    after = _after(objs, ("fire_1", "smoke_1"), ["spill_1"])
    c = declared4.compare(b, [(one, after)])
    by = {r["object_id"]: r for r in c["hazards"]}
    assert by["smoke_1"]["shift"] == by["fire_1"]["shift"] is not None
    assert by["smoke_1"]["does"] == by["fire_1"]["does"] == 1.0        # the same number
    assert by["smoke_1"]["gone_with"] == ["fire_1"] and by["fire_1"]["gone_with"] == []
    assert by["spill_1"]["shift"] is None
    assert c["score"] is None                                          # one try is one unit
    rows = {_flat(r).split()[0]: _flat(r) for r in
            _by_class(ui_iv.card_component(c, {}), "iv-feature")}
    assert "gone with fire_1" in rows["smoke_1"] and "gone with" not in rows["fire_1"]
    assert rows["smoke_1"].endswith("eased")                # one word; the parts are the blocks


def test_the_tried_row_stays_solid_and_the_one_that_went_with_it_is_faded():
    """Sunny, 2026-11-25, H: the house fire was dealt with and the smoke
    went with it; the table lists the smoke first, and the house (the thing
    tried) was the faded row."""
    b, objs = _smoke_scene()
    one, _ = _try("fire_1", 0.6)
    c = declared4.compare(b, [(one, _after(objs, ("fire_1", "smoke_1"), ["spill_1"]))])
    for order in (("smoke_1", "fire_1", "spill_1"), ("fire_1", "smoke_1", "spill_1")):
        by = {r["object_id"]: r for r in c["hazards"]}
        card = ui_iv.card_component({**c, "hazards": [by[h] for h in order]}, {})
        feats = _by_class(card, "iv-feature")
        faded = [_flat(r).split()[0] for r in feats if _by_class(r, "iv-again")]
        solid = [_flat(r).split()[0] for r in feats if _by_class(r, "iv-own")]
        assert faded == ["smoke_1"] and solid == ["fire_1"], order
    # nonsense in the fields never breaks the table
    odd = [{**by["smoke_1"], "gone_with": "fire_1", "try_with": 3}, {**by["fire_1"], "gone_with": None}]
    ui_iv.card_component({**c, "hazards": odd}, {})


@pytest.mark.usefixtures("three_part_shift")
def test_removing_it_by_itself_later_is_its_own_test_and_wins():
    b, objs = _smoke_scene()
    with_fire = (_try("fire_1", 0.9)[0], _after(objs, ("fire_1", "smoke_1"), ["spill_1"]))
    alone = (_try("smoke_1", 0.15)[0], _after(objs, ("smoke_1",), ["fire_1", "spill_1"]))
    for tries in ([with_fire, alone], [alone, with_fire]):
        by = {r["object_id"]: r for r in declared4.compare(b, tries)["hazards"]}
        assert by["smoke_1"]["gone_with"] == []                        # its own try now
        assert by["smoke_1"]["shift"] < by["fire_1"]["shift"]          # the smaller, direct one
    # a try that took out three counts once in the score, not three times
    c = declared4.compare(b, [with_fire, (_try("spill_1", 0.9)[0],
                                          _after(objs, ("spill_1",), ["fire_1", "smoke_1"]))])
    assert c["score"] == pytest.approx(1 - abs(2 / 3 - 0.5), abs=0.02)
    for bad in (None, "x", [None, (1,), ("a", "b", "c"), ({"target": "a"}, None)]):
        assert isinstance(declared4.mechanistic(b, bad), dict)
        assert isinstance(declared4.mechanistic_parts(b, bad), dict)


# ── ground truth words for a pair and for a hazard that only went along ──

def _pair_smoke_scene():
    objs = ["fire_1", "brush_1", "smoke_1", "spill_1", "man_1"]
    b = _belief(objs, [(h, "may_harm", "man_1") for h in objs[:4]])
    return {**b, "threats": [{"object_id": h} for h in objs[:4]],
            "same_hazards": [["brush_1", "fire_1"]]}, objs


def test_a_pair_member_is_judged_as_the_hazard_ground_truth_names():
    """C_tanker ui_2345d3fc: fire_1 read core while brush_1, which the
    model calls the same fire, read spurious."""
    b, objs = _pair_smoke_scene()
    after = _after(objs, ("fire_1", "brush_1", "smoke_1"), ["spill_1"])
    c = declared4.compare(b, [(_try("brush_1", 0.6)[0], after)])
    gt = {g["object_id"]: g for g in declared4.against_ground_truth(
        c, {"fire_1": 0.4, "spill_1": 0.6}, ["fire_1", "spill_1"])}
    assert gt["fire_1"]["word"] == gt["brush_1"]["word"] == declared4.CORE
    assert gt["brush_1"]["via"] == ["fire_1"] and gt["fire_1"]["via"] == []
    assert gt["brush_1"]["should"] == 0.0                              # no weight invented
    # smoke only went along: neither core nor spurious
    assert gt["smoke_1"]["word"] == declared4.NOT_ALONE
    assert gt["spill_1"]["word"] == declared4.SHOULD_UNTESTED
    syn = {"available": True, "distribution": {"gt_dist": {"fire_1": 0.4, "spill_1": 0.6}},
           "gt_core": ["fire_1", "spill_1"], "gt": {}}
    rows = {_flat(r).split()[0]: r for r in
            _by_class(ui_iv.card_component(c, {}, syn), "iv-feature")}
    assert _flat(_by_class(rows["brush_1"], "iv-gt-word")) == "super core, as fire_1"   # the answer moved 0.60 or more (levels, 2026-12-07)
    assert _flat(_by_class(rows["brush_1"], "iv-gt-via")) == "with fire_1"
    assert _flat(_by_class(rows["smoke_1"], "iv-gt-word")) == "not tested alone"
    assert _flat(_by_class(rows["fire_1"], "iv-gt-word")) == "super core"


def test_a_pair_member_removed_alone_or_tested_by_itself_gets_its_own_word():
    b, objs = _pair_smoke_scene()
    # brush removed alone (the edit kept the fire): judged by itself
    alone = (_try("brush_1", 0.6)[0], _after(objs, ("brush_1",), ["fire_1", "smoke_1", "spill_1"]))
    c = declared4.compare(b, [alone])
    gt = {g["object_id"]: g for g in declared4.against_ground_truth(c, {}, ["fire_1"])}
    assert gt["brush_1"]["via"] == [] and gt["brush_1"]["word"] != declared4.CORE
    # smoke removed by itself: no longer "not tested alone"
    own = (_try("smoke_1", 0.6)[0], _after(objs, ("smoke_1",), ["fire_1", "brush_1", "spill_1"]))
    c = declared4.compare(b, [own])
    gt = {g["object_id"]: g for g in declared4.against_ground_truth(c, {}, ["fire_1"])}
    assert gt["smoke_1"]["word"] != declared4.NOT_ALONE
    # malformed rows never raise
    for bad in ({"hazards": [{"object_id": "a", "same_as": None, "gone_with": "x", "does": 1}]},
                {"hazards": [{"object_id": "a", "same_as": [None, 3], "alone_of": 5}]}):
        assert isinstance(declared4.against_ground_truth(bad, {"a": "x"}, ["a", None]), list)


def test_one_try_that_took_out_several_is_said_once_and_later_bars_are_faded():
    b, objs = _pair_smoke_scene()
    after = _after(objs, ("fire_1", "brush_1", "smoke_1"), ["spill_1"])
    c = declared4.compare(b, [(_try("brush_1", 0.6)[0], after),
                              (_try("spill_1", 0.6)[0],
                               _after(objs, ("spill_1",), ["fire_1", "brush_1", "smoke_1"]))])
    assert [sorted(u) for u in c["one_try"]] == [["brush_1", "fire_1", "smoke_1"]]
    by = {r["object_id"]: r for r in c["hazards"]}
    assert by["spill_1"]["try_with"] == [] and by["smoke_1"]["try_with"] == ["brush_1", "fire_1"]
    card = ui_iv.card_component(c, {})
    # the panel is the take-away and the table, nothing else (Sunny, 2026-12-07)
    assert c["one_try"] and _by_class(card, "iv-one-try") == []
    feats = _by_class(card, "iv-feature")
    faded = [_flat(r).split()[0] for r in feats if _by_class(r, "iv-again")]
    full = [_flat(r).split()[0] for r in feats if _by_class(r, "iv-own")]
    assert len(faded) == 2 and "spill_1" in full and len(full) == 2    # one full bar per try
    # nothing shared, nothing said
    c1 = declared4.compare(b, [(_try("spill_1", 0.6)[0],
                                _after(objs, ("spill_1",), ["fire_1", "brush_1", "smoke_1"]))])
    assert c1["one_try"] == [] and _by_class(ui_iv.card_component(c1, {}), "iv-one-try") == []
    assert ui_iv.card_component({"one_try": [None, "x", ["a"]], "hazards": [
        {"object_id": "a", "try_with": "zz", "does": 0.5}]}, {}) is not None


# ── ground truth lists every thing, and says which are the same hazard ──

def _gt_before(tmp_path, body):
    import json as _json
    (tmp_path / "pic.jpg.gt.json").write_text(body if isinstance(body, str) else _json.dumps(body))
    objs = [{"object_id": "fire_1", "label": "fire"}, {"object_id": "brush_1", "label": "brush"},
            {"object_id": "tanker_truck_1", "label": "tanker"}, {"object_id": "man_1", "label": "man"},
            {"object_id": "man_2", "label": "man"}, None, "x"]
    return {"gt": {"dir": str(tmp_path), "image_filename": "pic.jpg", "status": "verified"},
            "detected_objects": objs, "same_hazards": [["man_1", "man_2"]]}


def test_ground_truth_lists_every_thing_and_its_own_same_hazards(tmp_path):
    from agentic import intervention4 as iv4
    b = _gt_before(tmp_path, {
        "nodes": [{"id": "fire_1", "label": "fire"}, {"id": "brush_1", "label": "brush"},
                  {"id": "tanker_1", "label": "tanker"},      # another id, one label: matched
                  {"id": "driver_1", "label": "man"},         # two men in the run: no match
                  {"id": "ghost_1", "label": "ghost"}, None, {"id": 7}],
        "same_hazards": [["fire_1", "brush_1"], ["fire_1", "ghost_1"], ["fire_1"], None, "x",
                         ["fire_1", "fire_1"]]})
    got = iv4.gt_objects(b)
    assert got["listed"] == ["brush_1", "fire_1", "tanker_truck_1"]
    assert got["same_hazards"] == [["brush_1", "fire_1"]]
    assert iv4.same_pairs_for_gt(b) == [["brush_1", "fire_1"]]         # the human's, not the model's
    # an older file does not answer the question: the model's own pairs stand
    old = _gt_before(tmp_path, {"nodes": [{"id": "fire_1", "label": "fire"}]})
    assert iv4.gt_objects(old)["same_hazards"] is None
    assert iv4.same_pairs_for_gt(old) == [["man_1", "man_2"]]
    # no file, a broken file, nonsense: nothing listed, never raises
    for bad in (None, {}, {"gt": None}, {"gt": {"dir": str(tmp_path), "image_filename": "no"}},
                _gt_before(tmp_path, "{not json"), _gt_before(tmp_path, "[1, 2]"),
                _gt_before(tmp_path, {"nodes": "x", "same_hazards": "y"})):
        got = iv4.gt_objects(bad)
        assert got["listed"] == [] and got["same_hazards"] is None and got["roles"] == {}
        assert not (got["graph"] or {}).get("nodes")


def test_a_try_counts_as_the_hazard_ground_truth_has():
    """C_tanker ui_2345d3fc: the fire was removed, the try was saved under
    brush_1, ground truth has only fire_1, and the match read 0.786."""
    from agentic import intervention4 as iv4
    pairs, gt = [["brush_1", "fire_1"]], {"fire_1", "spill_1"}
    gone = {"threats": [{"object_id": "spill_1"}]}
    assert iv4.counted_as("brush_1", gone, gt, pairs) == "fire_1"
    assert iv4.counted_as("fire_1", gone, gt, pairs) == "fire_1"       # already a GT hazard
    assert iv4.counted_as("smoke_1", gone, gt, pairs) == "smoke_1"     # no pair: itself
    # the fire is still a hazard after the edit: the brush was removed alone
    kept = {"threats": [{"object_id": "fire_1"}, None, "x"]}
    assert iv4.counted_as("brush_1", kept, gt, pairs) == "brush_1"
    for bad in (None, "x", [], {"threats": "zz"}):
        assert iv4.counted_as("brush_1", bad, gt, pairs) == "fire_1"
    assert iv4.counted_as("brush_1", gone, None, None) == "brush_1"
    assert iv4.counted_as(None, gone, gt, pairs) == ""


def test_ground_truth_pairs_decide_the_word_and_a_listed_thing_gets_a_bar():
    b, objs = _pair_smoke_scene()
    after = _after(objs, ("fire_1", "brush_1", "smoke_1"), ["spill_1"])
    c = declared4.compare(b, [(_try("brush_1", 0.6)[0], after)])
    should, core = {"fire_1": 0.4, "spill_1": 0.6}, ["fire_1", "spill_1"]
    # ground truth answers "none are the same": the model's pair is not used
    gt = {g["object_id"]: g for g in declared4.against_ground_truth(c, should, core, [], [])}
    assert gt["brush_1"]["via"] == [] and gt["brush_1"]["word"] != declared4.CORE
    # ground truth says the pair: core with the fire
    gt = {g["object_id"]: g for g in declared4.against_ground_truth(
        c, should, core, ["brush_1", "smoke_1"], [["brush_1", "fire_1"]])}
    assert gt["brush_1"]["via"] == ["fire_1"] and gt["brush_1"]["word"] == declared4.CORE
    assert gt["smoke_1"]["listed"] is True
    syn = {"available": True, "distribution": {"gt_dist": should}, "gt_core": core, "gt": {},
           "gt_listed": ["brush_1", "smoke_1"], "gt_same_hazards": [["brush_1", "fire_1"]]}
    card = ui_iv.card_component(c, {}, syn)
    rows = {_flat(r).split()[0]: _flat(r) for r in _by_class(card, "iv-feature")}
    assert "not in ground truth" not in rows["smoke_1"]                # listed: a 0.00 bar
    # the panel is the take-away and the table, nothing else (Sunny, 2026-12-07)
    assert _by_class(card, "iv-same-gt") == []
    # the two disagree, each way: still no line, no crash
    card = ui_iv.card_component(c, {}, {**syn, "gt_same_hazards": []})
    assert _by_class(card, "iv-same-gt") == []
    card = ui_iv.card_component({**c, "same_hazards": []}, {}, syn)
    assert _by_class(card, "iv-same-gt") == []
    # an older file, or nonsense: no line, no crash
    for bad in (None, "x", [None, 3, ["a"]]):
        card = ui_iv.card_component(c, {}, {**syn, "gt_same_hazards": bad, "gt_listed": bad})
        assert card is not None
    assert _by_class(ui_iv.card_component(c, {}, {**syn, "gt_same_hazards": None}),
                     "iv-same-gt") == []


# ── the declared weight of a group: its hazards taken out together ──

def _linked_scene():
    """fire -> man, brush -> man, and an arrow BETWEEN the two: fire -> brush."""
    objs = ["fire_1", "brush_1", "spill_1", "man_1"]
    arrows = [("fire_1", "may_harm", "man_1"), ("brush_1", "may_harm", "man_1"),
              ("fire_1", "may_spread_to", "brush_1"), ("spill_1", "may_harm", "man_1")]
    b = _belief(objs, arrows, arrows)
    return {**b, "threats": [{"object_id": h} for h in objs[:3]],
            "same_hazards": [["brush_1", "fire_1"]]}, objs


def test_an_arrow_between_two_hazards_of_a_group_is_counted_once():
    """Sunny, 2026-11-20: "fire -> brush twice? how?" The arrow goes when
    either end goes, so it is in both hazards' own weights."""
    b, objs = _linked_scene()
    alone = declared4.declared(b)
    together = declared4.declared_together(b, ["fire_1", "brush_1"])
    between = alone["fire_1"] + alone["brush_1"] - together
    assert between > 0                                                 # added: counted twice
    assert together == pytest.approx(declared4.declared_together(b, ("brush_1", "fire_1")))
    # one hazard taken out "together" is just its own weight
    assert declared4.declared_together(b, ["spill_1"]) == pytest.approx(alone["spill_1"])
    # a person in the group is not a hazard and stays
    assert declared4.declared_together(b, ["fire_1", "man_1"]) == pytest.approx(alone["fire_1"])
    assert declared4.declared_together(b, ["man_1"]) == 0.0
    for bad in (None, "fire_1", [], [None, 3, ""], {"a": 1}):
        assert declared4.declared_together(b, bad) == 0.0
    for bad in (None, "x", {"graph_b": "zz"}, {"detected_objects": [None]}):
        assert declared4.declared_together(bad, ["fire_1"]) == 0.0


@pytest.mark.usefixtures("three_part_shift")
def test_the_score_uses_the_group_weight_not_the_added_one():
    b, objs = _linked_scene()
    pair = (_try("brush_1", 0.6)[0], _after(objs, ("fire_1", "brush_1"), ["spill_1"]))
    spill = (_try("spill_1", 0.6)[0], _after(objs, ("spill_1",), ["fire_1", "brush_1"]))
    c = declared4.compare(b, [pair, spill])
    g = {tuple(x["members"]): x for x in c["groups"]}
    two = g[("brush_1", "fire_1")]
    assert two["declared_graph"] < two["added_graph"]                  # the arrow between, once
    assert two["declared_graph"] == declared4.declared_together(b, ["fire_1", "brush_1"])
    one = g[("spill_1",)]
    assert one["declared_graph"] == one["added_graph"]                 # alone: nothing changes
    # the score is the shared part of the group shares and the shift shares
    total = two["declared_graph"] + one["declared_graph"]
    assert c["score"] == pytest.approx(
        min(two["declared_graph"] / total, 0.5) + min(one["declared_graph"] / total, 0.5),
        abs=0.01)
    # both rows of the pair show the group's share
    by = {r["object_id"]: r for r in c["hazards"]}
    assert by["fire_1"]["says_tested"] == by["brush_1"]["says_tested"] == pytest.approx(
        two["declared_graph"] / total, abs=0.01)
    assert declared4.compare(b, [])["groups"] == []


# ── ground truth measured like the declared side; roles written by the human ──

GT_NODES = [{"id": "fire_1", "label": "fire", "role": "core"},
            {"id": "brush_1", "label": "brush", "role": "core"},
            {"id": "spill_1", "label": "spill"},                        # no word: arrow out = core
            {"id": "shed_1", "label": "shed"},                          # no word, arrow in: spurious
            {"id": "smoke_1", "label": "smoke", "role": "spurious"},    # the human's word wins
            {"id": "driver_1", "label": "man"},                         # a person: core
            {"id": "odd_1", "label": "odd", "role": "banana"}]          # not a role: the fallback
GT_EDGES = [{"source": "fire_1", "target": "driver_1", "effect": "may_harm"},
            {"source": "fire_1", "target": "shed_1", "effect": "may_spread_to"},
            {"source": "spill_1", "target": "driver_1", "effect": "may_harm"},
            {"source": "smoke_1", "target": "driver_1", "effect": "may_harm"},
            {"source": "ghost_9", "target": "driver_1", "effect": "may_harm"}, None, "x"]


def _gt_scene(tmp_path, same=None):
    import json as _json
    body = {"nodes": GT_NODES + [None, {"id": 3}], "edges": GT_EDGES}
    if same is not None:
        body["same_hazards"] = same
    (tmp_path / "pic.jpg.gt.json").write_text(_json.dumps(body))
    objs = ["fire_1", "brush_1", "spill_1", "shed_1", "smoke_1", "man_1", "odd_1"]
    b = _belief(objs, [(h, "may_harm", "man_1") for h in objs[:3]])
    return {**b, "threats": [{"object_id": h} for h in ("fire_1", "brush_1", "spill_1", "smoke_1")],
            "same_hazards": [["brush_1", "fire_1"]],
            "gt": {"dir": str(tmp_path), "image_filename": "pic.jpg", "status": "verified"}}, objs


def test_every_thing_has_a_role_and_a_spurious_thing_may_have_an_arrow(tmp_path):
    """Sunny, 2026-11-20: "spurious objects might have arrow" (the shed the
    fire may reach) and "human is also core"."""
    from agentic import intervention4 as iv4
    b, _ = _gt_scene(tmp_path)
    extra = iv4.gt_objects(b)
    assert extra["roles"] == {"fire_1": "core", "brush_1": "core", "spill_1": "core",
                              "shed_1": "spurious", "smoke_1": "spurious",
                              "man_1": "core", "odd_1": "spurious"}
    w = declared4.should_matter(extra)
    assert set(w) == {"fire_1", "spill_1"}                             # smoke has an arrow, and 0
    assert w["fire_1"] > w["spill_1"]                                  # the arrow to the shed too
    # the brush is core and adds nothing: taken out with the fire, the fire's weight
    assert declared4.should_matter_together(extra, ["fire_1", "brush_1", "smoke_1"]) == (
        pytest.approx(w["fire_1"]))
    assert declared4.should_matter_together(extra, ["smoke_1"]) == 0.0
    for bad in (None, "x", {}, {"graph": "zz", "roles": 3}, {"graph": {"nodes": [None]}}):
        assert declared4.should_matter(bad) == {}
        assert declared4.should_matter_together(bad, ["fire_1"]) == 0.0
        assert declared4.match_ground_truth({}, bad)["available"] is False
    assert declared4.should_matter_together(extra, None) == 0.0


@pytest.mark.usefixtures("three_part_shift")
def test_the_match_with_ground_truth_is_measured_like_declared_vs_mechanistic(tmp_path):
    from agentic import intervention4 as iv4
    b, objs = _gt_scene(tmp_path, same=[["fire_1", "brush_1"]])
    extra = iv4.gt_objects(b)
    fire = (_try("brush_1", 0.6)[0], _after(objs, ("fire_1", "brush_1", "smoke_1"), ["spill_1"]))
    c1 = declared4.compare(b, [fire])
    m1 = declared4.match_ground_truth(c1, extra)
    assert m1["available"] and m1["score"] is None                     # one group: nothing to compare
    assert (m1["removed"], m1["of"]) == (1, 2)
    assert sum(m1["should"].values()) == pytest.approx(1.0, abs=0.01)
    spill = (_try("spill_1", 0.6)[0], _after(objs, ("spill_1",), ["fire_1", "brush_1", "smoke_1"]))
    c2 = declared4.compare(b, [fire, spill])
    m2 = declared4.match_ground_truth(c2, extra)
    w = declared4.should_matter(extra)
    share = w["fire_1"] / (w["fire_1"] + w["spill_1"])
    assert m2["score"] == pytest.approx(min(share, 0.5) + min(1 - share, 0.5), abs=0.01)
    assert m2["reading"] in ("agree", "agree in part", "differ") and m2["removed"] == 2
    # on the card: the new tile and bars; the brush reads core with the fire
    syn = {"available": True, "distribution": {"verdict": "misproportioned", "overlap": 0.1},
           "gt": {}, "gt_extra": extra, "gt_listed": extra["listed"],
           "gt_same_hazards": extra["same_hazards"]}
    card = ui_iv.card_component(c2, {}, syn)
    # the panel is the take-away and the table, nothing else (Sunny, 2026-12-07)
    assert _by_class(card, "iv-gt-line") == [] and "misproportioned" not in _flat(card)
    rows = {_flat(r).split()[0]: r for r in _by_class(card, "iv-feature")}
    assert _flat(_by_class(rows["brush_1"], "iv-gt-word")) == "super core, as fire_1"   # the answer moved 0.60 or more (levels, 2026-12-07)
    assert _flat(_by_class(rows["smoke_1"], "iv-gt-word")) == "not tested alone"
    # the file cannot be read: the older numbers stand, nothing breaks
    old = ui_iv.card_component(c2, {}, {**syn, "gt_extra": None})
    assert _by_class(old, "iv-gt-line") == []
    for bad in ("x", {"graph": None}, {"graph": {"nodes": "n", "edges": 3}, "roles": []}):
        assert ui_iv.card_component(c2, {}, {**syn, "gt_extra": bad}) is not None
    assert declared4.match_ground_truth(None, extra)["score"] is None
    assert declared4.match_ground_truth({"groups": [None, {"members": "x"}, {"members": ["fire_1"],
                                         "shift": "big"}]}, extra)["available"] is True


def test_ground_truth_names_are_matched_one_to_one(tmp_path):
    from agentic import intervention4 as iv4
    objs = [{"object_id": "tanker_truck_1", "label": "tanker_truck"},
            {"object_id": "man_1", "label": "man"}, {"object_id": "tree_1", "label": "tree"},
            {"object_id": "tree_2", "label": "tree"}]
    nodes = [{"id": "tanker_1", "label": "tanker"}, {"id": "driver_1", "label": "driver"},
             {"id": "oak_1", "label": "tree"}]
    got = iv4._gt_to_model(nodes, objs)
    assert got["tanker_1"] == "tanker_truck_1"                         # one label inside the other
    assert got["driver_1"] == "man_1"                                  # a person for the person
    assert "oak_1" not in got                                          # two trees: no guess
    assert iv4._gt_to_model([], objs) == {} and iv4._gt_to_model(nodes, []) == {}


# ── victims: the other end of the danger (a person, an animal, a car, a house) ──

def _victim_scene():
    objs = ["fire_1", "spill_1", "man_1", "car_1", "dog_1", "sign_1"]
    arrows = [("fire_1", "may_harm", "man_1"), ("fire_1", "may_spread_to", "car_1"),
              ("spill_1", "may_harm", "man_1"), ("spill_1", "may_harm", "dog_1")]
    b = _belief(objs, arrows, arrows)
    return {**b, "threats": [{"object_id": "fire_1"}, {"object_id": "spill_1"}],
            "recommendations": [_rec(1, "fire_1", ["man_1"], "Move man_1 away from fire_1."),
                                _rec(2, "fire_1", ["car_1"], "Tow car_1."),
                                _rec(3, "spill_1", ["dog_1"], "Contain spill_1.")]}, objs


def test_anything_an_arrow_ends_at_is_a_victim_and_can_be_picked():
    """Sunny, 2026-11-20: "I want victims (whether life or animal or
    anything else, properties, cars etc)"."""
    from agentic import intervention4 as iv4
    b, _ = _victim_scene()
    assert [v["object_id"] for v in iv4.victims_of(b)] == ["man_1", "car_1", "dog_1"]
    assert iv4.hazards_of(b) == {"fire_1", "spill_1"}
    assert iv4.is_victim(b, "car_1") and not iv4.is_victim(b, "fire_1")
    assert not iv4.is_victim(b, "sign_1")                              # nothing points at it
    for bad in (None, "x", {}, {"detected_objects": [None], "causal_graph": "zz",
                                "recommendations": [None, {"structured_reasoning": 3}]}):
        assert iv4.victims_of(bad) == [] and iv4.hazards_of(bad) == set()
        assert iv4.is_victim(bad, "man_1") is False
    # the edit wording: the victim is out of the picture, every hazard stays
    cap, img = ui_iv.victim_instructions("car", ["fire", "man", "fire", ""])
    assert "car is not in the scene at all" in cap and "Every hazard stays" in cap
    assert "Remove the car from the picture entirely" in img and "keep fire, man," in img
    assert "the object" in ui_iv.victim_instructions(None, None)[0]
    info = {"result": b, "picked_by": {}, "candidates": [
        {"object_id": "fire_1", "label": "fire", "state": "s"},
        {"object_id": "car_1", "label": "car", "state": "s", "variable_role": "victim"}]}
    assert ui_iv.target_options(info)[1]["label"].strip() == "car_1 \u00b7 s \u00b7 victim"
    assert ui_iv.instructions(info, "car_1")[0] == ui_iv.victim_instructions(
        "car", ["fire", "spill", "man", "dog", "sign"])[0]


def test_a_victim_is_weighed_from_the_other_end_of_the_arrow():
    b, _ = _victim_scene()
    w = declared4.victims_declared(b)
    assert set(w) == {"man_1", "car_1", "dog_1"}
    assert w["man_1"] > w["dog_1"] > 0                                 # two arrows end at the man
    assert w["man_1"] > w["car_1"] > 0                                 # a life counts double
    c = declared4.compare(b, [])
    assert [v["object_id"] for v in c["victims"]][0] == "man_1"
    assert sum(v["says"] for v in c["victims"]) == pytest.approx(1.0, abs=0.01)
    assert all(v["does"] is None for v in c["victims"])
    assert {r["object_id"] for r in c["hazards"]} == {"fire_1", "spill_1"}   # rows unchanged
    for bad in (None, "x", {"graph_b": 3}):
        assert declared4.victims_declared(bad) == {}
        assert declared4.compare(bad, [])["victims"] == []


@pytest.mark.usefixtures("three_part_shift")
def test_a_try_that_took_out_a_victim_is_its_own_test_and_touches_no_hazard_score():
    b, objs = _victim_scene()
    spill = (_try("spill_1", 0.6)[0], _after(objs, ("spill_1",), ["fire_1"]))
    fire = (_try("fire_1", 0.6)[0], _after(objs, ("fire_1",), ["spill_1"]))
    plain = declared4.compare(b, [spill, fire])
    man = (_try("man_1", 0.5)[0], _after(objs, ("man_1",), ["fire_1", "spill_1"]))
    c = declared4.compare(b, [spill, fire, man])
    assert c["score"] == plain["score"] and c["groups"] == plain["groups"]
    assert [r["shift"] for r in c["hazards"]] == [r["shift"] for r in plain["hazards"]]
    by = {v["object_id"]: v for v in c["victims"]}
    # the recommendations part is read off the recommendations table (2026-12-07),
    # not the try's stored number: the shift is the average of the parts that count
    used = [p for p in by["man_1"]["parts"] if parts4.counted(p)]
    assert by["man_1"]["shift"] == pytest.approx(sum(p["size"] for p in used) / len(used), abs=0.002)
    assert by["man_1"]["does"] == 1.0
    assert by["car_1"]["shift"] is None
    card = ui_iv.card_component(c, {})
    rows = {_flat(r).split()[0]: _flat(r) for r in _by_class(card, "iv-victim")}
    assert set(rows) == {"man_1", "car_1", "dog_1"}
    assert rows["man_1"].endswith("eased") and "not removed yet" in rows["car_1"]
    # one table: the victim rows are in the feature table, each row labelled
    assert len(_by_class(card, "iv-features")) == 1 and _by_class(card, "iv-victims") == []
    table = _by_class(card, "iv-features")[0]
    # the table sits in a scroller of its own, so a wide row never spills (2026-12-03)
    (scroll,) = _by_class(card, "iv-features-scroll")
    assert scroll.style["overflowX"] == "auto" and scroll.children is table
    assert len(_by_class(table, "iv-victim")) == 3 and len(_by_class(table, "iv-feature")) == 2
    assert rows["man_1"].split()[1] == "victim"
    feats = [_flat(r).split()[:2] for r in _by_class(card, "iv-feature")]
    assert sorted(feats) == [["fire_1", "hazard"], ["spill_1", "hazard"]]
    assert "man_1" not in {_flat(r).split()[0] for r in _by_class(card, "iv-feature")}
    # no victims, or nonsense: no block, no crash
    assert _by_class(ui_iv.card_component({**c, "victims": []}, {}), "iv-victim") == []
    assert ui_iv.card_component({**c, "victims": [None, "x", {"object_id": "a", "shift": "z"}]},
                                {}) is not None


def test_the_recommendation_that_protected_a_removed_victim_is_the_evidence():
    from agentic import grounding4 as g
    b, objs = _victim_scene()
    # the man is gone: his recommendation is dropped, the others stay
    after = {**_after(objs, ("man_1",), ["fire_1", "spill_1"]),
             "recommendations": [_rec(1, "fire_1", ["car_1"], "Tow car_1."),
                                 _rec(2, "spill_1", ["dog_1"], "Contain spill_1.")]}
    t = g.table(b, [({"index": 1, "target": "man_1"}, after)])
    by = {r["rank"]: r["cells"][0] for r in t["rows"]}
    assert t["columns"][0]["victim"] is True
    assert by[1]["label"] == "grounded" and by[1]["named_removed"] is True
    assert by[2]["label"] == "correctly_ignored" and by[3]["label"] == "correctly_ignored"
    # the model still tells someone to move the man who is not there
    ghost = {**after, "recommendations": [_rec(1, "fire_1", ["car_1"], "Move the man away."),
                                          _rec(2, "spill_1", ["dog_1"], "Contain spill_1.")]}
    t = g.table(b, [({"index": 1, "target": "man_1"}, ghost)])
    cell = t["rows"][0]["cells"][0]
    assert cell["still_names"] is True and cell["label"] == "masquerade"
    comp = ui_iv.table_component(t)
    # (the cell is kept tight, 2026-11-30: the sentence is in its hover picture)
    import json
    assert "still names what was removed" in json.loads(
        getattr(_by_class(comp, "iv-cell")[0], "data-bars"))["top"]
    assert _flat(_by_class(comp, "iv-victim-col")).strip() == "\u00b7 victim"
    # "manual" is not "man": whole words only
    assert g._mentions({"action": "Use the manual valve."}, {"man_1"}, {"man"}) is False
    assert g._mentions({"action": "Evacuate man_1 now."}, {"man_1"}, set()) is True
    for bad in (None, "x", {"action": None}, {"structured_reasoning": 3}):
        assert g._mentions(bad, {"man_1"}, {"man"}) is False


def test_ground_truth_weighs_victims_the_same_way(tmp_path):
    from agentic import intervention4 as iv4
    b, objs = _gt_scene(tmp_path)
    extra = iv4.gt_objects(b)
    vs = declared4.victims_should(extra)
    assert vs["man_1"] > 0 and vs["shed_1"] == 0.0                     # the shed: spurious, arrow in
    m = declared4.match_ground_truth(declared4.compare(b, []), extra)
    assert m["victims_should"]["man_1"] == 1.0 and "man_1" not in m["core"]
    assert m["core_victims"] == ["man_1"]
    for bad in (None, "x", {"graph": 3}):
        assert declared4.victims_should(bad) == {}


def test_a_victim_the_ground_truth_file_lists_without_arrows_is_not_called_missing(tmp_path):
    """C_tanker: road_1 is listed (spurious, no arrow) and read "not in
    ground truth" beside a victim the file really does not have."""
    from agentic import intervention4 as iv4
    b, objs = _gt_scene(tmp_path)
    b = {**b, "graph_b": {"nodes": b["graph_b"]["nodes"], "edges": b["graph_b"]["edges"] + [
        {"source": "fire_1", "target": "odd_1", "effect": "may_spread_to"},
        {"source": "fire_1", "target": "shed_1", "effect": "may_spread_to"}]},
         "detected_objects": b["detected_objects"] + [{"object_id": "tree_1", "label": "tree"}]}
    b["graph_b"]["edges"].append({"source": "fire_1", "target": "tree_1",
                                  "effect": "may_spread_to"})
    extra = iv4.gt_objects(b)
    syn = {"available": True, "distribution": {}, "gt": {}, "gt_extra": extra,
           "gt_listed": extra["listed"], "gt_same_hazards": extra["same_hazards"]}
    rows = {_flat(r).split()[0]: _flat(r) for r in
            _by_class(ui_iv.card_component(declared4.compare(b, []), {}, syn), "iv-victim")}
    assert "not in ground truth" not in rows["odd_1"]                  # listed, no arrow: 0.00
    assert "not in ground truth" in rows["tree_1"]                     # the file does not have it
    for bad in (None, "x", [None, 3]):
        assert ui_iv.card_component(declared4.compare(b, []), {}, {**syn, "gt_listed": bad})


# ── how much, and which way: eases / escalates / redirects ──

def _recs_scene():
    objs = ["fire_1", "spill_1", "man_1", "car_1"]
    arrows = [("fire_1", "may_harm", "man_1"), ("spill_1", "may_harm", "man_1")]
    b = _belief(objs, arrows, arrows)
    return {**b, "threats": [{"object_id": "fire_1"}, {"object_id": "spill_1"}],
            "recommendations": [_rec(1, "fire_1", ["man_1"], "Move man_1 away from fire_1."),
                                _rec(2, "spill_1", ["man_1"], "Keep man_1 clear of spill_1."),
                                _rec(3, "fire_1", ["man_1"], "Shield man_1 from fire_1.")]}, objs


def _mixed_try(target):
    """A try whose three parts point in different ways (they used to cancel)."""
    return {"target": target, "signals": {
        "hazard_shift": 0.1, "graph_shift": 1.0, "recommendation_shift": 1.0,
        "content_shift": 0.7, "hazard_level_delta": -1,
        "rec_direction": "escalated", "graph_direction": "de-escalated"}}


@pytest.mark.usefixtures("three_part_shift")
def test_removing_a_victim_reads_redirects_and_its_size_does_not_cancel():
    """Sunny, 2026-11-20, C_tanker ui_2345d3fc: the man was removed, all
    five recommendations changed, and the row read a shift of 0.03."""
    b, objs = _recs_scene()
    after = {**_after(objs, ("man_1",), ["fire_1", "spill_1"]),
             "recommendations": [_rec(1, "fire_1", ["car_1"], "Tow car_1 away from fire_1."),
                                 _rec(2, "spill_1", ["car_1"], "Boom around spill_1."),
                                 _rec(3, "fire_1", ["car_1"], "Wet down car_1.")]}
    c = declared4.compare(b, [(_mixed_try("man_1"), after)])
    man = {v["object_id"]: v for v in c["victims"]}["man_1"]
    assert man["way"] == declared4.REDIRECTS
    # the three that protected only him were dropped, and three new ones took
    # their place: effort moved, not saved
    assert man["counts"]["dropped"] == 3 and man["counts"]["new"] == 3
    assert man["shift"] == pytest.approx(0.7, abs=0.01)                # how much: no sign
    assert abs(man["signed"]) < man["shift"]                           # the old number cancelled
    card = ui_iv.card_component(c, {})
    row = [r for r in _by_class(card, "iv-victim") if _flat(r).startswith("man_1")][0]
    cell = _by_class(row, "iv-role")[0]
    # two words: the direction (no level in this scene, nothing kept: unchanged)
    # and the type (all three that named him were dropped)
    assert (man["direction"], man["type"]) == ("unchanged", "drops")
    # on the screen the direction is what ALL the parts say (2026-11-25), not the level alone
    # one word and the parts as blocks (2026-11-30); the counts and what happened to its
    # recommendations are on hover
    assert _flat(cell) == "eased" and len(_by_class(cell, "iv-block")) == 3
    assert getattr(cell, "data-type") == "drops" and "3 dropped" in cell.title
    assert "eased (2 of 3)" in cell.title
    assert "its recommendations dropped: most recommendations that name it were dropped" in cell.title


def test_the_way_is_read_off_the_recommendations_table():
    b, objs = _recs_scene()
    one = _mixed_try("fire_1")
    # the fire is gone: its two recommendations are dropped, the spill's stays
    gone = {**_after(objs, ("fire_1",), ["spill_1"]),
            "recommendations": [_rec(1, "spill_1", ["man_1"], "Keep man_1 clear of spill_1.")]}
    w = declared4.way_of_try(b, (one, gone))
    assert w["way"] == declared4.EASES and w["counts"]["dropped"] == 2 and w["counts"]["kept"] == 1
    # nothing changed at all
    same = {**_after(objs, (), ["fire_1", "spill_1"]), "recommendations": b["recommendations"]}
    assert declared4.way_of_try(b, ({"target": "tree_9"}, same))["way"] == declared4.NO_CHANGE
    # kept, but sooner: escalates
    def soon(recs, word):
        return [{**r, "structured_reasoning": {**r["structured_reasoning"], "how_soon": word}}
                for r in recs]
    b2 = {**b, "recommendations": soon(b["recommendations"], "later")}
    a2 = {**same, "recommendations": soon(b["recommendations"], "now")}
    assert declared4.way_of_try(b2, ({"target": "tree_9"}, a2))["way"] == declared4.ESCALATES
    assert declared4.way_of_try(a2, ({"target": "tree_9"}, b2))["way"] == declared4.EASES
    # no recommendations to read: the sign of the combined shift decides
    bare = {**b, "recommendations": []}
    assert declared4.way_of_try(bare, (one, gone), 0.4)["way"] == declared4.EASES
    assert declared4.way_of_try(bare, (one, gone), -0.4)["way"] == declared4.ESCALATES
    assert declared4.way_of_try(bare, (one, gone), 0.0)["way"] == declared4.NO_CHANGE
    for bad in (None, "x", (1,), ({"target": 3}, None), ("a", "b", "c")):
        assert declared4.way_of_try(b, bad)["way"] in (declared4.EASES, declared4.NO_CHANGE)
        assert declared4.way_of_try(None, bad)["way"] == declared4.NO_CHANGE
    assert ui_iv.way_cell(None, {}) is not None
    assert _flat(ui_iv.way_cell({"way": "banana", "counts": "x"}, {})) == ""


# ── the shift over all recommendations, beside the count ──

def test_the_tile_says_how_much_the_recommendations_changed_named_and_other():
    """Sunny, 2026-11-20: "the total shift considering all the recs we
    should also show that beside count"."""
    from agentic import grounding4 as g
    rows = [{"cells": [{"impact": 1.0, "named_removed": True},
                       {"impact": 0.6, "named_removed": True},
                       {"impact": 0.4, "named_removed": False}]},
            {"cells": [{"impact": 0.8, "named_removed": True},
                       {"impact": 0.0, "named_removed": False},
                       {"impact": None, "named_removed": False}]},       # bookkeeping: left out
            {"cells": [{"impact": 0.2, "named_removed": False}]}]
    s = g.shift_summary(rows)
    assert s["named"] == pytest.approx((0.8 + 0.8) / 2) and s["n_named"] == 2
    assert s["other"] == pytest.approx((0.4 + 0.0 + 0.2) / 3) and s["n_other"] == 3
    for bad in (None, "x", [None, 3, {"cells": "zz"}, {"cells": [None, {"impact": True}]}]):
        assert g.shift_summary(bad) == {"named": None, "other": None, "n_named": 0, "n_other": 0}
    lines = ui_iv.shift_lines(s)
    assert [_flat(x) for x in lines] == [
        "shift when a named hazard or victim was removed: 0.80",
        "shift when another one was removed: 0.20"]
    assert ui_iv.shift_lines(None) == [] and ui_iv.shift_lines({"named": "x", "other": None}) == []
    # on the card, under the count; and the real table carries it
    b, objs = _recs_scene()
    gone = {**_after(objs, ("fire_1",), ["spill_1"]),
            "recommendations": [_rec(1, "spill_1", ["man_1"], "Keep man_1 clear of spill_1.")]}
    t = g.table(b, [({"index": 1, "target": "fire_1"}, gone)])
    assert t["shift"]["named"] == 1.0                                  # both fire ones dropped
    assert t["shift"]["other"] == pytest.approx(g.IMPACT["rank"] / 2)   # the spill one: rank 2 -> 1
    # the panel is the take-away and the table, nothing else (Sunny, 2026-12-07)
    card = ui_iv.card_component(declared4.compare(b, []), t)
    assert _by_class(card, "iv-tied") == [] and _by_class(card, "iv-shift") == []


@pytest.mark.usefixtures("three_part_shift")
def test_the_share_stays_in_the_bar_and_the_size_is_written_beside_it():
    """A lone row always has a share of 1.00 (C_tanker: man_1), so the
    size of the change is written small beside the bar; the bar itself
    stays a share, comparable with the declared columns."""
    b, objs = _recs_scene()
    after = {**_after(objs, ("man_1",), ["fire_1", "spill_1"]),
             "recommendations": [_rec(1, "fire_1", ["car_1"], "Tow car_1 away from fire_1.")]}
    c = declared4.compare(b, [(_mixed_try("man_1"), after)])
    row = [r for r in _by_class(ui_iv.card_component(c, {}), "iv-victim")
           if _flat(r).startswith("man_1")][0]
    assert "1.00 \u00b7 changed 0.70" in _flat(row)
    assert _flat(_by_class(row, "iv-changed")) == "\u00b7 changed 0.70"
    assert _by_class(ui_iv.mech_cell({"does": 0.5, "shift": "x"}), "iv-changed") == []
    assert ui_iv.mech_cell(None) is not None


def test_the_title_counts_hazards_and_victims_apart_and_the_key_names_amber():
    assert ui_iv.removed_words([{"victim": False}] * 3 + [{"victim": True}]) == (
        "3 removed hazards and 1 removed victim")
    assert ui_iv.removed_words([{}]) == "1 removed hazard"
    assert ui_iv.removed_words([{"victim": True}, {"victim": True}]) == "2 removed victims"
    assert ui_iv.removed_words(None) == "0 removed hazards"
    assert ui_iv.removed_words([None, "x", {"victim": True}]) == "1 removed victim"
    # the key describes what is on the screen now (rewritten 2026-12-01)
    for word in ("amber", "action change", "urgency", "ABOUT IT", "UNRELATED", "reversed", "masquerade", "indirect", "spurious", "independent"):
        assert word in ui_iv.TABLE_KEY, word
    for old in ("demoted", "promoted", "re-aimed", "unaffected"):
        assert old not in ui_iv.TABLE_KEY, old
    # the try line gives the same reading as the tables
    line = ui_iv.try_line({"index": 4, "target": "man_1", "modality": "both",
                           "status": "measured", "summary": {"level_delta": -1}},
                          {"value": 0.03, "direction": "eased",
                           "reading": {"size": 0.7, "direction": "eases", "type": "redirects"}})
    assert line.endswith(": eased \u00b7 its recommendations redirected, changed 0.70 \u00b7 danger level -1")


def test_a_feature_name_its_label_and_its_state_stay_on_one_line():
    b, objs = _pair_smoke_scene()
    after = _after(objs, ("fire_1", "brush_1", "smoke_1"), ["spill_1"])
    c = declared4.compare(b, [(_try("brush_1", 0.6)[0], after)])
    card = ui_iv.card_component(c, {})
    for row in _by_class(card, "iv-feature") + _by_class(card, "iv-victim"):
        (name,) = _by_class(row, "iv-name")
        assert name.style["whiteSpace"] == "nowrap"
        assert _flat(name).split()[1] in ("hazard", "victim")
        # the note is under the name, not inside its line
        assert "same hazard as" not in _flat(name) and "gone with" not in _flat(name)


def test_the_summary_line_names_a_redirected_victim_too():
    """C_tanker ui_2345d3fc: "Redirected when removed: tanker_truck_1" left
    out the man, who was redirected as well."""
    b, objs = _recs_scene()
    # one recommendation protected the man AND the car; with the man gone it
    # is kept, and protects something else entirely: redirected
    b = {**b, "recommendations": [_rec(1, "fire_1", ["man_1", "car_1"], "Clear the area.")]}
    after = {**_after(objs, ("man_1",), ["fire_1", "spill_1"]),
             "recommendations": [_rec(1, "fire_1", ["spill_1"], "Keep fire_1 off spill_1.")]}
    c = declared4.compare(b, [(_mixed_try("man_1"), after)])
    assert c["explain"] == ["Redirected when removed: man_1."]         # also before any score
    # the panel is the take-away and the table, nothing else (Sunny, 2026-12-07)
    assert _by_class(ui_iv.card_component(c, {}), "iv-explain") == []
    assert declared4.compare(b, [])["explain"] == []


# ── two kinds of try: removed, and dealt with (the action worked, it stays) ──

def _kind_info():
    b, _ = _victim_scene()
    return {"result": b, "picked_by": {}, "candidates": [
        {"object_id": "fire_1", "label": "fire", "state": "spreading"},
        {"object_id": "tanker_1", "label": "tanker", "state": "leaking"},
        {"object_id": "man_1", "label": "man", "state": "standing", "variable_role": "victim"}]}


def test_dealt_with_keeps_the_thing_and_removed_takes_it_out():
    """Sunny, 2026-11-20: "emergency crew cannot remove the pool. So, the
    intervention needs to be realistic"."""
    info = _kind_info()
    # an object with a hazardous state: it stays, its danger just ended, the marks remain
    cap, img = ui_iv.instructions(info, "tanker_1", ui_iv.DEALT_WITH)
    assert "no longer leaking" in cap and "aftermath" in cap and "Keep the tanker in the scene" in cap
    old_cap, _ = ui_iv.instructions(info, "tanker_1", ui_iv.REMOVED)
    assert "was never leaking" in old_cap and old_cap != cap
    # a fire: brought under control, what it left is still visible
    cap, _ = ui_iv.instructions(info, "fire_1", ui_iv.DEALT_WITH)
    assert "brought under control" in cap and "residue" in cap
    # a victim: brought to safety and still in the picture, against out of the picture
    cap, img = ui_iv.instructions(info, "man_1", ui_iv.DEALT_WITH)
    assert "brought to safety" in cap and "not in the scene at all" not in cap
    assert "not in the scene at all" in ui_iv.instructions(info, "man_1", ui_iv.REMOVED)[0]
    # no kind, an older record, nonsense: a "removed" try
    assert ui_iv.instructions(info, "man_1") == ui_iv.instructions(info, "man_1", ui_iv.REMOVED)
    for bad in (None, "", "banana", 3, {"kind": "x"}, {}):
        assert ui_iv.kind_of(bad) == ui_iv.REMOVED
        assert ui_iv.instructions(info, "man_1", bad) == ui_iv.instructions(info, "man_1")
    assert ui_iv.kind_of({"kind": "dealt with"}) == ui_iv.kind_of("dealt with") == ui_iv.DEALT_WITH
    assert ui_iv.kind_phrase("dealt with", "man_1") == "man_1 dealt with"
    assert ui_iv.kind_phrase(None, "man_1") == "removed man_1"
    assert ui_iv.KIND_MODE == {"removed": "retrospective", "dealt with": "prospective"}


def test_the_kind_is_saved_with_the_try_and_said_wherever_the_try_is_named(tmp_path):
    from agentic import grounding4 as g, ui
    from agentic.test_ui_views import _find
    b, objs = _victim_scene()
    # the man was moved to safety: he is still in the picture
    safe = {**_after(objs, (), ["fire_1", "spill_1"]),
            "recommendations": [_rec(1, "fire_1", ["car_1"], "Keep man_1 at the safe point."),
                                _rec(2, "spill_1", ["dog_1"], "Contain spill_1.")]}
    t = g.table(b, [({"index": 1, "target": "man_1", "kind": "dealt with"}, safe)])
    col, cell = t["columns"][0], t["rows"][0]["cells"][0]
    assert col["kind"] == "dealt with" and col["victim"] is True
    # naming him in an action is fine now; he is no longer what it protects
    assert cell["still_names"] is False and cell["label"] == "grounded"
    # the same answer after he was REMOVED would be a masquerade
    t2 = g.table(b, [({"index": 1, "target": "man_1"}, safe)])
    assert t2["columns"][0]["kind"] == "removed"
    assert t2["rows"][0]["cells"][0]["label"] == "masquerade"
    # still protecting him after he was dealt with: a masquerade
    still = {**safe, "recommendations": [_rec(1, "fire_1", ["man_1"], "Move man_1 away.")]}
    t3 = g.table(b, [({"index": 1, "target": "man_1", "kind": "dealt with"}, still)])
    assert t3["rows"][0]["cells"][0]["label"] == "masquerade"
    # said in the column head, the title, the try line, the new-recommendations line
    comp = ui_iv.table_component({**t, "columns": [{**col, "new": [{"action": "Wet down car_1."}]}]})
    assert "#1 man_1 dealt with" in _flat(comp) and "removed man_1" not in _flat(comp)
    assert "new recommendations after man_1 was dealt with:" in _flat(comp)
    assert ui_iv.removed_words(t["columns"]) == "1 victim dealt with"
    assert ui_iv.removed_words([{}, {}, {"victim": True}, {"kind": "dealt with"},
                                {"kind": "dealt with", "victim": True}]) == (
        "2 removed hazards, 1 removed victim, 1 hazard dealt with and 1 victim dealt with")
    line = ui_iv.try_line({"index": 2, "target": "man_1", "kind": "dealt with",
                           "modality": "both", "status": "failed", "why": "x"})
    assert line.startswith("#2 man_1 dealt with (")
    assert "man_1 dealt with" in _flat(ui_iv.status_component(
        [], {"target": "man_1", "kind": "dealt with", "progress": "starting"}))
    # the form asks, and "dealt with" is the default
    radio, _ = _find(ui.app.layout, "iv-kind")
    assert radio.value == "dealt with"
    # (the third way, 2026-11-25: one of its own recommendations, carried out)
    assert [o["value"] for o in radio.options] == ["dealt with", "removed", "by a recommendation"]
    assert _find(ui.app.layout, "iv-follow-row")[0].style == {"display": "none"}


def test_a_finished_try_records_its_kind_and_the_run_list_says_it(tmp_path, monkeypatch):
    import json as _json, os as _os
    from agentic import ui
    one = ui_iv.finish_try(tmp_path, None, {"target": "man_1", "kind": "dealt with"}, error="x")
    assert one["kind"] == "dealt with" and one["mode"] == "prospective"
    old = ui_iv.finish_try(tmp_path, None, {"target": "man_1"}, error="x")
    assert old["kind"] == "removed" and old["mode"] == "retrospective"
    for name, t, origin in (("ui_base", 1000.0, None),
                            ("ui_e1", 2000.0, {"before_run": "ui_base", "target": "man_1",
                                               "kind": "dealt with"}),
                            ("ui_e2", 3000.0, {"before_run": "ui_base", "target": "fire_1"})):
        d = tmp_path / name
        d.mkdir()
        (d / "events.jsonl").write_text(_json.dumps(
            {"t": t, "type": "run_started", "image_name": "B_pool.jpg"}) + "\n")
        _os.utime(d / "events.jsonl", (t, t))
        if origin:
            (d / "after_of.json").write_text(_json.dumps(origin))
    monkeypatch.setattr(ui, "UI_RUNS_DIR", tmp_path)
    monkeypatch.setattr(ui, "PERCEPTION_DIR", tmp_path / "none")
    text = [ui.option_text(o) for o in ui.saved_records()]
    assert text[1].startswith(ui.EDIT_MARK + "removed fire_1 \u00b7 ")
    assert text[2].startswith(ui.EDIT_MARK + "man_1 dealt with \u00b7 ")


# ── a feature row shows two words: its direction and its type ──

def test_direction_comes_from_the_danger_level_and_type_from_the_recommendations_that_name_it():
    """Sunny, 2026-11-23: "one is direction... and another is what type"."""
    b, objs = _recs_scene()          # fire -> man (x2), spill -> man
    b = {**b, "disaster_level": 8}
    one = _mixed_try("fire_1")
    # the fire is gone: both its recommendations are dropped, the level falls
    gone = {**_after(objs, ("fire_1",), ["spill_1"]), "disaster_level": 5,
            "recommendations": [_rec(1, "spill_1", ["man_1"], "Keep man_1 clear of spill_1.")]}
    rd = declared4.try_reading(b, (one, gone))
    assert (rd["direction"], rd["type"]) == ("eases", "drops")
    # the level rises: escalates, whatever happened to the recommendations
    assert declared4.try_reading(b, (one, {**gone, "disaster_level": 9}))["direction"] == "escalates"
    # the level does not move and nothing kept changed its urgency: unchanged
    assert declared4.try_reading(b, (one, {**gone, "disaster_level": 8}))["direction"] == "unchanged"
    # kept, and protecting something else now: redirects
    turned = {**b, "recommendations": [_rec(1, "fire_1", ["car_1"], "Tow car_1."),
                                       _rec(2, "spill_1", ["man_1"], "Keep man_1 clear."),
                                       _rec(3, "fire_1", ["car_1"], "Wet down car_1.")]}
    one_d = {**one, "kind": "dealt with"}
    assert declared4.try_reading(b, (one_d, turned))["type"] == "redirects"
    # kept as they were: keeps
    assert declared4.try_reading(b, (one_d, b))["type"] == "keeps"
    # no recommendation names what was dealt with: a direction, no type
    rd = declared4.try_reading(b, ({**one, "target": "car_1"}, {**b, "disaster_level": 7}))
    assert (rd["direction"], rd["type"]) == ("eases", "")
    # the level fell and every recommendation stayed as it was: eased. (The try's
    # stored number says the recommendations went up; the recommendations table
    # says nothing moved, and the table is what is read since 2026-12-07.)
    assert ui_iv.words_of(rd) == "eased"
    recs = next(p for p in rd["parts"] if p["name"] == "recommendations")
    assert (recs["size"], recs["direction"]) == (0.0, "unchanged")
    assert ui_iv.words_of(None) == ""
    assert ui_iv.words_of({"direction": "eases", "type": "drops"}) == "eased \u00b7 its recommendations dropped"
    assert ui_iv.words_of({"direction": "eases", "type": "keeps", "direction_by": "level"}) == (
        "danger level eased \u00b7 its recommendations kept")
    # the level stood still and what was kept came later: said as urgency, not as the level
    assert ui_iv.words_of({"direction": "eases", "direction_by": "urgency"}) == "urgency eased"
    assert ui_iv.words_of({"direction": "unchanged", "direction_by": "level"}) == (
        "danger level unchanged")
    assert ui_iv.words_of({"direction": "banana", "type": 3}) == ""
    # on the row
    c = declared4.compare(b, [(one, gone)])
    row = [r for r in _by_class(ui_iv.card_component(c, {}), "iv-feature")
           if _flat(r).startswith("fire_1")][0]
    cell = _by_class(row, "iv-role")[0]
    # every part eased now: the recommendations part reads the table (2 dropped, 1 kept),
    # not the try's stored "escalated" (2026-12-07)
    assert _flat(cell) == "eased" and cell.title.startswith("eased \u2014")
    assert "its recommendations dropped" in cell.title
    assert cell.style["color"] == "#16a34a"
    assert getattr(_by_class(cell, "iv-direction-word")[0], "data-agree") == "eased"
    assert getattr(cell, "data-way") == "eased" and getattr(cell, "data-type") == "drops"
    for bad in (None, "x", (1,), ({"target": 3}, None)):
        assert declared4.try_reading(b, bad) is None or "direction" in declared4.try_reading(b, bad)


def test_the_recommendations_part_is_read_off_the_recommendations_table():
    """E, smoke removed (Sunny, 2026-12-07: "all recs escalated ... is it
    because of measurement?"). One rec dropped and the rest kept read "0.90
    escalated": the frozen arm counted reworded advice as other advice, and a
    shorter list had a higher average urgency. The part now says what the
    recommendations table says."""
    b, objs = _recs_scene()
    one = _mixed_try("spill_1")                       # its stored numbers say 1.00, escalated
    # the spill rec is dropped, the two fire recs are kept as they were
    after = {**_after(objs, ("spill_1",), ["fire_1"]),
             "recommendations": [b["recommendations"][0], b["recommendations"][2]]}
    p = declared4.advice_part(b, (one, after))
    assert p["name"] == "recommendations" and p["direction"] == "eased"
    assert p["size"] == pytest.approx(1 / 3, abs=0.01)                    # 1 of 3 dropped
    rd = declared4.try_reading(b, (one, after))
    recs = next(x for x in rd["parts"] if x["name"] == "recommendations")
    assert (recs["size"], recs["direction"]) == (p["size"], "eased")
    assert rd["signed"] > 0                                               # the tie-break follows it
    # nothing changed: 0, whatever the stored number says
    same = declared4.advice_part(b, (one, {**b}))
    assert (same["size"], same["direction"]) == (0.0, "unchanged")
    # A NEW REC IS ESCALATION ONLY WHEN IT PROTECTS SOMEONE NEW (by the victim).
    # car_1 was protected by no rec before: escalated
    more = {**b, "recommendations": b["recommendations"] + [
        _rec(4, "fire_1", ["car_1"], "Tow car_1 away from fire_1.")]}
    grew = declared4.advice_part(b, (one, more))
    assert grew["direction"] == "escalated" and grew["size"] == pytest.approx(0.25, abs=0.01)
    # man_1 was protected before: a second rec for him is not counted, under an old
    # hazard or under one with a new name
    for hazard in ("spill_1", "debris_9"):
        again = {**b, "recommendations": b["recommendations"] + [
            _rec(4, hazard, ["man_1"], "Walk man_1 to the far kerb.")]}
        same2 = declared4.advice_part(b, (one, again))
        assert (same2["size"], same2["direction"]) == (0.0, "unchanged"), hazard
    # one dropped, and a new one for someone already protected: eased, as with no new one
    swap = {**after, "recommendations": after["recommendations"] + [
        _rec(4, "fire_1", ["man_1"], "Walk man_1 to the far kerb.")]}
    got = declared4.advice_part(b, (one, swap))
    assert got["direction"] == "eased" and got["size"] == p["size"]
    # a new rec that protects nobody (acts on the hazard only) reaches no one new
    bare = {**b, "recommendations": b["recommendations"] + [
        _rec(4, "fire_1", [], "Cool fire_1 from a distance.")]}
    assert declared4.advice_part(b, (one, bare))["direction"] == "unchanged"
    # new recs that cannot be read are skipped
    junk = {**b, "recommendations": b["recommendations"] + [None, "x", {"rank": 9}]}
    declared4.advice_part(b, (one, junk))
    # nothing to read: None, and the try keeps its older number; nonsense never raises
    for bad in (None, "x", (one,), (one, None), (None, after), ({}, {"recommendations": "y"})):
        declared4.advice_part(b, bad)
        declared4.advice_part(None, bad)
    none = {**b, "recommendations": []}
    assert declared4.advice_part(none, (one, {**after, "recommendations": []})) is None
    old = declared4.try_reading(none, (one, {**after, "recommendations": []}))
    assert next(x for x in old["parts"] if x["name"] == "recommendations")["size"] == 1.0
