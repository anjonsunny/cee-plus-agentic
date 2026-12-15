"""Automatic tries (agentic/auto4.py): the three picks, the two prompts,
the edit call and the caption rewrite. Hermetic: no model, no edit model."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentic import auto4, declared4
from agentic import ui_intervene as uiv


def _rec(rank, action, threat, affected, effect="may_harm"):
    return {"rank": rank, "action": action,
            "structured_reasoning": {"threat": threat, "state": "burning", "effect": effect,
                                     "affected_objects": affected}}


def _obj(oid, label, box, desc=""):
    return {"object_id": oid, "label": label, "state": "x", "bbox": box, "description": desc}


def _info(tmp_path=None, recs=None, edges_b=None, objs=None, cands=None):
    objs = objs or [
        _obj("fire_1", "fire", [100, 100, 300, 300]),
        _obj("spill_1", "spill", [400, 600, 700, 700]),
        _obj("person_1", "person", [320, 200, 380, 400]),
        _obj("tree_1", "tree", [800, 100, 900, 400], "tall tree on the right"),
        _obj("tree_2", "tree", [10, 100, 60, 300], "small tree on the left"),
        _obj("road_1", "road", [0, 400, 1000, 800]),
    ]
    recs = recs if recs is not None else [
        _rec(1, "Move person_1 away from fire_1.", "fire_1", ["person_1"]),
        _rec(2, "Put out fire_1 with a hose line.", "fire_1", ["person_1"]),
        _rec(3, "Contain spill_1 with pads.", "spill_1", ["person_1"]),
    ]
    edges_b = edges_b if edges_b is not None else [
        {"source": "spill_1", "target": "person_1", "valid": True},
        {"source": "spill_1", "target": "road_1", "valid": True},
        {"source": "fire_1", "target": "person_1", "valid": True},
    ]
    cands = cands or ["fire_1", "spill_1", "person_1", "tree_1", "tree_2", "road_1"]
    return {"run": "ui_test", "dir": str(tmp_path or "/nonexistent"), "caption": "A fire by a road.",
            "image": str((tmp_path or Path("/nonexistent")) / "scene.png"),
            "candidates": [{"object_id": c, "label": c.rsplit("_", 1)[0], "state": "x"}
                           for c in cands],
            "result": {"detected_objects": objs, "recommendations": recs,
                       "graph_b": {"edges": edges_b}, "causal_graph": {"edges": []},
                       "image_size": [1000, 800]}}


PICKS = {"a_pick": {"object_id": "fire_1"}, "b_pick": {"object_id": "fire_1"},
         "a_ranked": [{"threat": "fire_1"}, {"threat": "spill_1"}]}


def test_three_picks_each_a_different_thing_each_removed():
    got = auto4.picks(_info(), PICKS)
    assert [(p["why"], p["target"], p["kind"], p["follow"]) for p in got] == [
        (auto4.PICK_RECS, "fire_1", uiv.REMOVED, None),
        # the own graph's pick is the fire again: the next hazard down
        (auto4.PICK_OWN, "spill_1", uiv.REMOVED, None),
        # road_1 is a backdrop (half the picture); the bigger tree of the two
        (auto4.PICK_UNRELATED, "tree_1", uiv.REMOVED, None)]


def test_a_hazard_that_cannot_be_removed_is_tested_through_the_one_it_threatens():
    objs = [_obj("building_1", "building", [0, 0, 900, 700]),
            _obj("rubble_1", "rubble", [300, 600, 500, 700]),
            _obj("person_1", "person", [320, 200, 380, 400])]
    recs = [_rec(1, "Rescue person_1.", "building_1", ["person_1"]),
            _rec(2, "Clear rubble_1.", "rubble_1", ["person_1"])]
    info = _info(recs=recs, objs=objs, edges_b=[], cands=["building_1", "rubble_1", "person_1"])
    got = auto4.picks(info, {"a_pick": {"object_id": "building_1"},
                             "a_ranked": [{"threat": "building_1"}, {"threat": "rubble_1"}]})
    # the building is not removed: the person it threatens is; the rubble is still picked
    assert [(p["target"], p["about"]) for p in got] == [
        ("person_1", "building_1"), ("rubble_1", "rubble_1")]
    assert all(p["kind"] == "removed" and p["follow"] is None for p in got)
    # a pick that is not a thing of this run is passed over too
    assert auto4.picks(info, {"a_pick": {"object_id": "ghost_1"}}) == []


def test_what_is_realistic_to_remove():
    objs = [_obj("building_1", "building", [0, 0, 900, 700]),          # too big, and a building
            _obj("house_2", "house", [10, 10, 60, 60]),                # small, still a house
            _obj("road_1", "road", [0, 650, 200, 700]),
            _obj("rubble_1", "rubble", [300, 600, 500, 700]),
            _obj("fire_1", "fire", [0, 0, 900, 700]),                  # a fire filling the frame
            _obj("thing_9", "apartment building", [10, 10, 60, 60]),
            _obj("person_1", "person", [320, 200, 380, 400])]
    cands = ["building_1", "house_2", "road_1", "rubble_1", "fire_1", "thing_9", "person_1"]
    info = _info(recs=[], objs=objs, edges_b=[], cands=cands)
    assert [c for c in cands if auto4.realistic(info, c)] == ["rubble_1", "person_1"]
    assert auto4.realistic(info, "ghost_1") is False          # not a thing of this run
    for bad in (None, {}, "x"):
        assert auto4.realistic(bad, "rubble_1") is False


def test_the_one_removed_for_a_hazard():
    objs = [_obj("house_1", "house", [0, 0, 300, 300]), _obj("fire_1", "fire", [10, 10, 60, 60]),
            _obj("dog_1", "dog", [400, 400, 450, 450]), _obj("person_1", "person", [500, 400, 540, 480])]
    recs = [_rec(1, "Lead dog_1 away from house_1.", "house_1", ["person_1", "dog_1"]),
            _rec(2, "Put out fire_1.", "fire_1", ["person_1"])]
    info = _info(recs=recs, objs=objs, edges_b=[], cands=["house_1", "fire_1", "dog_1", "person_1"])
    assert auto4.removal_for(info, "fire_1") == "fire_1"          # realistic: the hazard itself
    assert auto4.removal_for(info, "house_1") == "dog_1"          # the one the action is done to
    assert auto4.removal_for(info, "house_1", used={"dog_1"}) == "person_1"
    assert auto4.removal_for(info, "house_1", used={"dog_1", "person_1"}) == ""
    assert auto4.removal_for(info, "ghost_1") == "" and auto4.removal_for(None, "fire_1") == ""


def test_unrelated_leaves_out_named_things_sources_backdrops_and_taken():
    info = _info()
    assert auto4.unrelated(info) == "tree_1"
    assert auto4.unrelated(info, taken={"tree_1"}) == "tree_2"
    # nothing left: only named things and a backdrop
    assert auto4.unrelated(_info(cands=["fire_1", "person_1", "road_1"])) == ""


@pytest.mark.parametrize("bad", [None, {}, [], "x", {"result": None, "candidates": None},
                                 {"result": {"recommendations": [None, 3, {"rank": "1"}],
                                             "detected_objects": [None, {"object_id": None}],
                                             "graph_b": {"edges": [None, {"source": 3}]}},
                                  "candidates": [None, {}, {"object_id": "a_1"}]}])
def test_picks_never_raise_on_a_broken_run(bad):
    assert isinstance(auto4.picks(bad, {"a_pick": None, "a_ranked": [None, 4]}), list)
    assert auto4.unrelated(bad) in ("", "a_1")


def test_plain_names_always_carry_the_models_own_description():
    """'Remove the person' took the two officers and left the man at the
    window (E, step 1): every thing is named with its description."""
    info = _info(objs=[_obj("person_1", "person", [320, 200, 380, 400],
                            "man visible at an upper window, waving his hand for help"),
                       _obj("police_officer_1", "police_officer", [10, 10, 60, 90],
                            "officer in dark uniform"),
                       _obj("fire_1", "fire", [100, 100, 300, 300]),
                       _obj("tree_1", "tree", [800, 100, 900, 400], "word " * 40),
                       _obj("smoke_1", "smoke", [1, 1, 9, 9], None),
                       _obj("fog_1", "fog", [1, 1, 9, 9], 7)])
    assert auto4.plain_name(info, "person_1") == \
        "the person (man visible at an upper window, waving his hand for help)"
    assert auto4.plain_name(info, "police_officer_1") == "the police officer (officer in dark uniform)"
    assert auto4.plain_name(info, "fire_1") == "the fire"            # nothing to add
    assert auto4.plain_name(info, "smoke_1") == "the smoke"
    assert auto4.plain_name(info, "fog_1") == "the fog (7)"
    assert auto4.plain_name(info, "ghost_9") == "ghost 9"
    long = auto4.plain_name(info, "tree_1")                             # brief
    assert len(long.split()) == 2 + auto4.DESC_WORDS and "\n" not in long
    assert auto4.edit_line(info, {"target": "person_1"}) == \
        "Remove the person (man visible at an upper window, waving his hand for help). " \
        "Keep everything else the same."


def test_the_edit_lines_are_one_line_and_carry_no_ids():
    info = _info()
    got = [auto4.edit_line(info, p) for p in auto4.picks(info, PICKS)]
    assert got == [
        "Remove the fire. Keep everything else the same.",
        "Remove the spill. Keep everything else the same.",
        "Remove the tree (tall tree on the right). Keep everything else the same."]
    for line in got:
        assert "\n" not in line and not re.search(r"[a-z]_\d", line)
    assert auto4.edit_line(info, {"target": "", "follow": None}) == ""
    # the line only ever says what to remove, whatever else a pick carries
    assert auto4.edit_line(info, {"target": "fire_1", "follow": 2}) == got[0]
    assert auto4.edit_line(info, None) == ""


def test_the_prompts_are_the_ones_sunny_read():
    assert auto4.REMOVE_LINE == "Remove {thing}. Keep everything else the same."
    assert auto4.CAPTION_PROMPT == (
        "This caption describes a picture:\n{caption}\n\n"
        "The picture was then changed: {edit_line}\n\n"
        "Rewrite the caption so it describes only the changed picture.\n"
        "Do not mention the change or what was there before.\n"
        "Keep everything else word for word.")
    assert not hasattr(auto4, "FOLLOW_LINE")
    for text in (auto4.REMOVE_LINE, auto4.CAPTION_PROMPT):
        assert not re.search(r"[a-z]_\d", text)


@pytest.mark.parametrize("raw, want", [
    ("A road with a tree.", "A road with a tree."),
    ('  "A road with a tree."  ', "A road with a tree."),
    ("Caption: A road with a tree.", "A road with a tree."),
    ("Rewritten caption: A road with a tree.\n", "A road with a tree."),
    ("A fire by a road.", "A fire by a road."),      # the original again: nothing to change
    ("", ""), ("   \n ", ""), (None, ""), (7, ""), (["x"], ""),
    ("Here it is:\nA road with a tree.", ""),        # more than one line
    ("x" * 400, ""),                                 # far longer than the original
])
def test_the_text_models_answer_is_cleaned_or_refused(raw, want):
    assert auto4.clean_caption(raw, "A fire by a road.") == want


def test_rewrite_caption_sends_the_prompt_and_survives_a_dead_model():
    seen = []
    cap, prompt = auto4.rewrite_caption("A fire  by a road.", "Remove the fire.",
                                        ask=lambda p: seen.append(p) or "A road.")
    assert cap == "A road." and seen == [prompt]
    assert prompt == auto4.CAPTION_PROMPT.format(caption="A fire by a road.",
                                                 edit_line="Remove the fire.")

    def dead(_p):
        raise RuntimeError("no model")
    assert auto4.rewrite_caption("A fire.", "x", ask=dead)[0] == ""


def test_the_edit_size_is_rounded_up_to_sixteens():
    assert auto4.edit_size(1672, 941) == (1680, 944)
    assert auto4.edit_size(1024, 768) == (1024, 768)
    assert auto4.edit_size(None, "x") == (16, 16)
    cmd = auto4.edit_command("in.png", "Remove the tree.", "out.png", (1680, 944))
    assert cmd[0] == auto4.MFLUX_BIN
    assert cmd[cmd.index("--prompt") + 1] == "Remove the tree."
    assert cmd[cmd.index("--width") + 1:cmd.index("--width") + 4] == ["1680", "--height", "944"]


def _picture(path, size=(100, 60)):
    from PIL import Image
    Image.new("RGB", size, (10, 20, 30)).save(path)


def _fake_edit(cmd, **_kw):
    """Stands in for the edit model: writes a picture of the asked size."""
    w, h = int(cmd[cmd.index("--width") + 1]), int(cmd[cmd.index("--height") + 1])
    _picture(cmd[cmd.index("--output") + 1], (w, h))
    return SimpleNamespace(returncode=0, stderr="")


def test_an_edit_is_saved_at_the_originals_size(tmp_path):
    from PIL import Image
    src, out = tmp_path / "scene.png", tmp_path / "e" / "1__tree_1.png"
    _picture(src)
    assert auto4.make_edit(src, "Remove the tree.", out, run=_fake_edit) == ""
    with Image.open(out) as im:
        assert im.size == (100, 60)
    assert not list(out.parent.glob("*__raw.png"))


def test_a_failed_edit_says_why(tmp_path):
    src = tmp_path / "scene.png"
    _picture(src)
    out = tmp_path / "o.png"
    bad = lambda cmd, **k: SimpleNamespace(returncode=1, stderr="boom\nout of memory")
    assert "out of memory" in auto4.make_edit(src, "x", out, run=bad)

    def crash(cmd, **k):
        raise OSError("no such program")
    assert "could not be started" in auto4.make_edit(src, "x", out, run=crash)
    assert "could not be read" in auto4.make_edit(tmp_path / "nope.png", "x", out, run=_fake_edit)
    assert not out.exists()


def test_stage_edit_writes_the_plan_and_marks_what_failed(tmp_path, monkeypatch):
    info = _info(tmp_path)
    _picture(Path(info["image"]))
    (tmp_path / "stage4.json").write_text(json.dumps({"picks": PICKS}))
    answers = iter(["A road with a spill.", "", "A fire by a road."])
    said = []
    items = auto4.stage_edit(info, edits_dir=tmp_path / "edits", ask=lambda p: next(answers),
                             run=_fake_edit, say=said.append)
    assert [(x["n"], x["target"], x["status"]) for x in items] == [
        (1, "fire_1", "ready"), (2, "spill_1", "failed"), (3, "tree_1", "ready")]
    assert items[1]["why_failed"] == "the caption was not rewritten"
    assert items[0]["caption"] == "A road with a spill." and Path(items[0]["image"]).exists()
    # the caption never mentioned the tree: only the picture changed
    assert (items[0]["modality"], items[2]["modality"]) == ("both", "image")
    assert auto4.load_plan("ui_test", tmp_path / "edits") == items
    # a torn plan file reads as no plan
    (tmp_path / "edits" / "ui_test" / auto4.PLAN_FILE).write_text("{not json")
    assert auto4.load_plan("ui_test", tmp_path / "edits") == []


def test_an_auto_try_keeps_how_it_was_made_and_says_so(tmp_path):
    note = auto4.auto_note({"why": auto4.PICK_UNRELATED, "edit_line": "Remove x.",
                            "caption_prompt": "p"})
    assert note["why"] == "unrelated" and note["edit_line"] == "Remove x."
    pending = {"target": "tree_1", "kind": "removed", "modality": "both",
               "edit_source": "auto", "auto": note}
    one = uiv.finish_try(tmp_path, None, pending, error="stopped")
    assert one["edit_source"] == "auto" and one["auto"] == note
    # a hand try never carries it, whatever is passed along
    hand = uiv.finish_try(tmp_path, None, {**pending, "edit_source": "hand"}, error="stopped")
    assert hand["edit_source"] == "hand" and "auto" not in hand
    assert "auto" not in uiv.finish_try(tmp_path, None, {**pending, "auto": "x"}, error="s")
    assert declared4.try_label(one) == "removed · auto edit"
    assert declared4.try_label({**one, "kind": "dealt with", "follows": {"rank": 4}}) \
        == "by recommendation #4 · auto edit"
    assert declared4.try_label(hand) == "removed"


def test_a_try_is_not_recorded_twice(tmp_path):
    assert not uiv.recorded(tmp_path, "ui_after")
    uiv.save_try(tmp_path, {"after_run": "ui_after"})
    assert uiv.recorded(tmp_path, "ui_after")
    assert not uiv.recorded(tmp_path, "") and not uiv.recorded(tmp_path, None)


def test_the_try_starter_takes_who_made_the_edit():
    import inspect

    from agentic import ui
    params = inspect.signature(ui.iv_start).parameters
    assert params["edit_source"].default == "hand" and params["auto"].default is None
    # no finished run: refused before anything is started
    assert ui.iv_start(None, "x", "both", "c", None, None, edit_source="auto", auto={}) \
        == "open a finished run first"


def _text(node):
    if node is None:
        return ""
    if isinstance(node, (str, int, float)):
        return str(node)
    if isinstance(node, (list, tuple)):
        return " ".join(_text(x) for x in node)
    return _text(getattr(node, "children", None))


def test_the_panel_shows_each_pick_and_where_it_stands(tmp_path):
    info = _info(tmp_path)
    _picture(Path(info["image"]))
    assert auto4.plan_component(info, tmp_path / "edits") == []
    assert auto4.plan_component(None) == []
    key0 = auto4.plan_key("ui_test", tmp_path / "edits")
    assert key0 == "ui_test|none"
    (tmp_path / "stage4.json").write_text(json.dumps({"picks": PICKS}))
    answers = iter(["A road with a spill.", "", "A fire by a road with one tree."])
    auto4.stage_edit(info, edits_dir=tmp_path / "edits", ask=lambda p: next(answers),
                     run=_fake_edit, say=lambda _s: None)
    assert auto4.plan_key("ui_test", tmp_path / "edits") != key0
    text = _text(auto4.plan_component(info, tmp_path / "edits"))
    assert "AUTO TRIES \u00b7 3 picks" in text
    assert "fire_1 \u00b7 removed" in text and "tree_1 \u00b7 removed" in text
    assert "picked from: recs' graph" in text and "edited, not run yet" in text
    assert "the caption was not rewritten" in text and "A road with a spill." in text
    # a plan with junk in it still draws
    auto4.save_plan("ui_test", [{"n": None}, {"status": 3, "image": 7}], tmp_path / "edits")
    assert auto4.plan_component(info, tmp_path / "edits")


# ── what one test of one rec removes ────────────────────────────────────
def _collapse():
    objs = [_obj("building_1", "building", [0, 0, 900, 700]),
            _obj("rubble_1", "rubble", [300, 600, 500, 700]),
            _obj("person_1", "person", [320, 200, 380, 400]),
            _obj("car_1", "car", [600, 600, 700, 690])]
    recs = [_rec(1, "Rescue person_1.", "building_1", ["person_1"]),
            _rec(2, "Clear rubble_1.", "rubble_1", ["person_1"]),
            _rec(3, "Shore up building_1.", "building_1", ["building_1"])]
    return _info(recs=recs, objs=objs, edges_b=[],
                 cands=["building_1", "rubble_1", "person_1", "car_1"])


def test_what_one_test_of_a_rec_removes():
    info = _collapse()
    assert auto4.rec_target(info, 1) == ("person_1", "building_1")   # through the one it protects
    assert auto4.rec_target(info, 2) == ("rubble_1", "rubble_1")     # the hazard itself
    assert auto4.rec_target(info, 3) == ("", "building_1")           # nothing realistic
    for bad in (9, None, True, "1"):
        assert auto4.rec_target(info, bad) == ("", "")
    assert auto4.rec_target(None, 1) == ("", "")


def test_one_row_per_rec_then_an_unrelated_thing():
    info = _collapse()
    rows = auto4.one_tests(info, tried=["rubble_1"])
    assert [(r["rank"], r["target"], r["tested"]) for r in rows] == [
        (1, "person_1", False), (2, "rubble_1", True), (3, "", False), (None, "car_1", False)]
    # the unrelated thing was tried: no row for it
    assert [r["rank"] for r in auto4.one_tests(info, tried=["car_1"])] == [1, 2, 3]
    for bad in (None, {}, [], "x"):
        assert auto4.one_tests(bad) == []


def test_one_step_refuses_what_it_cannot_do(tmp_path, monkeypatch):
    info = {**_collapse(), "run": "ui_s", "image": "x.jpg", "caption": "c"}
    monkeypatch.setattr(auto4.uiv, "base_info", lambda p: info)
    say = lambda _t: None                                           # noqa: E731
    assert "nothing of this recommendation" in auto4._one_step("ui_s", 3, say, tmp_path)
    assert "nothing of this recommendation" in auto4._one_step("ui_s", 9, say, tmp_path)
    auto4.save_plan("ui_s", [{"n": 1, "status": "done", "target": "rubble_1"}], tmp_path)
    assert "removed on this step already" in auto4._one_step("ui_s", 2, say, tmp_path)
    # the picture fails: the reason comes back, the earlier try is kept, the model is not asked
    monkeypatch.setattr(auto4, "make_edit", lambda *a, **k: "the edit model is not there")
    monkeypatch.setattr(auto4, "stage_run", lambda *a, **k: 1 / 0)
    why = auto4._one_step("ui_s", 1, say, tmp_path)
    assert why == "the picture was not made: the edit model is not there"
    plan = auto4.load_plan("ui_s", tmp_path)
    assert [(x["n"], x["target"], x["status"]) for x in plan] == [
        (1, "rubble_1", "done"), (2, "person_1", "failed")]
    assert plan[1]["why"] == "rec #1" and plan[1]["about"] == "building_1"
    monkeypatch.setattr(auto4.uiv, "base_info", lambda p: None)
    assert auto4._one_step("ui_s", 1, say, tmp_path) == "this step's run cannot be read"
