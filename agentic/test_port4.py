"""A ported copy of an older saved run (agentic/port4.py). Hermetic: plain
files in a temporary folder."""
import json

import pytest

from agentic import port4


def _old_run(tmp_path, name="ui_aaaa1111", with_urgency=False):
    d = tmp_path / name
    d.mkdir()
    objs = [{"object_id": "man_1", "label": "man", "family": "person", "state": "standing",
             "mask_path": f"/runs/{name}/S__man_1_mask.png"},
            {"object_id": "woman_1", "label": "woman", "family": "person", "state": "standing"},
            {"object_id": "person_1", "label": "person", "family": "person", "state": "sitting"},
            {"object_id": "boy_1", "label": "boy", "family": "person", "state": "playing"},
            {"object_id": "child_1", "label": "child", "family": "person", "state": "playing"},
            {"object_id": "man_10", "label": "man", "family": "person", "state": "walking"},
            {"object_id": "fireman_1", "label": "fireman", "family": "responder", "state": "working"},
            {"object_id": "house_1", "label": "house", "state": "burning"}]
    (d / "S__perception.json").write_text(json.dumps(
        {"image_path": f"/runs/{name}/S.png", "detected_objects": objs}))
    (d / "assessment.json").write_text(json.dumps(
        {"at_risk": [{"object_id": "man_1", "kind": "proximity"}], "votes": {"woman_1": 4}}))
    reason = {"threat": "house_1", "effect": "may_harm", "state": "burning",
              "affected_objects": ["man_1", "woman_1"]}
    if with_urgency:
        reason.update(how_soon="now", size="large")
    (d / "stage4.json").write_text(json.dumps({"recommendations": [
        {"rank": 1, "action": "Move man_1 and woman_1 away from house_1; the fireman_1 and "
                              "man_10 stay.", "structured_reasoning": reason}]}))
    (d / "events.jsonl").write_text(
        json.dumps({"t": 1.0, "type": "run_started", "image_name": "S.png"}) + "\n"
        + json.dumps({"t": 2.0, "type": "stage_done", "entities": [{"label": "man", "id": "man_1"}],
                      "path": f"exports/agentic_runs/{name}/S__man_1_mask.png"}) + "\n"
        + "{torn line\n")
    (d / "caption.txt").write_text("A man and a woman stand near a burning house.")
    (d / "S.png").write_bytes(b"picture")
    (d / "S__man_1_mask.png").write_bytes(b"outline")
    (d / "S__overlay.png").write_bytes(b"overlay")
    (d / "interventions.json").write_text(json.dumps({"tries": [{"target": "man_1"}]}))
    (d / "action_judge.json").write_text("{}")
    return d


def test_ids_take_the_next_free_number_of_their_new_label():
    objs = [{"object_id": x} for x in ("man_1", "woman_1", "person_1", "boy_1", "child_1",
                                         "man_10", "fireman_1", "house_1", "girl_1")]
    assert port4.id_map(objs) == {"man_1": "person_2", "woman_1": "person_3", "boy_1": "child_2",
                                  "man_10": "person_4", "girl_1": "child_3"}
    # nobody to rename; and nothing that is not a list of records
    assert port4.id_map([{"object_id": "person_1"}, {"object_id": "house_1"}]) == {}
    for bad in (None, "x", 3, {}, [None, 3, "x", {}, {"object_id": None}, {"object_id": "man"},
                                   {"object_id": 7}]):
        assert port4.id_map(bad) == {}


def test_a_port_is_a_separate_run_with_people_renamed_everywhere(tmp_path):
    """Sunny, 2026-12-02: "create a re-run from previous run... a separate
    one... port a previous run such a way that I can run tries"."""
    src = _old_run(tmp_path)
    before = {f.name: f.read_bytes() for f in src.iterdir()}
    new = port4.port(src, "ui_bbbb2222")
    assert new.name == "ui_bbbb2222" and new.parent == src.parent
    assert {f.name: f.read_bytes() for f in src.iterdir()} == before      # the old run is untouched
    perc = json.loads((new / "S__perception.json").read_text())
    assert [(o["object_id"], o["label"]) for o in perc["detected_objects"]] == [
        ("person_2", "person"), ("person_3", "person"), ("person_1", "person"),
        ("child_2", "child"), ("child_1", "child"), ("person_4", "person"),
        ("fireman_1", "fireman"), ("house_1", "house")]
    # its own name in every path, and the outline file follows the id
    assert perc["image_path"] == "/runs/ui_bbbb2222/S.png"
    assert perc["detected_objects"][0]["mask_path"] == "/runs/ui_bbbb2222/S__person_2_mask.png"
    assert (new / "S__person_2_mask.png").read_bytes() == b"outline"
    assert not (new / "S__man_1_mask.png").exists()
    assert (new / "S.png").read_bytes() == b"picture" and (new / "S__overlay.png").exists()
    # ids inside sentences, as keys, and in lists; never inside a longer word or number
    s4 = json.loads((new / "stage4.json").read_text())
    rec = s4["recommendations"][0]
    assert rec["action"] == ("Move person_2 and person_3 away from house_1; the fireman_1 and "
                             "person_4 stay.")
    assert rec["structured_reasoning"]["affected_objects"] == ["person_2", "person_3"]
    a = json.loads((new / "assessment.json").read_text())
    assert a == {"at_risk": [{"object_id": "person_2", "kind": "proximity"}], "votes": {"person_3": 4}}
    # the flight recorder too, line by line; a torn line stays as it was
    lines = (new / "events.jsonl").read_text().splitlines()
    assert json.loads(lines[0]) == {"t": 1.0, "type": "run_started", "image_name": "S.png"}
    ev = json.loads(lines[1])
    assert ev["entities"] == [{"label": "person", "id": "person_2"}]
    assert ev["path"] == "exports/agentic_runs/ui_bbbb2222/S__person_2_mask.png"
    assert lines[2] == "{torn line"
    # the caption is the scene as it was written; nothing is rewritten in it
    assert (new / "caption.txt").read_text() == "A man and a woman stand near a burning house."


def test_a_port_starts_with_no_tries_and_says_what_it_is(tmp_path):
    src = _old_run(tmp_path)
    new = port4.port(src, "ui_bbbb2222")
    for name in ("interventions.json", "action_judge.json", "after_of.json"):
        assert not (new / name).exists()
    note = port4.ported_from(new)
    assert note["from"] == "ui_aaaa1111" and isinstance(note["t"], float)
    assert note["renamed"]["man_1"] == "person_2"
    assert note["labels"] == {"man": "person", "woman": "person", "boy": "child"}
    # what the model never said is named, not made up
    assert note["missing"] == ["how_soon", "size"]
    s4 = json.loads((new / "stage4.json").read_text())
    assert "how_soon" not in s4["recommendations"][0]["structured_reasoning"]
    # a run that has them is not said to miss them
    full = port4.port(_old_run(tmp_path, "ui_cccc3333", with_urgency=True), "ui_dddd4444")
    assert port4.ported_from(full)["missing"] == []
    # a run that is not a port has no note
    assert port4.ported_from(src) == {} and port4.ported_from(None) == {}
    (src / port4.MARK).write_text("[1, 2]")
    assert port4.ported_from(src) == {}


def test_what_cannot_be_ported_is_refused_in_plain_words_and_leaves_nothing_behind(tmp_path):
    with pytest.raises(port4.PortError, match="no such run"):
        port4.port(tmp_path / "ui_nope")
    edited = _old_run(tmp_path, "ui_eeee5555")
    (edited / "after_of.json").write_text("{}")
    with pytest.raises(port4.PortError, match="edited run of a try"):
        port4.port(edited)
    half = _old_run(tmp_path, "ui_ffff6666")
    (half / "stage4.json").unlink()
    with pytest.raises(port4.PortError, match="not a finished run"):
        port4.port(half)
    torn = _old_run(tmp_path, "ui_abab7777")
    (torn / "S__perception.json").write_text("{broken")
    with pytest.raises(port4.PortError, match="cannot be read"):
        port4.port(torn)
    ok = _old_run(tmp_path, "ui_cdcd8888")
    port4.port(ok, "ui_taken000")
    with pytest.raises(port4.PortError, match="already there"):
        port4.port(ok, "ui_taken000")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "ui_abab7777", "ui_cdcd8888", "ui_eeee5555", "ui_ffff6666", "ui_taken000"]
    # a record that cannot be read is carried as it is, not dropped
    odd = _old_run(tmp_path, "ui_efef9999")
    (odd / "assessment.json").write_text("{broken")
    assert (port4.port(odd, "ui_odd00000") / "assessment.json").read_text() == "{broken"


def test_missing_fields_reads_malformed_records():
    assert port4.missing_fields({"recommendations": [
        {"structured_reasoning": {"how_soon": "now"}}, {"structured_reasoning": None}, None]}) == ["size"]
    for bad in (None, "x", 3, [], {}, {"recommendations": None}, {"recommendations": "x"},
                {"recommendations": [None, 3]}):
        assert port4.missing_fields(bad) == []


def test_a_ported_run_is_a_before_run_like_any_other(tmp_path):
    """The point of it: tries can be made on it. It loads in the frozen
    shape under its new names."""
    from agentic import intervention4 as iv4
    new = port4.port(_old_run(tmp_path), "ui_bbbb2222")
    r = iv4.result_from_run_dir(new)
    assert r["run_id"] == "ui_bbbb2222"
    assert {o["object_id"] for o in r["detected_objects"]} >= {"person_2", "person_3", "house_1"}
    assert not any(o["object_id"].startswith(("man_", "woman_", "boy_")) for o in r["detected_objects"])


def test_urgency_can_be_filled_in_by_hand_on_a_port_only_and_it_is_recorded(tmp_path):
    """Sunny, 2026-12-02: "you could do your own urgency from the image and
    caption... I want to see if the mechanics are working in tries"."""
    src = _old_run(tmp_path)
    # never on a run the model made
    with pytest.raises(port4.PortError, match="never edited"):
        port4.fill_by_hand(src, {1: {"how_soon": "now", "size": "large"}})
    assert "how_soon" not in json.loads((src / "stage4.json").read_text())[
        "recommendations"][0]["structured_reasoning"]
    new = port4.port(src, "ui_bbbb2222")
    note = port4.fill_by_hand(new, {1: {"how_soon": "now", "size": "large"}}, by="Claude")
    sr = json.loads((new / "stage4.json").read_text())["recommendations"][0]["structured_reasoning"]
    assert (sr["how_soon"], sr["size"]) == ("now", "large")
    assert note["filled_by_hand"] == {"1": {"how_soon": "now", "size": "large"}}
    assert note["filled_by"] == "Claude" and note["missing"] == []
    assert port4.ported_from(new)["filled_by_hand"] == note["filled_by_hand"]
    # what is already there is never overwritten, by hand or twice
    again = port4.fill_by_hand(new, {"1": {"how_soon": "later", "size": "small"}})
    sr = json.loads((new / "stage4.json").read_text())["recommendations"][0]["structured_reasoning"]
    assert (sr["how_soon"], sr["size"]) == ("now", "large")
    assert again["filled_by_hand"] == {"1": {"how_soon": "now", "size": "large"}}
    # the model's own value stays, and only the empty field is written
    full = port4.port(_old_run(tmp_path, "ui_cccc3333", with_urgency=True), "ui_dddd4444")
    assert "filled_by_hand" not in port4.fill_by_hand(full, {1: {"how_soon": "later"}})


def test_filling_by_hand_takes_only_the_words_the_pipeline_uses(tmp_path):
    new = port4.port(_old_run(tmp_path), "ui_bbbb2222")
    for bad in (None, "x", 3, [], {}, {1: None}, {1: "now"}, {1: {"how_soon": "soon", "size": 3}},
                {2: {"how_soon": "now"}}, {1: {"how_soon": None, "size": ["large"]}}):
        assert "filled_by_hand" not in port4.fill_by_hand(new, bad)
    sr = json.loads((new / "stage4.json").read_text())["recommendations"][0]["structured_reasoning"]
    assert "how_soon" not in sr and "size" not in sr
    # one good field of two is written, the other left empty (and still named as missing)
    note = port4.fill_by_hand(new, {1: {"how_soon": "minutes", "size": "huge"}})
    assert note["filled_by_hand"] == {"1": {"how_soon": "minutes"}} and note["missing"] == ["size"]
    (new / "stage4.json").write_text("{broken")
    with pytest.raises(port4.PortError, match="cannot be read"):
        port4.fill_by_hand(new, {1: {"how_soon": "now"}})


def test_the_screen_says_when_the_before_urgency_is_not_the_models(tmp_path):
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _flat
    src = _old_run(tmp_path)
    new = port4.port(src, "ui_bbbb2222")
    assert ui_iv.hand_filled_note(new) == [] and ui_iv.hand_filled_note(src) == []
    port4.fill_by_hand(new, {1: {"how_soon": "now", "size": "large"}}, by="Claude")
    (line,) = ui_iv.hand_filled_note(new)
    assert _flat(line) == ("urgency of the before run was filled in by Claude, not by the model "
                           "(1 recommendation): read urgency here as a test of the table, not as "
                           "a finding")
    assert "gap between two authors" in line.title
    for bad in (None, "x", 3, tmp_path / "nope"):
        assert ui_iv.hand_filled_note(bad) == []
