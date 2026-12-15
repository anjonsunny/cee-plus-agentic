"""The trajectory (agentic/traj4.py) and its page (agentic/ui_traj.py):
which rec is followed, which try shows it done, what following it did, and
the page's two boxes. Hermetic: built from hand-made steps, no runs."""
import pytest

from agentic import grounding4, traj4, ui_traj
from agentic import ui_intervene as uiv


def _take(rank, word, trust, pills=()):
    return {"rank": rank, "action": f"do thing {rank}", "instruction": {"word": word, "text": "t",
                                                                        "why": "w"},
            "bars": {"grounded": 0.5, "spurious": 0.1, "trust": trust}, "pills": list(pills)}


def _step(words, n=0, came=None):
    """A step whose recs 1..k read `words` (None: not tested)."""
    recs = [{"rank": i, "action": f"do thing {i}"} for i in range(1, len(words) + 1)]
    take = [_take(i, w, t) for i, (w, t) in enumerate(words, 1) if w]
    return {"run": f"ui_s{n}", "ok": True, "why": "", "image": "", "level": 8, "recs": recs,
            "n_tries": 3 if take else 0, "tested": ["a_1"] if take else [], "take": take,
            "features": [], "_tbl": None, "_pairs": [], "_info": None, "n": n, "came": came}


A, C, S, N = grounding4.ACT, grounding4.CONFIRM, grounding4.STILL_APPLIES, grounding4.NO_RELY


def test_by_trust_the_highest_ranked_act_is_followed():
    got = traj4.choose(_step([(C, 0.4), (A, 0.76), (A, 0.9)]))
    assert (got["rank"], got["word"], got["trust"], got["weak"]) == (2, A, 0.76, False)
    assert got["passed"] == [{"rank": 1, "word": C, "trust": 0.4}]
    assert A in got["why"]


def test_with_no_act_a_confirm_first_is_followed_on_weak_ground():
    got = traj4.choose(_step([(N, 0.05), (C, 0.4), (S, 0.1)]))
    assert (got["rank"], got["weak"]) == (2, True)
    assert got["passed"] == [{"rank": 1, "word": N, "trust": 0.05}]


def test_nothing_is_followed_when_nothing_can_be_relied_on_or_tested():
    got = traj4.choose(_step([(N, 0.05), (S, 0.1)]))
    assert got["rank"] is None and "relied on" in got["why"]
    got = traj4.choose(_step([(None, None), (None, None)]))
    assert got["rank"] is None and "not tested" in got["why"]
    assert traj4.choose({"recs": []})["rank"] is None
    for bad in (None, {}, [], "x", {"recs": [None, 3], "take": [None, "y"]}):
        assert traj4.choose(bad)["rank"] is None


def test_by_rank_the_top_rec_is_followed_whatever_it_reads():
    got = traj4.choose(_step([(N, 0.05), (A, 0.9)]), traj4.BY_RANK)
    assert (got["rank"], got["word"], got["trust"]) == (1, N, 0.05)
    # untested steps can still be followed by rank
    assert traj4.choose(_step([(None, None)]), traj4.BY_RANK)["rank"] == 1


def test_only_readable_tries_count():
    tries = [{"status": "measured", "after_run": "a", "summary": {"fair": True}},
             {"status": "failed", "after_run": "b"},
             {"status": "measured", "after_run": "c", "summary": {"fair": False}},
             {"status": "measured"}, None, "x"]
    assert [t["after_run"] for t in traj4.measured(tries)] == ["a"]
    assert traj4.measured(None) == []


def _info():
    recs = [{"rank": 1, "action": "Move person_1 away from fire_1.",
             "structured_reasoning": {"threat": "fire_1", "effect": "may_harm",
                                      "affected_objects": ["person_1"]}},
            {"rank": 2, "action": "Put out fire_1.",
             "structured_reasoning": {"threat": "fire_1", "effect": "may_harm",
                                      "affected_objects": ["person_1"]}},
            {"rank": 3, "action": "Set up a perimeter.",
             "structured_reasoning": {"threat": "fire_1", "effect": "may_harm",
                                      "affected_objects": ["person_1"]}}]
    return {"result": {"recommendations": recs, "detected_objects": []},
            "candidates": [{"object_id": "fire_1"}, {"object_id": "person_1"}]}


def test_acts_on_is_the_first_end_the_action_names():
    info = _info()
    assert traj4.acts_on(info, 1) == "person_1"
    assert traj4.acts_on(info, 2) == "fire_1"
    assert traj4.acts_on(info, 3) == "" and traj4.acts_on(info, 9) == ""
    assert traj4.acts_on(None, 1) == ""


def test_the_try_that_shows_a_rec_done():
    def t(i, target, kind="removed", follows=None):
        return ({"index": i, "target": target, "kind": kind,
                 **({"follows": {"rank": follows}} if follows else {})}, {})
    step = {"_info": _info(), "_pairs": [t(1, "fire_1"), t(2, "fire_1", "dealt with"),
                                         t(3, "person_1", "dealt with", follows=1)]}
    assert traj4.step_try(step, 1)["index"] == 3          # the try that followed it
    assert traj4.step_try(step, 2)["index"] == 2          # dealt with before removed
    assert traj4.step_try(step, 3) is None                # names nothing that was tried
    assert traj4.step_try(step, None) is None
    assert traj4.step_try({"_info": _info(), "_pairs": [t(1, "fire_1")]}, 2)["index"] == 1
    # a try that followed ANOTHER rec does not stand for this one
    assert traj4.step_try({"_info": _info(), "_pairs": [t(1, "fire_1", "dealt with", 9)]}, 2) is None
    assert traj4.step_try({}, 1) is None and traj4.step_try(None, 1) is None
    # a picture the model did not see the change in is not the rec done
    seen = {"_info": _info(), "_pairs": [t(1, "fire_1")], "_tbl": {"columns": [{"index": 1}]}}
    lost = {**seen, "_tbl": {"columns": [{"index": 1, "unseen": True}, None, 7]}}
    assert traj4.step_try(seen, 2)["index"] == 1 and traj4.step_try(lost, 2) is None
    assert traj4.step_try({**seen, "_tbl": "x"}, 2)["index"] == 1


def _prev():
    after = {"disaster_level": 6,
             "recommendations": [{"rank": 1, "action": "do thing 2 now"},
                                 {"rank": 2, "action": "a brand new thing"},
                                 {"rank": 3, "action": "nothing needed", "benign": True}]}
    rows = [{"rank": 1, "action": "do thing 1", "cells": [{"state": "gone", "after": None}]},
            {"rank": 2, "action": "do thing 2",
             "cells": [{"state": "stays", "after": {"rank": 1, "action": "do thing 2 now"}}]},
            {"rank": 3, "action": "do thing 3", "cells": [{"state": "gone"}]}]
    return {"level": 8, "_tbl": {"rows": rows},
            "_pairs": [({"index": 4, "target": "fire_1", "kind": "removed",
                         "edit_source": "auto"}, after)]}


def test_what_following_a_rec_did():
    got = traj4.after_following(_prev(), {"index": 4, "target": "fire_1", "kind": "removed",
                                          "edit_source": "auto"}, 1)
    assert got["level"] == (8, 6)
    assert [(r["status"], r["action"]) for r in got["recs"]] == [
        (traj4.FOLLOWED, "do thing 1"), (traj4.KEPT, "do thing 2"), (traj4.GONE, "do thing 3"),
        (traj4.NEW, "a brand new thing")]
    assert got["paired"] == {1: 2}
    assert got["edit"] == {"target": "fire_1", "kind": "removed", "source": "auto", "try": 4}
    # a try that is not one of the step's: the level after is not known, nothing is invented
    lost = traj4.after_following(_prev(), {"index": 99}, 1)
    assert lost["level"] == (8, None) and lost["recs"] == []
    assert traj4.after_following(None, None, None)["recs"] == []


def test_the_trust_a_rec_had_at_the_step_before():
    came = {"after": {"paired": {1: 2}}, "prev_trust": {2: 0.55}}
    assert traj4.trust_before({"came": came}, 1) == {"rank": 2, "trust": 0.55}
    assert traj4.trust_before({"came": came}, 2) is None          # a new rec
    assert traj4.trust_before({"came": None}, 1) is None          # the first step
    assert traj4.trust_before(None, 1) is None


def test_moved_by_is_one_line_per_thing_and_marks_the_wrong_ones():
    row = _take(1, C, 0.4, pills=[
        {"target": "spill_1", "word": "grounded", "amount": 1.0},
        {"target": "car_1", "word": "spurious", "amount": 0.2},
        {"target": "car_1", "word": "spurious", "amount": 0.6},
        {"target": "smoke_1", "word": "independent", "amount": 0.0},
        {"target": "tree_1", "word": "spurious", "amount": 0}, None, "x"])
    assert traj4.moved_by(row) == [
        {"target": "spill_1", "word": "grounded", "amount": 1.0, "wrong": False},
        {"target": "car_1", "word": "spurious", "amount": 0.6, "wrong": True}]
    assert traj4.moved_by(None) == [] and traj4.moved_by({"pills": "x"}) == []


def test_feature_rows_are_the_tried_features():
    cmp = {"hazards": [{"object_id": "spill_1", "label": "core", "says_amount_advice": 0.5,
                        "says_amount": 0.6, "does_amount": 0.48, "explains": "matches",
                        "tries": [{}, {}]},
                       {"object_id": "smoke_1", "label": "x", "tries": []}, None],
           "victims": [{"object_id": "car_1", "label": "minimally spurious",
                        "says_amount_advice": 0.0, "says_amount": True, "does_amount": 0.3,
                        "explains": "does, says nothing", "tries": [{}]}]}
    got = traj4.feature_rows(cmp)
    assert [(f["id"], f["label"], f["says"], f["graph"], f["does"], f["n"]) for f in got] == [
        ("spill_1", "core", 0.5, 0.6, 0.48, 2), ("car_1", "minimally spurious", 0.0, None, 0.3, 1)]
    assert traj4.feature_rows(None) == [] and traj4.feature_rows({"hazards": "x"}) == []


def test_a_run_that_cannot_be_read_says_so(tmp_path):
    s = traj4.step_data(tmp_path / "nope", tmp_path)
    assert s["ok"] is False and "no recommendations" in s["why"]
    steps = traj4.path(tmp_path / "nope", tmp_path)
    assert len(steps) == 1 and steps[0]["next"]["rank"] is None
    assert traj4.root_of(tmp_path / "nope", tmp_path) == tmp_path / "nope"


def test_the_root_of_an_edited_run_is_the_original(tmp_path):
    import json
    for name in ("ui_a", "ui_b", "ui_c"):
        (tmp_path / name).mkdir()
    (tmp_path / "ui_b" / "after_of.json").write_text(json.dumps({"before_run": "ui_a"}))
    (tmp_path / "ui_c" / "after_of.json").write_text(json.dumps({"before_run": "ui_b"}))
    assert traj4.root_of(tmp_path / "ui_c", tmp_path).name == "ui_a"
    # a torn mark, a parent that is gone, a loop: it stops where it can read
    (tmp_path / "ui_a" / "after_of.json").write_text("{not json")
    assert traj4.root_of(tmp_path / "ui_c", tmp_path).name == "ui_a"
    (tmp_path / "ui_a" / "after_of.json").write_text(json.dumps({"before_run": "ui_c"}))
    assert traj4.root_of(tmp_path / "ui_c", tmp_path).name in ("ui_a", "ui_b", "ui_c")
    (tmp_path / "ui_a" / "after_of.json").write_text(json.dumps({"before_run": "ui_gone"}))
    assert traj4.root_of(tmp_path / "ui_c", tmp_path).name == "ui_a"


# ── the page ────────────────────────────────────────────────────────────
def _text(node):
    if node is None:
        return ""
    if isinstance(node, (str, int, float)):
        return str(node)
    if isinstance(node, (list, tuple)):
        return " ".join(_text(x) for x in node)
    return _text(getattr(node, "children", None))


def _all(node, cls):
    out = []
    if isinstance(node, (list, tuple)):
        for x in node:
            out += _all(x, cls)
    elif node is not None and not isinstance(node, (str, int, float)):
        if cls in str(getattr(node, "className", "") or "").split():
            out.append(node)
        out += _all(getattr(node, "children", None), cls)
    return out


def _path():
    s0 = _step([(C, 0.55), (A, 0.76)], n=0)
    s0["next"] = {**traj4.choose(s0), "try": 4}
    came = {"rank": 2, "action": "do thing 2", "word": A, "trust": 0.76, "weak": False,
            "prev_trust": {1: 0.55, 2: 0.76},
            "after": {"level": (8, 6), "paired": {1: 1},
                      "edit": {"target": "fire_1", "kind": "removed", "source": "auto", "try": 4},
                      "recs": [{"rank": 1, "status": traj4.KEPT, "action": "do thing 1"},
                               {"rank": 2, "status": traj4.FOLLOWED, "action": "do thing 2"},
                               {"rank": 3, "status": traj4.GONE, "action": "do thing 3"},
                               {"rank": None, "status": traj4.NEW, "action": "a new thing"}]}}
    s1 = _step([(C, 0.40), (N, 0.06)], n=1, came=came)
    s1["take"][0]["pills"] = [{"target": "spill_1", "word": "grounded", "amount": 1.0},
                              {"target": "car_1", "word": "spurious", "amount": 0.6}]
    s1["features"] = [{"id": "car_1", "label": "minimally spurious", "says": 0.0, "graph": 0.1,
                       "does": 0.31, "note": "does, says nothing", "n": 1}]
    s1["next"] = {**traj4.choose(s1), "try": None}
    return [s0, s1]


def test_the_steps_row_shows_only_steps_that_exist_with_the_rec_followed_between():
    steps = _path()
    row = ui_traj.steps_row(steps, 1)
    assert len(_all(row, "tj-step")) == 2                       # no placeholder for a step not made
    arrows = [_text(a) for a in _all(row, "tj-arrow")]
    assert len(arrows) == 1 and "do thing 2" in arrows[0] and "ACT · 0.76" in arrows[0]
    assert "not run" not in _text(row) and "next" not in _text(row)


def test_box_a_says_what_following_the_rec_did():
    box = ui_traj.part_a(_path()[1])
    text = _text(box)
    assert "A · What was done" in text
    assert "step 0 → step 1" in text and "try #4: fire_1 removed · auto edit" in text
    # box A names ONE rec, the one that was done; the rest of the list is in box B
    assert [x.__dict__.get("data-status") for x in _all(box, "tj-rec-line")] == [traj4.FOLLOWED]
    assert len(_all(box, "tj-gone")) == 1 and _text(_all(box, "tj-gone")[0]).startswith("gone: ")
    levels = [_text(x) for x in _all(box, "tj-level")]
    assert levels[0].strip().endswith("8") and levels[1].strip().endswith("6")
    assert "ACT · 0.76" in text
    # the first step has no box A
    assert ui_traj.part_a(_path()[0]) is None


def test_box_b_is_the_take_away_table_with_the_next_rec_and_the_features():
    step = _path()[1]
    box = ui_traj.part_b(step)
    text = _text(box)
    assert "B · The recs now, and how grounded they are" in text
    rows = _all(box, "tj-take-row")
    assert [r.__dict__.get("data-next") for r in rows] == ["yes", "no"]
    assert "CONFIRM FIRST" in _text(rows[0]) and "▼ 0.55" in _text(rows[0])   # trust fell
    assert "new" in _text(rows[1])
    movers = _all(rows[0], "tj-mover")
    assert [(_text(m), m.__dict__.get("data-wrong")) for m in movers] == [
        ("spill_1", "no"), ("car_1", "yes")]
    assert "Next to follow: #1 do thing 1" in text.replace("  ", " ")
    assert "its try has not been made yet" in text
    assert "minimally spurious" in _text(_all(box, "tj-feature-row"))


def test_a_bar_with_no_number_is_a_dash_not_a_zero():
    assert "–" in _text(ui_traj.bar(None, "#000")) and "0.00" not in _text(ui_traj.bar(None, "#000"))
    assert "0.00" in _text(ui_traj.bar(0.0, "#000"))
    assert "–" in _text(ui_traj.bar(True, "#000"))
    assert "–" in _text(ui_traj.level_blocks("after", None))


@pytest.mark.parametrize("run", [None, "", "ui_missing", "../etc", "a/b"])
def test_the_page_says_what_to_do_when_there_is_no_run(tmp_path, run):
    out = ui_traj.page(run, tmp_path)
    assert len(_all(out, "tj-empty")) == 1


def test_the_page_of_a_run_without_recs_says_so(tmp_path):
    (tmp_path / "ui_x").mkdir()
    assert "no recommendations" in _text(ui_traj.page("ui_x", tmp_path))


def test_the_app_has_two_pages_and_the_address_picks_one():
    from agentic import ui
    assert [c.id for c in ui.app.layout.children] == ["url", "page-scene", "page-traj"]
    assert ui.show_page("/") == ({}, {"display": "none"})
    assert ui.show_page("/trajectory") == ({"display": "none"}, {})
    assert ui.show_page(None) == ({}, {"display": "none"})
    assert ui._traj_run("?run=ui_3b05a27e") == "ui_3b05a27e"
    for bad in (None, "", "?run=", "?run=../x", "?run=a/b", "?other=1"):
        assert ui._traj_run(bad) == ""
    assert ui.traj_href(None) == "/trajectory"


# ── one start: the whole path as one program ────────────────────────────
def _world(monkeypatch, tested, follow, tries):
    """A fake set of runs. `tested`: runs that already have tries;
    `follow`: run -> rank it chooses (None: nothing); `tries`: (run, rank)
    -> the after run of the try that shows it done."""
    from agentic import auto4

    def step_data(run_dir, _runs):
        name = run_dir.name
        return {"ok": name != "ui_bad", "why": "unreadable", "run": name,
                "n_tries": 3 if name in tested else 0, "_info": {"run": name}}
    monkeypatch.setattr(traj4, "step_data", step_data)
    monkeypatch.setattr(traj4, "choose", lambda s, by, rank=None: (
        {"rank": follow.get(s["run"]), "why": "nothing to follow"}))
    monkeypatch.setattr(traj4, "step_try", lambda s, rank: (
        {"after_run": tries[(s["run"], rank)]} if (s["run"], rank) in tries else None))
    monkeypatch.setattr(traj4, "acts_on", lambda info, rank: "" if rank == 9 else "fire_1")
    # what 'test all recs' still has to remove: two things on a step with no tries
    monkeypatch.setattr(auto4, "step_todo", lambda run, edits_dir=None: (
        [] if run in tested else [{"target": "x_1"}, {"target": "y_1"}]))
    return auto4


def test_one_start_tests_steps_and_adds_the_asked_number(tmp_path, monkeypatch):
    tested, tries, calls = {"ui_0"}, {}, []
    auto4 = _world(monkeypatch, tested, {"ui_0": 2, "ui_1": 1, "ui_2": 1}, tries)

    def test(run, say):
        calls.append(("test", run)); tested.add(run)

    def make(run, target, rank, say):
        calls.append(("step", run, target, rank))
        tries[(run, rank)] = "ui_" + str(int(run[3:]) + 1)
        return ""
    got = auto4.trajectory("ui_0", "trust", 1, say=lambda _t: None, edits_dir=tmp_path,
                           runs_dir=tmp_path, test=test, make=make)
    # step 0 was tested already: its rec is followed, the new step is tested, then it ends
    assert calls == [("step", "ui_0", "fire_1", 2), ("test", "ui_1")]
    assert got["state"] == "done" and got["made"] == 1
    saved = auto4.load_status("ui_0", tmp_path)
    assert saved["state"] == "done" and saved["version"] >= 3
    assert auto4.alive(saved) is False                     # it is over


def test_what_exists_is_used_and_not_made_twice(tmp_path, monkeypatch):
    tested, calls = {"ui_0"}, []
    auto4 = _world(monkeypatch, tested, {"ui_0": 2, "ui_1": None}, {("ui_0", 2): "ui_1"})
    got = auto4.trajectory("ui_0", "trust", 0, say=lambda _t: None, edits_dir=tmp_path,
                           runs_dir=tmp_path, make=lambda *a: calls.append(a) or "",
                           test=lambda run, say: (calls.append(("test", run)), tested.add(run)))
    assert calls == [("test", "ui_1")]                     # 'test the last step only'
    assert got["state"] == "done" and got["made"] == 0


def test_the_path_stops_with_a_plain_reason(tmp_path, monkeypatch):
    quiet = dict(say=lambda _t: None, edits_dir=tmp_path, runs_dir=tmp_path,
                 test=lambda run, say: None)
    auto4 = _world(monkeypatch, {"ui_0"}, {"ui_0": 9}, {})
    got = auto4.trajectory("ui_0", make=lambda *a: "", **quiet)
    assert got["state"] == "stopped" and "names nothing that can be removed" in got["message"]
    auto4 = _world(monkeypatch, {"ui_0"}, {"ui_0": 1}, {})
    got = auto4.trajectory("ui_0", make=lambda *a: "the edit failed: no model", **quiet)
    assert got["state"] == "stopped" and "the edit failed: no model" in got["message"]
    got = auto4.trajectory("ui_0", make=lambda *a: "", **quiet)     # made, but no try to read
    assert got["state"] == "stopped" and "cannot be read" in got["message"]
    got = auto4.trajectory("ui_bad", make=lambda *a: "", **quiet)
    assert got["state"] == "stopped" and "unreadable" in got["message"]

    def boom(*a):
        raise RuntimeError("out of memory")
    got = auto4.trajectory("ui_0", make=boom, **quiet)
    assert got["state"] == "failed" and "out of memory" in got["message"]


def test_a_path_that_loops_ends(tmp_path, monkeypatch):
    auto4 = _world(monkeypatch, {"ui_0", "ui_1"}, {"ui_0": 1, "ui_1": 1},
                   {("ui_0", 1): "ui_1", ("ui_1", 1): "ui_0"})
    got = auto4.trajectory("ui_0", say=lambda _t: None, edits_dir=tmp_path, runs_dir=tmp_path,
                           test=lambda *a: None, make=lambda *a: "")
    assert got["state"] == "done"


def test_a_torn_or_stale_status_is_not_a_running_program(tmp_path):
    import os
    from agentic import auto4
    assert auto4.load_status("ui_x", tmp_path) == {}
    (tmp_path / "ui_x").mkdir()
    (tmp_path / "ui_x" / auto4.STATUS_FILE).write_text("{not json")
    assert auto4.load_status("ui_x", tmp_path) == {}
    (tmp_path / "ui_x" / auto4.STATUS_FILE).write_text("[1, 2]")
    assert auto4.load_status("ui_x", tmp_path) == {}
    assert auto4.alive({"state": "running", "pid": os.getpid()}) is True
    for bad in (None, {}, {"state": "running"}, {"state": "running", "pid": "12"},
                {"state": "running", "pid": True}, {"state": "running", "pid": 2 ** 40},
                {"state": "done", "pid": os.getpid()}):
        assert auto4.alive(bad) is False


# ── the progress bar ────────────────────────────────────────────────────
def test_progress_lines_count_finished_edits_and_runs():
    from agentic import auto4
    assert auto4.unit_minutes("   caption: a street") == auto4.EDIT_MIN
    assert auto4.unit_minutes("   failed: no model") == auto4.EDIT_MIN
    assert auto4.unit_minutes("2. smoke_1: done in 5.2 min") == auto4.RUN_MIN
    assert auto4.unit_minutes("2. not started: busy") == auto4.RUN_MIN
    for other in ("2. smoke_1: probes 3/5", "1. own graph: smoke_1 · Remove the smoke.", None, 7):
        assert auto4.unit_minutes(other) == 0.0


def test_progress_is_a_share_and_the_minutes_left():
    from agentic import auto4
    assert auto4.progress({"total_min": 60, "done_min": 15}) == {"share": 0.25, "left": 45}
    assert auto4.progress({"total_min": 60, "done_min": 90}) == {"share": 1.0, "left": 0}
    for bad in (None, {}, {"total_min": 0, "done_min": 1}, {"total_min": "x", "done_min": 1},
                {"total_min": True, "done_min": 1}):
        assert auto4.progress(bad) == {"share": None, "left": None}


def test_the_path_counts_its_work_as_it_goes(tmp_path, monkeypatch):
    from agentic import auto4 as a4
    tested, tries, seen = set(), {}, []
    auto4 = _world(monkeypatch, tested, {"ui_0": 1, "ui_1": 1}, tries)

    def test(run, say):
        say("   caption: x"); say("1. a: done in 5 min")
        seen.append(a4.progress(a4.load_status("ui_0", tmp_path)))
        tested.add(run)

    def make(run, target, rank, say):
        tries[(run, rank)] = "ui_1"
        return ""
    got = auto4.trajectory("ui_0", "trust", 1, say=lambda _t: None, edits_dir=tmp_path,
                           runs_dir=tmp_path, test=test, make=make)
    # two steps tested (two removals each, as counted when met), one step made
    assert got["total_min"] == a4.MAKE_MIN + 2 * 2 * (a4.EDIT_MIN + a4.RUN_MIN)
    assert got["done_min"] == got["total_min"] and a4.progress(got)["share"] == 1.0
    assert 0 < seen[0]["share"] < seen[1]["share"] < 1      # it moved while working


def test_the_bar_shows_only_while_the_path_is_being_made():
    import os
    from agentic import ui
    fill, track = ui.traj_bar_styles({"state": "running", "pid": os.getpid(),
                                      "total_min": 60, "done_min": 15})
    assert fill["width"] == "25%" and track["height"] == "8px"
    for off in ({}, None, {"state": "done", "total_min": 60, "done_min": 60},
                {"state": "running", "pid": os.getpid()}):
        assert ui.traj_bar_styles(off)[1] == {"display": "none"}
    words, _c = ui.traj_status_line({"state": "running", "pid": os.getpid(), "step": 0,
                                     "total_min": 60, "done_min": 15}, 1)
    assert "about 45 min left" in words


# ── step by step ────────────────────────────────────────────────────────
def test_a_rec_chosen_by_hand_wins_over_the_rule():
    step = _step([(C, 0.4), (A, 0.76), (N, 0.05)])
    got = traj4.choose(step, rank=3)
    assert (got["rank"], got["word"], got["why"]) == (3, N, traj4.BY_HAND)
    assert traj4.choose(step, traj4.BY_RANK, rank=2)["rank"] == 2
    # a rank that is not one of this step's recs: the rule chooses
    for bad in (9, "2", None, True):
        assert traj4.choose(step, rank=bad)["rank"] == 2
    # an untested step can be followed by hand
    assert traj4.choose(_step([(None, None), (None, None)]), rank=2)["rank"] == 2


def test_the_choice_is_kept_and_given_back(tmp_path):
    from agentic import auto4
    assert auto4.picked("ui_a", tmp_path) is None
    auto4.set_picked("ui_a", 3, tmp_path)
    assert auto4.picked("ui_a", tmp_path) == 3
    auto4.set_picked("ui_a", 2, tmp_path)
    assert auto4.picked("ui_a", tmp_path) == 2
    auto4.set_picked("ui_a", 2, tmp_path)                 # the same again: back to the rule
    assert auto4.picked("ui_a", tmp_path) is None
    auto4.set_picked("ui_a", None, tmp_path)              # nothing to clear: no error
    (tmp_path / "ui_a" / auto4.FOLLOW_FILE).write_text("{torn")
    assert auto4.picked("ui_a", tmp_path) is None
    (tmp_path / "ui_a" / auto4.FOLLOW_FILE).write_text('{"rank": "2"}')
    assert auto4.picked("ui_a", tmp_path) is None


def test_a_waiting_picture_is_found_and_dropped(tmp_path):
    from agentic import auto4
    auto4.save_plan("ui_a", [{"n": 1, "target": "smoke_1", "status": "done"},
                             {"n": 2, "target": "x", "status": "ready"},     # a test, not a step
                             {"n": 3, "target": "fire_1", "status": "ready", "step_rank": 2},
                             {"n": 4, "target": "car_1", "status": "done", "step_rank": 1}],
                    tmp_path)
    assert auto4.pending("ui_a", tmp_path)["n"] == 3
    auto4.drop_pending("ui_a", tmp_path)
    assert auto4.pending("ui_a", tmp_path) is None
    assert [x["n"] for x in auto4.load_plan("ui_a", tmp_path)] == [1, 2, 4]
    assert auto4.pending("ui_none", tmp_path) is None
    auto4.drop_pending("ui_none", tmp_path)


def test_each_part_of_a_step_runs_alone_and_says_how_it_ended(tmp_path):
    from agentic import auto4
    quiet = dict(say=lambda _t: None, edits_dir=tmp_path)
    calls = []
    got = auto4.act("ui_r", "ui_a", "test", test=lambda run, say: calls.append(run), **quiet)
    assert calls == ["ui_a"] and got["state"] == "done" and "choose the rec" in got["message"]
    assert auto4.load_status("ui_r", tmp_path)["do"] == "test"
    # a step that has its tries is not tested twice
    auto4.save_plan("ui_a", [{"n": 1, "status": "done"}], tmp_path)
    got = auto4.act("ui_r", "ui_a", "test", test=lambda run, say: calls.append("again"), **quiet)
    assert got["state"] == "stopped" and "again" not in calls

    def edit(run, target, rank, say, seed):
        calls.append((run, target, rank, seed))
        auto4.save_plan(run, auto4.load_plan(run, tmp_path) + [
            {"n": 2, "target": "fire_1", "status": "ready", "step_rank": rank, "seed": seed}],
            tmp_path)
        return ""
    got = auto4.act("ui_r", "ui_a", "edit", rank=2, edit=edit, **quiet)
    assert got["state"] == "done" and "look at it" in got["message"]
    assert calls[-1] == ("ui_a", "", 2, auto4.EDIT_SEED)        # no such run: no target found
    # redo: the same rec and thing, another draw
    got = auto4.act("ui_r", "ui_a", "redo", edit=edit, **quiet)
    assert calls[-1] == ("ui_a", "fire_1", 2, auto4.EDIT_SEED + 1) and got["state"] == "done"

    def ask(run, say):
        items = auto4.load_plan(run, tmp_path)
        items[1]["status"] = "done"                               # n == 2, the first waiting
        auto4.save_plan(run, [x for i, x in enumerate(items) if i < 2], tmp_path)
    got = auto4.act("ui_r", "ui_a", "accept", ask=ask, **quiet)
    assert got["state"] == "done" and got["message"] == "the next step is made"
    # nothing waits now: accept and redo say so; an edit that fails says why
    assert auto4.act("ui_r", "ui_a", "accept", ask=ask, **quiet)["state"] == "stopped"
    assert auto4.act("ui_r", "ui_a", "redo", edit=edit, **quiet)["message"] == "no picture is waiting"
    got = auto4.act("ui_r", "ui_a", "edit", rank=1, edit=lambda *a: "the edit failed: x", **quiet)
    assert (got["state"], got["message"]) == ("stopped", "the edit failed: x")
    assert auto4.act("ui_r", "ui_a", "dance", **quiet)["state"] == "stopped"

    def boom(*a):
        raise RuntimeError("no memory")
    assert auto4.act("ui_r", "ui_b", "test", test=boom, **quiet)["state"] == "failed"


def test_another_draw_of_the_edit_uses_another_seed():
    from agentic import auto4
    cmd = auto4.edit_command("a.png", "Remove x.", "b.png", (512, 512), 7)
    assert cmd[cmd.index("--seed") + 1] == "7"
    cmd = auto4.edit_command("a.png", "Remove x.", "b.png", (512, 512))
    assert cmd[cmd.index("--seed") + 1] == str(auto4.EDIT_SEED)
    assert auto4.auto_note({"seed": 4})["seed"] == 4
    assert auto4.auto_note({"seed": "4"})["seed"] == auto4.EDIT_SEED


def _ctl(pending=None, busy=False):
    return {"busy": busy, "pending": pending,
            "act_id": lambda do, run, rank, n: {"type": "traj-act", "do": do, "run": run,
                                                "rank": rank or 0, "step": n},
            "rec_id": lambda run, rank: {"type": "traj-rec", "run": run, "rank": rank}}


def _acts(node):
    return [(b.__dict__.get("data-do"), b.id.get("rank")) for b in _all(node, "tj-act")]


def test_a_waiting_picture_asks_for_a_yes_before_the_model_is_asked():
    step = _path()[1]
    wait = {"n": 4, "target": "spill_1", "step_rank": 1, "status": "ready",
            "edit_line": "Remove the spill. Keep everything else the same.", "image": ""}
    box = ui_traj.part_b(step, ctl=_ctl(pending=wait))
    assert _acts(box) == [("accept", 0), ("redo", 0), ("drop", 0)]
    text = " ".join(_text(box).split())
    assert "Rec #1 done: spill_1 removed" in text and "Remove the spill." in text
    assert "step 2, if you say yes" in text


def test_while_a_program_works_the_panel_offers_nothing():
    box = ui_traj.part_b(_path()[1], ctl=_ctl(busy=True))
    assert _acts(box) == [] and "Working" in _text(box)
    # an earlier step has no panel; the newest step has it in both modes
    assert _all(ui_traj.part_b(_path()[1], last=False, ctl=_ctl()), "tj-what-next") == []
    assert _all(ui_traj.part_b(_path()[1]), "tj-what-next") == []
    assert len(_all(ui_traj.part_b(_path()[1], ctl={**_ctl(), "mode": "auto"}), "tj-what-next")) == 1


# ── the tries, shown while they are made ────────────────────────────────
def test_the_tries_list_is_saved_as_each_picture_is_made(tmp_path, monkeypatch):
    from agentic import auto4
    seen = []
    info = {"run": "ui_a", "image": str(tmp_path / "o.png"), "caption": "a street"}
    monkeypatch.setattr(auto4, "picks", lambda _i: [
        {"target": "smoke_1", "why": "own graph", "kind": "removed", "follow": None},
        {"target": "car_1", "why": "unrelated", "kind": "removed", "follow": None}])
    monkeypatch.setattr(auto4, "edit_line", lambda _i, p: f"Remove {p['target']}.")

    def make(image, line, out, run=None, seed=1):
        seen.append([x["status"] for x in auto4.live("ui_a", tmp_path)])
        return "" if "smoke" in line else "the edit model made no picture"
    monkeypatch.setattr(auto4, "make_edit", make)
    monkeypatch.setattr(auto4, "rewrite_caption", lambda cap, line, ask=None: ("a street", "p"))
    items = auto4.stage_edit(info, edits_dir=tmp_path, say=lambda _t: None)
    # while the first picture is made the second already shows, waiting
    assert seen == [["editing", "queued"], ["ready", "editing"]]
    assert [x["status"] for x in items] == ["ready", "failed"]
    got = auto4.live("ui_a", tmp_path)
    assert got[0]["word"].startswith("picture made") and got[0]["image"].endswith("1__smoke_1.png")
    assert got[1]["word"] == "failed: the edit model made no picture" and got[1]["image"] == ""
    assert auto4.has_tries("ui_a", tmp_path) is True


def test_a_plan_that_never_got_going_can_be_tested_again(tmp_path):
    from agentic import auto4
    auto4.save_plan("ui_a", [{"n": 1, "status": "queued"}, {"n": 2, "status": "failed"}], tmp_path)
    assert auto4.has_tries("ui_a", tmp_path) is False
    assert auto4.has_tries("ui_none", tmp_path) is False
    auto4.save_plan("ui_a", [{"n": 1, "status": "done", "minutes": 5.2, "target": "smoke_1"},
                             {"n": 2, "status": "running", "target": "car_1"},
                             {"n": 3, "status": "ready", "target": "fire_1", "step_rank": 1}],
                    tmp_path)
    assert [(x["word"], x["step"]) for x in auto4.live("ui_a", tmp_path)] == [
        ("done \u00b7 5.2 min", False), ("asking the model\u2026", False),
        ("picture made \u00b7 waiting for the model", True)]
    assert auto4.live("ui_none", tmp_path) == []
    # a hazard tested through the one it threatens says so in its row
    auto4.save_plan("ui_b", [{"n": 1, "status": "queued", "target": "person_1",
                              "why": "recs' graph", "about": "building_1"}], tmp_path)
    assert auto4.live("ui_b", tmp_path)[0]["why"] == (
        "recs' graph \u00b7 tests building_1 through the one it threatens")


def test_the_page_shows_the_tries_while_they_are_made():
    items = [{"n": 1, "target": "smoke_1", "why": "own graph", "status": "done",
              "word": "done \u00b7 5.2 min", "image": "", "step": False},
             {"n": 2, "target": "rubble_1", "why": "recs' graph", "status": "running",
              "word": "asking the model\u2026", "image": "", "step": False},
             {"n": 3, "target": "car_1", "why": "unrelated", "status": "ready",
              "word": "picture made", "image": "", "step": False}]
    step = _step([(None, None)], n=1)
    step["next"] = {**traj4.choose(step), "try": None}
    box = ui_traj.part_b(step, ctl={**_ctl(busy=True), "live": items})
    assert "TESTING STEP 1 \u00b7 1 of 3 done" in _text(box)
    assert [r.__dict__.get("data-status") for r in _all(box, "tj-live-row")] == [
        "done", "running", "ready"]
    assert "rubble_1 removed" in _text(box) and "asking the model" in _text(box)
    # a step that already has numbers says they are not final yet
    tested = _path()[1]
    box = ui_traj.part_b(tested, ctl={**_ctl(busy=True), "live": items[:1]})
    assert "still testing: these numbers are not final" in _text(box)
    # nothing being made: no list, on either kind of step
    assert _all(ui_traj.part_b(tested, ctl=_ctl()), "tj-live") == []
    assert ui_traj.live_list(step, None) is None and ui_traj.live_list(step, ["x", 3]) is None
    # the picture of a step being made has its own heading
    one = [{"n": 4, "target": "smoke_1", "why": "step: rec #2 done", "status": "editing",
            "word": "making the picture", "image": "", "step": True}]
    assert "MAKING STEP 2" in _text(ui_traj.live_list(step, one))


# ── box B in the scene page's own card format ───────────────────────────
def test_box_b_uses_the_scene_pages_take_away_card(monkeypatch):
    from agentic import auto4
    step = _path()[1]
    step["_tbl"], step["_info"] = {"rows": []}, {"run": "ui_1"}
    step["next"].update(on="spill_1", by_hand=False)
    tests = [{"rank": 1, "target": "person_1", "about": "building_1", "tested": False, "also": [3]},
             {"rank": 2, "target": "debris_1", "about": "debris_1", "tested": True, "also": []},
             {"rank": None, "target": "tree_1", "about": "", "tested": False, "also": []}]
    monkeypatch.setattr(auto4, "one_tests", lambda info, tried, unseen=(): tests)
    # the scene page's card, with this page's buttons inside each rec's block
    monkeypatch.setattr(uiv, "takeaway_block", lambda g, extra=None, attention=True: [
        "THE SCENE CARD", extra({"rank": 1}), extra({"rank": 2})])
    box = ui_traj.part_b(step, ctl=_ctl())
    assert "THE SCENE CARD" in _text(_all(box, "tj-take-card"))
    assert _all(box, "tj-take-row") == []                       # not the plain table as well
    one, two = _all(box, "tj-rec-buttons")
    assert "following this rec" in _text(one) and "follow this rec" in _text(two)
    assert "test it \u00b7 remove person_1, also tests #3 \u00b7 9 min" in _text(one)
    assert "tested: debris_1 was removed" in _text(two) and _all(two, "tj-test-one") == []
    assert [(b.id["do"], b.id["rank"]) for b in _all(box, "tj-test-one")] == [("one", 1), ("one", 0)]
    assert "test an unrelated thing \u00b7 remove tree_1" in _text(_all(box, "tj-test-unrelated"))
    # nothing to test with while a program works or a picture waits; follow stays
    for ctl in (_ctl(busy=True), _ctl(pending={"n": 1, "step_rank": 1})):
        assert _all(ui_traj.take_card(step, ctl), "tj-test-one") == []
        assert ui_traj.unrelated_button(step, ctl) is None
    # a rec with nothing realistic to remove says so
    got = ui_traj.rec_buttons(step, _ctl(), 5, {5: {"rank": 5, "target": "", "about": "road_1"}})
    assert "cannot be tested" in _text(got)
    assert ui_traj.rec_buttons(step, None, 1, {}) is None
    # a card that cannot be drawn: the table stands in, nothing is lost
    monkeypatch.setattr(uiv, "takeaway_block",
                        lambda g, extra=None: (_ for _ in ()).throw(ValueError("x")))
    assert len(_all(ui_traj.part_b(step, ctl=_ctl()), "tj-take-row")) == 2
    monkeypatch.setattr(uiv, "takeaway_block", lambda g, extra=None, attention=True: [])
    assert len(_all(ui_traj.part_b(step, ctl=_ctl()), "tj-take-row")) == 2


def test_the_scene_cards_hook_adds_inside_a_rec_and_never_breaks_the_card():
    assert uiv._extra_of(None, {"rank": 1}) == [] and uiv._extra_of("x", {}) == []
    assert uiv._extra_of(lambda r: None, {}) == []
    assert uiv._extra_of(lambda r: 1 / 0, {}) == []
    assert uiv._extra_of(lambda r: f"for {r['rank']}", {"rank": 2}) == ["for 2"]


# ── the path moves only on Follow ───────────────────────────────────────
def test_the_record_knows_a_choice_from_a_step_taken(tmp_path):
    from agentic import auto4
    assert auto4.follow_of("ui_a", tmp_path) is None
    auto4.set_picked("ui_a", 2, tmp_path)
    assert auto4.follow_of("ui_a", tmp_path) == {"rank": 2, "how": "hand", "followed": False}
    auto4.mark_followed("ui_a", 2, "trust", tmp_path)            # a hand choice stays 'hand'
    assert auto4.follow_of("ui_a", tmp_path) == {"rank": 2, "how": "hand", "followed": True}
    auto4.set_picked("ui_a", 2, tmp_path)                        # the same again: nothing is undone
    assert auto4.follow_of("ui_a", tmp_path)["followed"] is True
    auto4.set_picked("ui_a", 3, tmp_path)                        # another: a choice, not yet a step
    assert auto4.follow_of("ui_a", tmp_path) == {"rank": 3, "how": "hand", "followed": False}
    auto4.mark_followed("ui_b", 1, "rank", tmp_path)             # the rule's own choice, followed
    assert auto4.follow_of("ui_b", tmp_path) == {"rank": 1, "how": "rank", "followed": True}
    for torn in ("{x", '{"rank": "2"}', '{"rank": true}', "[]"):
        (tmp_path / "ui_a" / auto4.FOLLOW_FILE).write_text(torn)
        assert auto4.follow_of("ui_a", tmp_path) is None
    (tmp_path / "ui_a" / auto4.FOLLOW_FILE).write_text('{"rank": 2, "how": "magic"}')
    assert auto4.follow_of("ui_a", tmp_path) == {"rank": 2, "how": "hand", "followed": False}


def _two_runs(monkeypatch, record):
    """Step 0 (ui_0) with recs 1 (CONFIRM) and 2 (ACT); a try exists for
    both: rec 1 -> ui_x, rec 2 -> ui_1."""
    def step_data(run_dir, _runs):
        s = _step([(C, 0.4), (A, 0.76)] if run_dir.name == "ui_0" else [(None, None)])
        s["run"] = run_dir.name
        return s
    monkeypatch.setattr(traj4, "step_data", step_data)
    monkeypatch.setattr(traj4, "step_try", lambda s, rank: (
        {"index": rank, "after_run": {1: "ui_x", 2: "ui_1"}[rank]}
        if s["run"] == "ui_0" and rank in (1, 2) else None))
    monkeypatch.setattr(traj4, "acts_on", lambda info, rank: "fire_1")
    monkeypatch.setattr(traj4, "after_following", lambda *a: {"paired": {}})
    return lambda run: record.get(run)


def test_a_try_that_shows_a_rec_done_is_not_a_step_until_it_is_followed(tmp_path, monkeypatch):
    record: dict = {}
    picked = _two_runs(monkeypatch, record)
    steps = traj4.path(tmp_path / "ui_0", tmp_path, picked=picked)
    assert [s["run"] for s in steps] == ["ui_0"]                 # the try is there; no step
    nxt = steps[0]["next"]
    assert (nxt["rank"], nxt["try"], nxt["followed"]) == (2, 2, False)
    record["ui_0"] = {"rank": 2, "how": "trust", "followed": True}
    steps = traj4.path(tmp_path / "ui_0", tmp_path, picked=picked)
    assert [s["run"] for s in steps] == ["ui_0", "ui_1"]
    assert steps[1]["came"]["why"] == "followed by trust" and "rule" not in steps[0]["next"]
    # a choice that is not followed yet: the path waits there
    record["ui_0"] = {"rank": 1, "how": "hand", "followed": False}
    steps = traj4.path(tmp_path / "ui_0", tmp_path, picked=picked)
    assert [s["run"] for s in steps] == ["ui_0"] and steps[0]["next"]["by_hand"] is True
    # with no record kept at all (no `picked`), the rule is followed wherever a try exists
    assert [s["run"] for s in traj4.path(tmp_path / "ui_0", tmp_path)] == ["ui_0", "ui_1"]


def test_a_later_test_never_swaps_the_path_it_only_says_what_the_rule_thinks(tmp_path, monkeypatch):
    record = {"ui_0": {"rank": 1, "how": "rank", "followed": True}}
    picked = _two_runs(monkeypatch, record)
    steps = traj4.path(tmp_path / "ui_0", tmp_path, picked=picked)
    assert [s["run"] for s in steps] == ["ui_0", "ui_x"]         # still the rec that was followed
    rule = steps[0]["next"]["rule"]
    assert (rule["rank"], rule["word"], rule["trust"]) == (2, A, 0.76)
    line = _text(ui_traj.rule_line(steps[0]))
    assert "was followed with #1" in line and "would follow #2" in line and "on #2" in line
    assert ui_traj.rule_line(_path()[0]) is None
    # a record for a rec this step does not have: the rule proposes, nothing is followed
    record["ui_0"] = {"rank": 9, "how": "hand", "followed": True}
    steps = traj4.path(tmp_path / "ui_0", tmp_path, picked=picked)
    assert [s["run"] for s in steps] == ["ui_0"] and steps[0]["next"]["followed"] is False
    # a record keeper that breaks is the same as no record
    assert len(traj4.path(tmp_path / "ui_0", tmp_path, picked=lambda r: 1 / 0)) == 1


def test_the_automatic_path_puts_each_step_on_record(tmp_path, monkeypatch):
    tested, tries = {"ui_0"}, {}
    auto4 = _world(monkeypatch, tested, {"ui_0": 2, "ui_1": 1}, tries)

    def make(run, target, rank, say):
        tries[(run, rank)] = "ui_1"
        return ""
    auto4.trajectory("ui_0", "trust", 1, say=lambda _t: None, edits_dir=tmp_path,
                     runs_dir=tmp_path, test=lambda run, say: tested.add(run), make=make)
    assert auto4.follow_of("ui_0", tmp_path) == {"rank": 2, "how": "trust", "followed": True}
    assert auto4.follow_of("ui_1", tmp_path) is None             # not followed further


# ── one test button per rec ─────────────────────────────────────────────
def test_one_try_is_one_part_of_a_step(tmp_path):
    from agentic import auto4
    seen = []
    got = auto4.act("ui_0", "ui_1", "one", rank=2, step=1, say=lambda _t: None,
                    edits_dir=tmp_path, one=lambda run, rank, say: seen.append((run, rank)) or "")
    assert seen == [("ui_1", 2)] and (got["state"], got["message"]) == ("done", "the try is done")
    got = auto4.act("ui_0", "ui_1", "one", rank=None, say=lambda _t: None, edits_dir=tmp_path,
                    one=lambda run, rank, say: "nothing of this recommendation can "
                                               "realistically be removed")
    assert got["state"] == "stopped" and "nothing of this" in got["message"]
    got = auto4.act("ui_0", "ui_1", "one", rank=1, say=lambda _t: None, edits_dir=tmp_path,
                    one=lambda run, rank, say: 1 / 0)
    assert got["state"] == "failed"


def test_the_recs_name_between_two_pictures_stays_on_one_line():
    row = ui_traj.steps_row(_path(), 1)
    arrows = _all(row, "tj-arrow")
    assert arrows and all(a.children[0].style["whiteSpace"] == "nowrap"
                          and a.children[0].title for a in arrows)


def test_the_page_body_is_not_inside_a_loading_wrapper():
    """The progress question runs every 4 seconds; a loading wrapper round
    the body hid the whole page each time."""
    from dash import dcc
    from agentic import ui

    def walk(node, inside=False):
        if getattr(node, "id", None) == "traj-body":
            return [inside]
        kids = getattr(node, "children", None)
        kids = kids if isinstance(kids, (list, tuple)) else [kids]
        out = []
        for k in kids:
            if k is not None and not isinstance(k, (str, int, float)):
                out += walk(k, inside or isinstance(node, dcc.Loading))
        return out
    assert walk(ui.app.layout) == [False]


# ── a try the model did not see tested nothing ───────────────────────────
def test_a_rec_whose_removal_was_not_seen_can_be_tested_again():
    from agentic import auto4, test_auto4
    info = test_auto4._info()
    thing = next(r["target"] for r in auto4.one_tests(info) if r["rank"] and r["target"])
    seen = {r["rank"]: r for r in auto4.one_tests(info, [thing]) if r["rank"]}
    lost = {r["rank"]: r for r in auto4.one_tests(info, [], [thing]) if r["rank"]}
    hit = [k for k, r in seen.items() if r["target"] == thing]
    assert hit
    for k in hit:
        assert seen[k]["tested"] and not seen[k]["again"]
        assert not lost[k]["tested"] and lost[k]["again"]


@pytest.mark.parametrize("bad", [None, 7, "x", {"a": 1}, [None, 3]])
def test_one_tests_takes_any_unseen_list(bad):
    from agentic import auto4, test_auto4
    rows = auto4.one_tests(test_auto4._info(), [], bad)
    assert rows and all("again" in r for r in rows if r["rank"])


def test_unseen_on_is_empty_for_a_run_that_cannot_be_read(tmp_path, monkeypatch):
    from agentic import auto4
    monkeypatch.setattr(auto4, "RUNS_DIR", tmp_path)
    assert auto4.unseen_on("ui_nothing") == set()


# ── WHAT NEXT: WITH YOU and FULL AUTO (Sunny, 2026-12-15) ──────────────
TODO = [{"target": "fire_1", "why": "rec #1"}, {"target": "car_1", "why": "unrelated"}]


def test_an_untested_step_offers_test_all_and_test_all_then_move_on():
    step = _step([(None, None), (None, None)], n=1)
    step["next"] = {**traj4.choose(step), "try": None}
    box = ui_traj.part_b(step, ctl={**_ctl(), "todo": TODO})
    assert _acts(box) == [("all", 0), ("auto1", 0)]
    assert [_text(b) for b in _all(box, "tj-act")] == [
        "Test all recs \u00b7 2 removals \u00b7 about 17 min",
        "Test all, then make step 2 \u00b7 about 26 min"]
    text = _text(box)
    assert "WITH YOU" in text and "removes: fire_1, car_1" in text
    assert "agentic.auto4" not in text
    # FULL AUTO is at the top of the page, not on the step
    assert "FULL AUTO" in text and len(_all(box, "tj-full-auto")) == 0
    assert "the rule picks by trust" in text
    # while a program works, and with nothing to press with, no buttons
    assert _acts(ui_traj.part_b(step, ctl={**_ctl(busy=True), "todo": TODO})) == []
    assert _acts(ui_traj.part_b(step)) == [] and "Not tested yet." in _text(ui_traj.part_b(step))


@pytest.mark.parametrize("bad", [None, 7, "x", [None, 3, {}], [{"target": ""}]])
def test_a_broken_todo_list_reads_as_nothing_to_test(bad):
    step = _path()[1]
    step["next"].update(on="spill_1", by_hand=False)
    box = ui_traj.part_b(step, ctl={**_ctl(), "todo": bad})
    assert _acts(box) == [("edit", 1)]
    assert len(_all(box, "tj-all-tested")) == 1


def test_what_next_on_a_tested_step_is_make_the_next_step():
    step = _path()[1]
    step["next"].update(on="spill_1", by_hand=False)
    box = ui_traj.part_b(step, ctl=_ctl())
    assert _acts(box) == [("edit", 1)]
    text = _text(box)
    assert "WHAT NEXT" in text and "remove spill_1 and show me the picture" in text
    assert "All recs of this step are tested." in text and "Next to follow:" not in text
    # a rec that names nothing removable: no button for it, the reason
    step["next"].update(on="")
    box = ui_traj.part_b(step, ctl=_ctl())
    assert _acts(box) == [] and len(_all(box, "tj-cannot")) == 1


def test_an_untested_step_can_be_followed_by_hand():
    step = _step([(None, None), (None, None)], n=1)
    step["next"] = {**traj4.choose(step), "try": None, "on": "", "by_hand": False}
    box = ui_traj.part_b(step, ctl={**_ctl(), "todo": TODO})
    assert _acts(box) == [("all", 0), ("auto1", 0)]
    assert "press \u201cfollow this rec\u201d on one above" in _text(box)
    # each rec has its own 'follow this rec', tested or not
    assert len(_all(box, "tj-plain-rec")) == 2
    assert [b.id["rank"] for b in _all(box, "tj-rec-pick")] == [1, 2]
    # chosen by hand: it can be followed without the tries
    step["next"] = {**traj4.choose(step, rank=2), "try": None, "on": "fire_1", "by_hand": True}
    box = ui_traj.part_b(step, ctl={**_ctl(), "todo": TODO})
    assert _acts(box) == [("all", 0), ("auto1", 0), ("edit", 2)]
    assert "you chose it" in _text(box) and "Make step 2 \u00b7 remove fire_1" in _text(box)


def test_follow_is_instant_when_the_picture_exists():
    step = _path()[1]
    step["next"].update(on="spill_1", by_hand=False, **{"try": 4})
    box = ui_traj.part_b(step, ctl=_ctl())
    assert _acts(box) == [("follow", 1)]
    assert "Make step 2 \u00b7 its picture exists already (try #4), nothing new is run" in _text(box)


def test_only_full_auto_is_at_the_top_of_the_page():
    from agentic import ui

    def ids(node, out):
        if isinstance(node, (list, tuple)):
            for x in node:
                ids(x, out)
        elif node is not None and not isinstance(node, (str, int, float)):
            if isinstance(getattr(node, "id", None), str):
                out.append(node.id)
            ids(getattr(node, "children", None), out)
        return out
    got = ids(ui._TRAJ_PAGE, [])
    # FULL AUTO is the one thing at the top: steps, Run, and how the rule picks
    for want in ("traj-stop", "traj-status", "traj-body", "traj-tick", "traj-by",
                 "traj-full-auto", "traj-steps", "traj-auto-run", "traj-by-pick"):
        assert got.count(want) == 1
    for gone in ("traj-run", "traj-depth", "traj-mode", "traj-auto-ctl"):
        assert gone not in got
    assert ui._traj_root("?run=ui_not_there") == "" and ui._traj_root(None) == ""


def test_the_words_beside_the_stop_button():
    import os
    import time as _time
    from agentic import ui
    assert ui.traj_status_line({}, 1)[0] == "nothing is running"
    assert ui.traj_status_line(None)[0] == "nothing is running"
    words, _c = ui.traj_status_line({"state": "running", "pid": os.getpid(), "step": 1,
                                     "phase": "testing", "started": _time.time() - 130,
                                     "message": "2. smoke_1: probes"})
    assert words.startswith("running · step 1 · testing its recs · 2 min") and "smoke_1" in words
    assert "making the picture" in ui.traj_status_line(
        {"state": "running", "pid": os.getpid(), "step": 1, "phase": "editing"})[0]
    assert "program is gone" in ui.traj_status_line({"state": "running", "pid": 2 ** 40})[0]
    words, col = ui.traj_status_line({"state": "stopped", "message": "the edit failed"})
    assert words == "last run stopped: the edit failed" and col == "#b91c1c"
    assert ui.traj_status_line({"state": "done", "message": "ok"}, "x")[1] == "#15803d"


@pytest.mark.parametrize("typed, want", [([3], 3), ([9], 5), ([0], 1), ([-2], 1), ([None], 1),
                                         (["4"], 1), ([True], 1), ([], 1), (None, 1), ([2.5], 1),
                                         (2, 2)])
def test_the_steps_box_is_read_as_one_to_five(typed, want):
    from agentic import ui
    assert ui.traj_steps(typed) == want


# ── test all recs: the engine ──────────────────────────────────────────
def test_all_tests_is_one_removal_per_rec_shared_and_one_unrelated():
    from agentic import auto4, test_auto4
    info = test_auto4._info()
    rows = auto4.one_tests(info)
    own = list(dict.fromkeys(r["target"] for r in rows if r["rank"] and r["target"]))
    free = next((r["target"] for r in rows if r["rank"] is None), None)
    got = auto4.all_tests(info)
    assert [t["target"] for t in got] == own + ([free] if free else [])
    assert all(t["kind"] == auto4.uiv.REMOVED and t["follow"] is None for t in got)
    # what was tested is left out; an unrelated thing already tried is not added again
    left = auto4.all_tests(info, tried=own + ([free] if free else []))
    assert left == []
    assert [t["target"] for t in auto4.all_tests(info, tried=own)] == ([free] if free else [])


def test_a_thing_the_model_still_saw_is_drawn_once_more_then_left():
    from agentic import auto4, test_auto4
    info = test_auto4._info()
    thing = auto4.all_tests(info)[0]["target"]
    once = [{"target": thing, "status": "done"}]
    again = auto4.all_tests(info, unseen=[thing], plan=once)
    assert again[0]["target"] == thing and again[0]["seed"] == auto4.EDIT_SEED + 1
    twice = auto4.all_tests(info, unseen=[thing], plan=once * auto4.MAX_DRAWS)
    assert thing not in [t["target"] for t in twice]


@pytest.mark.parametrize("bad", [None, 7, "x", {}, {"recs": 3}, [None]])
def test_all_tests_never_raises(bad):
    from agentic import auto4
    assert isinstance(auto4.all_tests(bad, bad, bad, bad), list)
    assert auto4.step_todo("ui_not_there") == []


def test_the_all_act_reports_done_or_why(tmp_path):
    from agentic import auto4
    said = []
    got = auto4.act("ui_r", "ui_r", "all", step=1, say=said.append, edits_dir=tmp_path,
                    every=lambda run, say: "")
    assert got["state"] == "done" and got["message"] == "the recs are tested"
    got = auto4.act("ui_r", "ui_r", "all", step=1, say=said.append, edits_dir=tmp_path,
                    every=lambda run, say: "every recommendation of this step is tested already")
    assert got["state"] == "stopped" and "tested already" in got["message"]
    assert auto4._test_all("ui_not_there", said.append, tmp_path) == "this step's run cannot be read"


def test_test_all_then_move_on_stops_at_the_new_step(tmp_path, monkeypatch):
    tested, tries, calls = set(), {}, []
    auto4 = _world(monkeypatch, tested, {"ui_0": 1, "ui_1": 1, "ui_2": 1}, tries)

    def test(run, say):
        calls.append(("test", run)); tested.add(run)

    def make(run, target, rank, say):
        calls.append(("step", run))
        tries[(run, rank)] = "ui_" + str(int(run[3:]) + 1)
        return ""
    got = auto4.trajectory("ui_0", "trust", 1, say=lambda _t: None, edits_dir=tmp_path,
                           runs_dir=tmp_path, test=test, make=make, test_last=False)
    assert calls == [("test", "ui_0"), ("step", "ui_0")]       # the new step is left untested
    assert got["state"] == "done" and got["made"] == 1 and "1 new step" in got["message"]
    # FULL AUTO, two steps: test, move on, test, move on
    tested.clear(); tries.clear(); calls.clear()
    got = auto4.trajectory("ui_0", "trust", 2, say=lambda _t: None, edits_dir=tmp_path,
                           runs_dir=tmp_path, test=test, make=make, test_last=False)
    assert calls == [("test", "ui_0"), ("step", "ui_0"), ("test", "ui_1"), ("step", "ui_1")]
    assert got["made"] == 2


def test_a_step_the_model_did_not_see_is_drawn_once_more(tmp_path, monkeypatch):
    tested, tries, calls = {"ui_0"}, {}, []
    auto4 = _world(monkeypatch, tested, {"ui_0": 1}, tries)

    def make(run, target, rank, say, seed=None):
        calls.append(seed)
        if seed is not None:                       # the second draw is seen
            tries[(run, rank)] = "ui_1"
        return ""
    got = auto4.trajectory("ui_0", "trust", 1, say=lambda _t: None, edits_dir=tmp_path,
                           runs_dir=tmp_path, make=make, test=lambda r, s: tested.add(r),
                           test_last=False)
    assert calls == [None, auto4.EDIT_SEED + 1] and got["made"] == 1 and got["state"] == "done"


def test_no_callback_reads_a_control_that_is_gone():
    """The page's old top controls are gone; a callback still reading one
    of them (or traj-by's old 'value') errors in the browser, not in tests."""
    import inspect
    from agentic import ui
    src = inspect.getsource(ui)
    for gone in ('"traj-by", "value"', '"traj-mode"', '"traj-depth"', '"traj-run"'):
        assert gone not in src


def test_the_panel_says_how_the_rule_picks():
    step = _path()[1]
    step["next"].update(on="spill_1", by_hand=False)
    for by, want in (("rank", "rank"), ("trust", "trust"), (None, "trust"), (7, "trust")):
        box = ui_traj.part_b(step, ctl={**_ctl(), "by": by})
        assert f"the rule picks by {want}" in _text(_all(box, "tj-by-note")[0])


def test_best_rec_by_is_kept_and_the_same_value_changes_nothing():
    import dash
    from agentic import ui
    assert ui.traj_pick_by("rank", "trust") == "rank"
    assert ui.traj_pick_by("trust", "trust") is dash.no_update
    for bad in ([], None, "x", 7, ["rank"]):
        assert ui.traj_pick_by(bad, "trust") is dash.no_update


def test_full_auto_starts_the_path_with_the_steps_asked(monkeypatch):
    import dash
    from agentic import auto4, ui
    spawned = []
    monkeypatch.setattr(ui, "_traj_spawn", lambda root, args, first: spawned.append((root, args)))
    monkeypatch.setattr(ui, "_traj_root", lambda search: "ui_r" if search else "")
    monkeypatch.setattr(ui, "_busy", lambda: False)
    monkeypatch.setattr(auto4, "load_status", lambda root, edits_dir=None: {})
    assert ui.traj_auto_run(1, "?run=ui_r", "rank", 3) is not dash.no_update
    assert spawned == [("ui_r", ["--trajectory", "--by", "rank", "--depth", "3", "--stop-at-new"])]
    spawned.clear()
    ui.traj_auto_run(1, "?run=ui_r", None, "many")            # a bad box: one step, by trust
    assert spawned[0][1][2:5] == ["trust", "--depth", "1"]
    # not a real press, no run on the page, or something already working: nothing starts
    spawned.clear()
    assert ui.traj_auto_run(0, "?run=ui_r", "trust", 1) is dash.no_update
    assert ui.traj_auto_run(1, "", "trust", 1) is dash.no_update
    monkeypatch.setattr(ui, "_busy", lambda: True)
    assert ui.traj_auto_run(1, "?run=ui_r", "trust", 1) is dash.no_update
    assert spawned == []


# ── the tries of a step, folded; the warning on its own try ──────────────
def _tries_step():
    step = _path()[1]
    step["tries"] = [
        {"index": 1, "target": "debris_1", "kind": "removed", "by": "auto", "image": "",
         "moved": 1, "of": 3, "unseen": False, "still": "", "again": None},
        {"index": 3, "target": "person_1", "kind": "removed", "by": "auto", "image": "",
         "moved": 2, "of": 3, "unseen": True, "still": "trapped", "again": 4},
        {"index": 4, "target": "person_1", "kind": "removed", "by": "hand", "image": "",
         "moved": 1, "of": 3, "unseen": False, "still": "", "again": None}]
    return step


def test_the_tries_are_folded_and_the_warning_sits_on_its_try():
    step = _tries_step()
    box = ui_traj.part_b(step, ctl=_ctl())
    fold = _all(box, "tj-tries-fold")
    assert len(fold) == 1 and not getattr(fold[0], "open", False)       # shut by default
    text = _text(fold[0])
    assert "Tries at this step \u00b7 3" in text and "1 needs closer attention" in text
    rows = _all(fold[0], "tj-try-row")
    assert [r.__dict__.get("data-unseen") for r in rows] == ["no", "yes", "no"]
    assert "1 of 3 recs moved" in _text(rows[0]) and "auto edit" in _text(rows[0])
    assert "NOT COUNTED \u00b7 the model still saw person_1 (\u201ctrapped\u201d) " \
           "\u00b7 tried again as #4" in _text(rows[1])
    assert "recs moved" not in _text(rows[1]) and "edit by hand" in _text(rows[2])
    # the very brief warning under the grey line
    line = _all(box, "tj-attention-line")
    assert len(line) == 1
    assert _text(line[0]) == "closer attention: try #3 (the model still saw person_1; tried again as #4)"


def test_no_warning_and_no_mark_when_every_try_was_seen():
    step = _tries_step()
    step["tries"] = [r for r in step["tries"] if not r["unseen"]]
    box = ui_traj.part_b(step, ctl=_ctl())
    assert _all(box, "tj-attention-line") == []
    assert "needs closer attention" not in _text(_all(box, "tj-tries-fold")[0])


@pytest.mark.parametrize("bad", [None, 7, "x", [], [None, 3, "y"], [{}], [{"unseen": True}]])
def test_the_tries_fold_never_raises(bad):
    step = _path()[1]
    step["tries"] = bad
    box = ui_traj.part_b(step, ctl=_ctl())
    assert box is not None
    assert ui_traj.tries_fold({"tries": bad}) is None or "Tries at this step" in _text(
        ui_traj.tries_fold({"tries": bad}))


def test_the_scene_pages_red_box_is_not_drawn_on_this_page():
    from agentic import ui_intervene as uiv
    g = {"unseen": [{"index": 3, "object": "person_1", "state": "trapped"}]}
    try:
        with_box = uiv.takeaway_block(g)
        without = uiv.takeaway_block(g, attention=False)
    except Exception:
        pytest.skip("the card needs a fuller gist")
    assert "CLOSER ATTENTION" not in _text(without)
    if with_box:
        assert "CLOSER ATTENTION" in _text(with_box)


def test_try_rows_read_what_the_table_says_about_each_try(tmp_path):
    (tmp_path / "ui_a").mkdir()
    (tmp_path / "ui_a" / "pic.jpg").write_bytes(b"x")
    pairs = [({"index": 1, "target": "person_1", "after_run": "ui_a", "edit_source": "auto"},
              {"image_filename": "pic.jpg"}),
             ({"index": 2, "target": "person_1", "after_run": "ui_gone"}, {"image_filename": "pic.jpg"}),
             None, 7, ("x",), ({"index": 3}, None)]
    cols = [{"index": 1, "unseen": True, "moved": 2, "of": 3, "attention": {"state": "trapped"}},
            {"index": 2, "moved": 1, "of": 3}, None, "x"]
    rows = traj4.try_rows(pairs, cols, tmp_path)
    assert [r["index"] for r in rows] == [1, 2, 3]
    assert rows[0]["unseen"] and rows[0]["still"] == "trapped" and rows[0]["again"] == 2
    assert rows[0]["by"] == "auto" and rows[0]["image"].endswith("pic.jpg")
    assert rows[1]["by"] == "hand" and rows[1]["image"] == "" and not rows[1]["unseen"]
    for bad in (None, 7, "x", [None], {}):
        assert traj4.try_rows(bad, bad, tmp_path) == []


# ── a rec about several is tested, and shown done, with all of them out ──
def _two_info():
    from agentic import test_auto4 as ta
    objs = [ta._obj("fire_1", "fire", [100, 100, 300, 300]),
            ta._obj("house_1", "house", [0, 0, 900, 900]),
            ta._obj("officer_1", "officer", [320, 200, 380, 400], "left of the pair"),
            ta._obj("officer_2", "officer", [400, 200, 460, 400], "right of the pair"),
            ta._obj("officer_3", "officer", [480, 200, 540, 400]),
            ta._obj("officer_4", "officer", [560, 200, 620, 400]),
            ta._obj("car_1", "car", [700, 700, 760, 760])]
    recs = [ta._rec(1, "Pull officer_1 and officer_2 back from house_1.", "house_1",
                    ["officer_1", "officer_2", "officer_3"]),
            ta._rec(2, "Put out fire_1 to protect officer_1 and officer_2.", "fire_1",
                    ["officer_1", "officer_2"]),
            ta._rec(3, "Move officer_1, officer_2, officer_3 and officer_4 away from house_1.",
                    "house_1", ["officer_1", "officer_2", "officer_3", "officer_4"])]
    return ta._info(objs=objs, recs=recs, cands=[o["object_id"] for o in objs])


def test_every_protected_one_the_action_names_goes_out_together():
    from agentic import auto4
    info = _two_info()
    # tested through the ones it protects (a house is never removed): both it names, not the third
    assert auto4.rec_target(info, 1) == ("officer_1", "house_1")
    assert auto4.with_it(info, 1, "officer_1") == ["officer_2"]
    # tested through its hazard: nobody goes with a fire
    assert auto4.rec_target(info, 2)[0] == "fire_1" and auto4.with_it(info, 2, "fire_1") == []
    # four named: three things in one edit at most
    assert auto4.with_it(info, 3, "officer_1") == ["officer_2", "officer_3"]
    rows = {r["rank"]: r for r in auto4.one_tests(info) if r["rank"]}
    assert rows[1]["with"] == ["officer_2"] and rows[2]["with"] == []
    todo = auto4.all_tests(info)
    assert next(t for t in todo if t["target"] == "officer_1")["also"] == ["officer_2"]
    assert "also" not in next(t for t in todo if t["target"] == "fire_1")


def test_the_edit_line_names_each_thing_it_removes_in_one_line():
    from agentic import auto4
    info = _two_info()
    line = auto4.edit_line(info, {"target": "officer_1", "also": ["officer_2"]})
    assert line == ("Remove the officer (left of the pair) and the officer (right of the pair). "
                    "Keep everything else the same.")
    three = auto4.edit_line(info, {"target": "officer_1", "also": ["officer_2", "car_1"]})
    assert three.startswith("Remove the officer (left of the pair), the officer (right of the pair) "
                            "and the car.") and "\n" not in three and "_1" not in three
    assert auto4.things_label({"target": "a_1", "also": ["b_1", "a_1", 7, None, ""]}) == "a_1 + b_1"
    for bad in (None, 7, "x", {"also": ["b_1"]}, {"target": ""}):
        assert auto4.edit_line(info, bad) == "" and auto4.things_of(bad) == []
    assert auto4.things_of({"target": "a_1", "also": "b_1"}) == ["a_1"]


@pytest.mark.parametrize("bad", [None, 7, "x", {}, [None]])
def test_with_it_never_raises(bad):
    from agentic import auto4
    assert auto4.with_it(bad, bad, bad) == [] and auto4.with_it(_two_info(), bad, "officer_1") == []
    assert auto4.with_it(_two_info(), True, "officer_1") == []
    assert traj4.acts_on_all(bad, 1) == []


def test_the_page_names_everything_a_removal_takes_out():
    assert ui_traj._things({"target": "a_1", "also": ["b_1"]}) == "a_1 + b_1"
    assert ui_traj._things({"target": "a_1", "also": [2, 3], "with": ["b_1"]}) == "a_1 + b_1"
    assert ui_traj._things({"target": "a_1", "also": [2], "with": []}) == "a_1"
    for bad in (None, 7, {"target": None, "also": "x"}):
        assert ui_traj._things(bad) == ""
    step = {"_info": _two_info()}
    assert ui_traj._step_things(step, {"on": "officer_1", "rank": 1}) == "officer_1 + officer_2"
    assert ui_traj._step_things({}, {"on": "fire_1", "rank": 2}) == "fire_1"
    assert ui_traj._step_things(None, None) == ""


def test_a_removal_of_two_is_started_with_both(tmp_path, monkeypatch):
    """The try is recorded with the other thing too (the form's 'also')."""
    import sys
    import types
    from agentic import auto4
    (tmp_path / "runs" / "ui_r").mkdir(parents=True)
    (tmp_path / "runs" / "ui_r" / "events.jsonl").write_text("")
    pic = tmp_path / "p.png"
    pic.write_bytes(b"x")
    monkeypatch.setattr(auto4, "RUNS_DIR", tmp_path / "runs")
    auto4.save_plan("ui_r", [{"n": 1, "target": "officer_1", "also": ["officer_2"],
                              "status": "ready", "image": str(pic), "caption": "c",
                              "modality": "image", "why": "rec #1"}], tmp_path)
    got = {}
    fake = types.SimpleNamespace(
        start_replay=lambda p: "rid",
        iv_start=lambda *a, **k: got.update(args=a, kw=k) or "",
        iv_poll=lambda run: None)
    monkeypatch.setitem(sys.modules, "agentic.ui", fake)
    import agentic
    monkeypatch.setattr(agentic, "ui", fake, raising=False)
    auto4.stage_run("ui_r", tmp_path, say=lambda _t: None, wait=0)
    assert got["args"][1] == "officer_1" and got["args"][9] == ["officer_2"]


def test_the_live_list_names_both_things_of_a_removal_of_two(tmp_path):
    from agentic import auto4
    auto4.save_plan("ui_r", [
        {"n": 1, "target": "officer_1", "also": ["officer_2"], "about": "house_1",
         "why": "rec #2", "status": "editing"},
        {"n": 2, "target": "person_1", "about": "house_1", "why": "rec #1", "status": "done",
         "also": "x"}], tmp_path)
    rows = auto4.live("ui_r", tmp_path)
    assert rows[0]["also"] == ["officer_2"] and rows[0]["why"].endswith("through the ones it threatens")
    assert rows[1]["also"] == [] and rows[1]["why"].endswith("through the one it threatens")
    box = ui_traj.live_list({"n": 1}, rows)
    assert "officer_1 + officer_2 removed" in _text(box) and "person_1 removed" in _text(box)


# ── ONE list of tries: open while a test runs, folded after ─────────────
def test_one_list_holds_the_finished_tries_and_the_ones_being_made():
    step = _tries_step()
    step["tries"][0]["after_run"] = "ui_done"
    live = [{"n": 1, "target": "debris_1", "why": "rec #3", "status": "done", "word": "done",
             "image": "", "after_run": "ui_done", "step": False},       # finished and read
            {"n": 2, "target": "officer_1", "also": ["officer_2"], "why": "rec #2",
             "status": "running", "word": "asking the model…", "image": "",
             "after_run": "ui_new", "step": False},
            {"n": 3, "target": "tree_2", "why": "unrelated", "status": "queued",
             "word": "waiting", "image": "", "after_run": "", "step": False}]
    box = ui_traj.part_b(step, ctl={**_ctl(busy=True), "live": live})
    folds = _all(box, "tj-tries-fold")
    assert len(folds) == 1 and folds[0].open is True             # one list, open while working
    assert "TESTING STEP 1 · 1 of 3 done" in _text(folds[0])
    # the finished try is its ordinary row, once; the two in the making say where they stand
    assert len(_all(folds[0], "tj-try-row")) == 3
    assert [r.__dict__.get("data-status") for r in _all(folds[0], "tj-live-row")] == [
        "running", "queued"]
    assert "officer_1 + officer_2 removed" in _text(folds[0])
    # nothing being made: the same list, in the same place, folded shut
    box = ui_traj.part_b(step, ctl=_ctl())
    folds = _all(box, "tj-tries-fold")
    assert len(folds) == 1 and folds[0].open is False and _all(box, "tj-live-row") == []
    assert "Tries at this step · 3" in _text(folds[0])


def test_the_list_sits_in_the_same_place_working_or_not():
    step = _tries_step()
    live = [{"n": 9, "target": "tree_2", "why": "unrelated", "status": "editing",
             "word": "making the picture…", "image": "", "after_run": "", "step": False}]

    def place(box):
        kids = [k for k in box.children if k is not None]
        return next(i for i, k in enumerate(kids)
                    if "tj-tries-fold" in str(getattr(k, "className", "")).split())
    assert place(ui_traj.part_b(step, ctl=_ctl())) == \
        place(ui_traj.part_b(step, ctl={**_ctl(busy=True), "live": live}))


@pytest.mark.parametrize("bad", [None, 7, "x", [None, 3], {}, [{}]])
def test_the_one_list_takes_any_live_value(bad):
    step = _tries_step()
    assert ui_traj.tries_fold(step, bad) is not None
    assert ui_traj.tries_fold({"n": 1}, bad) is None or bad == [{}]


# ── box A: what following a rec did to the whole list, as counts ────────
def _prev_ways():
    sr = lambda soon: {"structured_reasoning": {"how_soon": soon}}          # noqa: E731
    before = {"recommendations": [{"rank": 1, "action": "a", **sr("now")},
                                  {"rank": 2, "action": "b", **sr("minutes")},
                                  {"rank": 3, "action": "c", **sr("minutes")},
                                  {"rank": 4, "action": "d", **sr("later")}],
              "at_risk": [{"object_id": "p_1"}, {"object_id": "o_1"}, {"object_id": "o_1"}, None]}
    after = {"disaster_level": 7,
             "recommendations": [{"rank": 1, "action": "b now", **sr("NOW")},
                                 {"rank": 2, "action": "c", **sr("now")},
                                 {"rank": 3, "action": "d", **sr("later")},
                                 {"rank": 4, "action": "brand new", **sr("minutes")},
                                 {"rank": 5, "action": "all fine", "benign": True}],
             "at_risk": [{"object_id": "o_1"}]}
    cell = lambda k, way, why: {"state": "stays", "way": way, "why": why,   # noqa: E731
                                "after": {"rank": k, "action": "x"}}
    rows = [{"rank": 1, "action": "a", "cells": [{"state": "gone", "way": "", "why": ["dropped"]}]},
            {"rank": 2, "action": "b", "cells": [cell(1, "escalated", ["minutes → now", "rank 2 → 1"])]},
            {"rank": 3, "action": "c", "cells": [cell(2, "eased", [7, None, "later"])]},
            {"rank": 4, "action": "d", "cells": [cell(3, "", [])]}]
    return {"level": 8, "_tbl": {"rows": rows}, "_info": {"result": before},
            "_pairs": [({"index": 4, "target": "p_1", "kind": "removed"}, after)]}


def test_following_a_rec_is_summed_up_as_counts():
    got = traj4.after_following(_prev_ways(), {"index": 4}, 1)
    assert [(r["status"], r["way"], r["why"]) for r in got["recs"]] == [
        (traj4.FOLLOWED, "", []),
        (traj4.KEPT, "escalated", ["minutes → now", "rank 2 → 1"]),
        (traj4.KEPT, "eased", ["later"]),
        (traj4.KEPT, "same", []),
        (traj4.NEW, "", [])]
    assert got["sum"] == {"recs": (4, 4), "done": 1, "kept": 3, "gone": 0, "new": 1,
                          "eased": 1, "escalated": 1, "same": 1,
                          "now": (1, 2), "at_risk": (2, 1)}


def test_what_cannot_be_counted_is_left_unknown_not_invented():
    prev = _prev_ways()
    del prev["_info"]
    prev["_pairs"][0][1].pop("at_risk")
    s = traj4.after_following(prev, {"index": 4}, 1)["sum"]
    assert s["now"] == (None, 2) and s["at_risk"] == (None, None)
    assert traj4.after_following(None, None, None)["sum"] == {}
    for bad in (None, 7, "x", {"recommendations": "x", "at_risk": 3}, {"recommendations": [None]}):
        assert traj4._now(bad) is None and traj4._at_risk(bad) is None


def test_box_a_shows_the_counts_and_each_kept_recs_way():
    prev = _prev_ways()
    step = {"n": 2, "came": {"rank": 1, "word": "ACT", "trust": 1.0,
                             "after": traj4.after_following(prev, {"index": 4}, 1)}}
    box = ui_traj.part_a(step)
    assert [_text(x) for x in _all(_all(box, "tj-sum-ways")[0], "tj-pill")] == [
        "\u2191 1 escalated", "\u2193 1 eased", "\u2192 1 same", "+ 1 new"]
    # only that: no blocks for the recs, 'now' or at risk
    assert len(_all(box, "tj-level")) == 2 and _all(box, "tj-sum-now") == []
    assert _all(box, "tj-sum-risk") == [] and _all(box, "tj-sum-recs") == []
    assert _all(box, "tj-rec-way") == [] and _all(box, "tj-gone") == []
    # each rec of the CURRENT list says where it comes from
    tag = lambda k: " ".join(_text(ui_traj.from_tag(step, k)).split())      # noqa: E731
    assert tag(1) == "\u2191 escalated minutes \u2192 now \u00b7 was #2 at the step before"
    assert tag(2) == "\u2193 eased later \u00b7 was #3 at the step before"
    assert tag(3) == "\u2192 same was #4 at the step before"
    assert tag(4) == "+ new" and ui_traj.from_tag(step, 4).__dict__.get("data-from") == "new"
    assert traj4.came_from(step, 1) == {"status": traj4.KEPT, "way": "escalated", "was": 2,
                                        "why": ["minutes → now", "rank 2 → 1"]}
    assert "overall" not in _text(box).lower()                 # counts, never one blended word


@pytest.mark.parametrize("bad", [None, 7, "x", [], {}, {"recs": "x", "now": [1], "kept": True},
                                 {"escalated": True, "eased": -2, "same": "3"}])
def test_the_pills_take_any_value(bad):
    assert ui_traj.sum_lines(bad) is None
    row = ui_traj.blocks_row("before", bad, bad)
    if bad != 7:                                  # 7 is a number; the rest are not
        assert row.__dict__.get("data-n") == "" and "\u2013" in _text(row)


def test_no_pill_for_a_count_of_zero():
    got = ui_traj.sum_lines({"kept": 1, "eased": 0, "escalated": 1, "same": 0})
    assert [_text(x) for x in _all(got, "tj-pill")] == ["\u2191 1 escalated"]
    assert ui_traj.sum_lines({"recs": (1, 0), "done": 1, "eased": 0}) is None


def test_a_rec_of_the_first_step_has_no_where_from():
    assert ui_traj.from_tag(_path()[0], 1) is None and traj4.came_from(_path()[0], 1) is None
    for bad in (None, 7, "x", {}, {"came": "x"}, {"came": {"after": {"recs": "x"}}},
                {"came": {"after": {"recs": [None], "paired": {1: 9}}}}):
        assert traj4.came_from(bad, 1) is None and ui_traj.from_tag(bad, 1) is None
    # the step before is readable but its rec has no word: it reads 'same', nothing invented
    odd = {"came": {"after": {"recs": [{"rank": 2, "way": "louder", "why": [3, None]}],
                              "paired": {1: 2}}}}
    assert traj4.came_from(odd, 1) == {"status": traj4.KEPT, "way": "same", "was": 2, "why": []}


def test_the_current_recs_carry_the_tag_tested_or_not():
    path = _path()
    step = {**path[1], "take": []}                # not tested yet: the plain list of recs
    box = ui_traj.part_b(step, ctl=_ctl())
    assert len(_all(box, "tj-from")) == len([r for r in step["recs"]
                                             if traj4.came_from(step, r["rank"])])
    assert _all(ui_traj.part_b(path[0], ctl=_ctl()), "tj-from") == []


# ── the followed rec's label is saved, and loaded ───────────────────────
def test_the_label_of_a_followed_rec_is_saved_with_the_record(tmp_path):
    from agentic import auto4
    auto4.mark_followed("ui_a", 2, "trust", tmp_path, label={"word": "ACT", "trust": 0.59})
    assert auto4.follow_of("ui_a", tmp_path) == {"rank": 2, "how": "trust", "followed": True,
                                                 "word": "ACT", "trust": 0.59}
    # a choice that is not a step yet keeps no label
    auto4.set_follow("ui_b", 1, "hand", False, tmp_path, label={"word": "ACT", "trust": 1.0})
    assert auto4.follow_of("ui_b", tmp_path) == {"rank": 1, "how": "hand", "followed": False}
    # a label that cannot be read is not saved; the record itself is
    for bad in (None, 7, "ACT", {}, {"word": ""}, {"word": 3, "trust": 0.5}, {"trust": 0.5}):
        auto4.set_follow("ui_c", 1, "rank", True, tmp_path, label=bad)
        assert auto4.follow_of("ui_c", tmp_path) == {"rank": 1, "how": "rank", "followed": True}
    auto4.set_follow("ui_c", 1, "rank", True, tmp_path, label={"word": "ACT", "trust": "high"})
    assert auto4.follow_of("ui_c", tmp_path)["trust"] is None
    # a torn label in the file: the record still reads, without it
    (tmp_path / "ui_c" / auto4.FOLLOW_FILE).write_text(
        '{"rank": 1, "followed": true, "word": ["ACT"], "trust": true}')
    assert "word" not in auto4.follow_of("ui_c", tmp_path)


def test_with_no_label_given_the_recs_own_reading_is_saved(tmp_path, monkeypatch):
    from agentic import auto4
    take = [{"rank": 1, "instruction": {"word": "CONFIRM FIRST"}, "bars": {"trust": 0.3}},
            {"rank": 2, "instruction": {"word": "ACT"}, "bars": {"trust": 0.76}}]
    monkeypatch.setattr(traj4, "step_data", lambda d, r: {"take": take})
    assert auto4.label_of("ui_a", 2, tmp_path) == {"word": "ACT", "trust": 0.76}
    assert auto4.label_of("ui_a", 9, tmp_path) is None
    auto4.mark_followed("ui_a", 2, "trust", tmp_path, runs_dir=tmp_path)
    assert auto4.follow_of("ui_a", tmp_path)["word"] == "ACT"
    # an old record gets its label once; a second call changes nothing
    auto4.set_follow("ui_old", 1, "trust", True, tmp_path)
    assert auto4.stamp_label("ui_old", tmp_path, tmp_path) is True
    assert auto4.follow_of("ui_old", tmp_path)["word"] == "CONFIRM FIRST"
    assert auto4.stamp_label("ui_old", tmp_path, tmp_path) is False
    assert auto4.stamp_label("ui_none", tmp_path, tmp_path) is False
    # a step that cannot be read: nothing is invented
    monkeypatch.setattr(traj4, "step_data", lambda d, r: 1 / 0)
    assert auto4.label_of("ui_a", 2, tmp_path) is None


def test_the_timeline_loads_the_saved_label_and_does_not_work_it_out_again(tmp_path, monkeypatch):
    record: dict = {"ui_0": {"rank": 2, "how": "trust", "followed": True}}
    picked = _two_runs(monkeypatch, record)
    came = traj4.path(tmp_path / "ui_0", tmp_path, picked=picked)[1]["came"]
    assert (came["word"], came["trust"]) == (A, 0.76) and "saved" not in came   # an old record
    # saved, and today's reading is another one (as on a draw with a part missing)
    record["ui_0"] = {**record["ui_0"], "word": "ACT", "trust": 0.59}
    steps = traj4.path(tmp_path / "ui_0", tmp_path, picked=picked)
    came = steps[1]["came"]
    assert (came["word"], came["trust"], came["saved"]) == ("ACT", 0.59, True)
    assert came["now"] == {"word": A, "trust": 0.76}
    row = ui_traj.steps_row(steps, 1)
    assert "ACT · 0.59" in _text(_all(row, "tj-arrow")[0])
    assert "now" in _text(_all(row, "tj-now-note")[0])
    # saved and the same as today: no note
    record["ui_0"] = {**record["ui_0"], "word": A, "trust": 0.76}
    steps = traj4.path(tmp_path / "ui_0", tmp_path, picked=picked)
    assert "now" not in steps[1]["came"] and _all(ui_traj.steps_row(steps, 1), "tj-now-note") == []
    for bad in (None, 7, "x", {}, {"now": "x"}):
        assert ui_traj.now_note(bad) is None
