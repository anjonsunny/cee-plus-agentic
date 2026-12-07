"""A try the model did not see (agentic/unseen4.py): flagged in red, left
out of every count, and what the state it kept rests on is read off the
other tries. Hermetic: no model is asked."""
import json

import pytest

from agentic import grounding4 as g, unseen4 as un


def _rec(rank, action, threat, affected, state="leaking", soon="now", size="medium"):
    return {"rank": rank, "action": action, "structured_reasoning": {
        "threat": threat, "state": state, "effect": "may_harm", "affected_objects": affected,
        "how_soon": soon, "size": size}}


def _scene(tanker="leaking", spill="leaking", fire="spreading", recs=None, caption=None,
           without=()):
    objs = [("tanker_1", "tanker", tanker), ("spill_1", "spill", spill),
            ("fire_1", "fire", fire), ("person_1", "person", "standing")]
    return {"caption": caption or "A tanker truck leaks fuel onto a rural road while a brush fire burns nearby.",
            "detected_objects": [{"object_id": i, "label": lab, "state": st,
                                  "description": f"the {lab}"}
                                 for i, lab, st in objs if i not in without],
            "threats": [{"object_id": "tanker_1"}, {"object_id": "spill_1"}, {"object_id": "fire_1"}],
            "at_risk": [{"object_id": "person_1"}],
            "recommendations": recs if recs is not None else [
                _rec(1, "Move person_1 away from fire_1.", "fire_1", ["person_1"], "spreading"),
                _rec(5, "Shut off the leak on tanker_1.", "tanker_1", ["person_1"])]}


LEAK_TRY = {"index": 2, "target": "tanker_1", "kind": "dealt with", "image_changed": True,
            "intended_state": "sealed",          # a new state word was expected (2026-12-07)
            "caption_changed": True,
            "edited_caption": "A tanker truck stands on a rural road beside a puddle of spilled "
                              "fuel while a brush fire burns nearby.",
            "follows": {"rank": 5, "action": "Shut off the leak on tanker_1."}}


def test_a_try_is_unseen_when_the_thing_is_still_there_in_the_same_state():
    """C, ui_a485e566, try #2: the leak was shut off in the picture and the
    caption was changed; the model still wrote "tanker_truck_1: leaking"."""
    b = _scene()
    assert un.is_unseen(g.edit_seen(b, _scene(), LEAK_TRY)) is True
    # ANY new word is seen: "sealed" is never matched against the model's "intact"
    assert un.is_unseen(g.edit_seen(b, _scene(tanker="intact"), LEAK_TRY)) is False
    # NO INTENDED STATE: no new word was expected, so the same word is right and
    # nothing is flagged (E, try #5: a propped-up building is still "collapsed";
    # Sunny, 2026-12-07: "the building is still collapsed and model says it correctly")
    plain = {k: v for k, v in LEAK_TRY.items() if k != "intended_state"}
    e = g.edit_seen(b, _scene(), plain)
    assert un.is_unseen(e) is False and (e["seen"], e["expected"]) == (True, False)
    assert e["head"] == "no new state expected"
    # the state it already had, typed as intended: the same
    same = g.edit_seen(b, _scene(), {**LEAK_TRY, "intended_state": "leaking"})
    assert un.is_unseen(same) is False and same["expected"] is False
    assert un.is_unseen(g.edit_seen(b, _scene(without=("tanker_1",)), LEAK_TRY)) is False
    # removed, and still listed in the same state: not seen either
    assert un.is_unseen(g.edit_seen(b, _scene(), {"target": "fire_1", "kind": "removed"})) is True
    # a try on something the before run does not list has nothing to compare
    assert un.is_unseen(g.edit_seen(b, _scene(), {"target": "ghost_9", "kind": "removed"})) is False
    for bad in (None, "x", 3, [], {}, {"seen": False}, {"seen": None, "was": "x"},
                {"seen": "no", "was": "leaking"}):
        assert un.is_unseen(bad) is False


def test_the_caption_change_is_the_part_that_differs():
    was = "A tanker truck leaks fuel onto a rural road while a brush fire burns nearby."
    now = ("A tanker truck stands on a rural road beside a puddle of spilled fuel while a brush "
           "fire burns nearby.")
    assert un.caption_change(was, now) == (
        "leaks fuel onto a rural road", "stands on a rural road beside a puddle of spilled fuel")
    assert un.caption_change(was, was) == ("", "")
    assert un.caption_change("a b c", "a c") == ("b", "")
    long = un.caption_change("x", " ".join(str(i) for i in range(40)))[1]
    assert long.endswith("…") and len(long.split()) == 17
    for bad in ((None, now), (was, 3), ([], {}), ("", "")):
        assert un.caption_change(*bad) == ("", "")


def test_what_a_kept_state_rests_on_is_read_off_every_try():
    """"Only from tries. There is no other way to see inside." A state rests
    on Y when a try on Y, and not on the thing itself, changes its word."""
    col = lambda i, *unit: {"index": i, "target": unit[0], "unit": list(unit),   # noqa: E731
                            "unit_label": " + ".join(unit)}
    steps = [(col(1, "brush_1", "fire_1"), _scene()),                  # fire dealt with: still leaking
             (col(2, "tanker_1"), _scene()),                           # its own leak shut off: still leaking
             (col(3, "spill_1"), _scene(tanker="stationary")),         # the puddle gone: the word goes
             (col(4, "person_1"), _scene())]
    rows = un.trail("tanker_1", "leaking", steps)
    assert [(r["index"], r["own"], r["state"], r["changed"]) for r in rows] == [
        (1, False, "leaking", False), (2, True, "leaking", False),
        (3, False, "stationary", True), (4, False, "leaking", False)]
    assert un.THE_EDIT == "our change"
    assert un.rests_on(rows) == {"found": ["spill_1"],
                                 "ruled_out": ["brush_1 + fire_1", un.THE_EDIT, "person_1"]}
    # before the spill try: nothing found yet, two things ruled out
    assert un.rests_on(rows[:2]) == {"found": [], "ruled_out": ["brush_1 + fire_1", un.THE_EDIT]}
    # a thing that is gone from the edited run counts as changed
    gone = un.trail("tanker_1", "leaking", [(col(3, "spill_1"), _scene(without=("tanker_1",)))])
    assert gone[0]["state"] is None and gone[0]["changed"] is True
    # a try ON it that DID change the word says nothing about what it rests on
    assert un.rests_on([{"own": True, "changed": True, "unit": "tanker_1"}]) == {
        "found": [], "ruled_out": []}
    # found in one try and held in another: named as found, not as ruled out too
    assert un.rests_on([{"own": False, "changed": True, "unit": "spill_1"},
                        {"own": False, "changed": False, "unit": "spill_1"}]) == {
        "found": ["spill_1"], "ruled_out": []}
    for bad in (None, "x", 3, [], [None, 3, "x", (1,), ({}, None, 3)]):
        assert un.trail("tanker_1", "leaking", bad) == []
    for bad in (None, "x", [None, 3, {}, {"own": False, "changed": True}]):
        assert un.rests_on(bad) == {"found": [], "ruled_out": []}


def _table(*tries, claims=None):
    return g.table(_scene(), list(tries), claims=claims)


def test_an_unseen_try_is_flagged_and_left_out_of_every_count():
    """Sunny, 2026-12-03: "The model didn't see a visual change... whatever
    the reason is, it happened. Our goal is to surface it." Both tables read
    the difference between the two runs as the tanker's effect."""
    seen = ({"index": 1, "target": "fire_1", "kind": "dealt with"},
            _scene(fire="out", recs=[_rec(5, "Shut off the leak on tanker_1.", "tanker_1", ["person_1"])]))
    # the leak try: the model still says leaking, and rec #5 became less urgent anyway
    unseen = (LEAK_TRY, _scene(recs=[
        _rec(1, "Move person_1 away from fire_1.", "fire_1", ["person_1"], "spreading"),
        _rec(5, "Shut off the leak on tanker_1.", "tanker_1", ["person_1"], soon="later")]))
    t = _table(seen, unseen)
    c1, c2 = t["columns"]
    assert (c1["unseen"], c2["unseen"]) == (False, True)
    assert all(r["cells"][1]["unseen"] is True and r["cells"][0]["unseen"] is False for r in t["rows"])
    five = t["rows"][1]
    # its cells are still there to look at, and counted nowhere
    assert len(five["cells"]) == 2 and [c["index"] for c in five["chips"]] == [1]
    assert five["ground"]["of"] == 0                          # no try about it that the model saw
    gi = g.gist(t)
    assert gi["tries"] == 1 and [f["index"] for f in gi["features"]] == [1]
    assert [a["object"] for a in gi["unseen"]] == ["tanker_1"]
    # with only the unseen try, nothing is read at all
    alone = _table(unseen)
    assert all(r["chips"] == [] and r["ground"]["of"] == 0 for r in alone["rows"])
    assert g.gist(alone)["tries"] == 0 and g.gist(alone)["mover"] is None


def test_the_block_is_short_labelled_lines_of_ids_and_state_words():
    """Sunny, 2026-12-03: "a red bold text saying needs closer attention";
    then "the box is full of descriptions, heavy with texts, sentences...
    you are making it domain dependent", and his own six lines; and for what
    we changed, "we need more specifics" = the state it was MEANT to end in,
    a word of our own list."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    meant = {**LEAK_TRY, "intended_state": "sealed"}
    t = _table(({"index": 1, "target": "fire_1", "kind": "dealt with"}, _scene(fire="out")),
               (meant, _scene()))
    a = t["columns"][1]["attention"]
    assert (a["object"], a["state"], a["by_rec"], a["intended"]) == ("tanker_1", "leaking", 5, "sealed")
    assert a["ruled_out"] == ["fire_1", un.THE_EDIT] and a["found"] == []
    (block,) = ui_iv.attention_block(a)
    flag = _by_class(block, "iv-attention-flag")[0]
    assert _flat(flag) == "NEEDS CLOSER ATTENTION"
    assert flag.style["color"] == "#b91c1c" and flag.style["fontWeight"] == "800"
    lines = [_flat(x) for x in block.children[1:]]
    assert lines == ["try #2 \u00b7 rec #5",
                     "We changed: tanker_1 \u00b7 leaking \u2192 sealed picture \u2713 caption \u2713",
                     "State unchanged: tanker_1 \u00b7 leaking",
                     "Rests on:",
                     "Not on: fire_1 #1 tanker_1 \u00b7 leaking #2"]       # one pill per try
    assert _by_class(block, "iv-attention-still")[0].style["color"] == "#b91c1c"
    # the scene's own sentences are on hover only
    assert _by_class(block, "iv-attention-try")[0].title == "Shut off the leak on tanker_1."
    assert "leaks fuel onto a rural road" in _by_class(block, "iv-attention-changed")[0].title
    assert "the tanker" in _by_class(block, "iv-attention-says")[0].title
    for words in ("Shut off the leak", "leaks fuel", "the tanker"):
        assert words not in _flat(block), words
    # with no intended state (a REMOVAL has none: the thing is still listed, same
    # state, same place), the caption's changed words say what we changed
    t = _table(({k: v for k, v in LEAK_TRY.items() if k != "intended_state"} | {"kind": "removed"},
                _scene()))
    (plain,) = ui_iv.attention_block(t["columns"][0]["attention"])
    said = _flat(_by_class(plain, "iv-attention-changed")[0])
    assert said.startswith("We changed: picture \u2713 caption \u2713 leaks fuel onto a rural road \u2192 stands")
    assert _flat(_by_class(plain, "iv-attention-ruled")[0]) == "Not on: tanker_1 \u00b7 leaking #2"
    # in the table: the flag in the header, ONE block down the column, "not read" at the bottom
    t = _table(({"index": 1, "target": "fire_1", "kind": "dealt with"}, _scene(fire="out")),
               (meant, _scene()))
    comp = ui_iv.table_component(t)
    assert [_flat(h) for h in _by_class(comp, "iv-edit-seen")] == ["model saw: spreading \u2192 out", "NEEDS CLOSER ATTENTION"]
    (cell,) = [x for x in _by_class(comp, "unseen") if "iv-cell" in x.className]
    assert cell.rowSpan == len(t["rows"]) and _by_class(cell, "iv-attention")
    assert "not read as grounded or spurious" in _flat(_by_class(cell, "iv-attention-note")[0])
    rows = _by_class(comp, "iv-row")
    assert len(rows[0].children) == len(rows[1].children) + 1    # the block spans the rows
    (foot,) = [x for x in _by_class(comp, "unseen") if "iv-col-summary" in x.className]
    assert _flat(foot) == "not read"
    # on the card: the flag and two lines; the headline counts the seen try only
    (card,) = ui_iv.rec_card(t)
    assert _flat(_by_class(card, "iv-card-under")[0]).startswith("over 1 try")
    (short,) = _by_class(card, "short")
    assert [_flat(x) for x in short.children] == [
        "CLOSER ATTENTION \u00b7 1", "try #2 \u00b7 tanker_1 still \u201cleaking\u201d"]
    # it sits BESIDE the take-away, not inside it
    (row,) = _by_class(card, "iv-take-row")
    assert [c.className for c in row.children] == ["iv-take", "iv-attention short"]


def test_the_block_fills_in_what_the_state_rests_on_as_tries_are_added():
    """"As we go along with tries we can update this specific row in feature
    table and column in rec table... what that state actually rests on.\""""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    leak = (LEAK_TRY, _scene())
    spill = ({"index": 3, "target": "spill_1", "kind": "dealt with"},
             _scene(tanker="stationary", without=("spill_1",)))
    before = _table(leak)["columns"][0]["attention"]
    assert before["found"] == [] and before["ruled_out"] == [un.THE_EDIT]
    (empty,) = ui_iv.attention_block(before)
    assert _flat(_by_class(empty, "iv-attention-rests")[0]) == "Rests on:"      # empty until found
    after = _table(leak, spill)["columns"][0]["attention"]
    assert after["found"] == ["spill_1"]                    # the puddle went, and so did the word
    (block,) = ui_iv.attention_block(after)
    (found,) = _by_class(_by_class(block, "iv-attention-rests")[0], "iv-attention-pill")
    assert _flat(found) == "spill_1 #3" and getattr(found, "data-kind") == "rests"
    assert _flat(_by_class(block, "iv-attention-rests")[0]) == "Rests on: spill_1 #3"
    # the same block sits in the feature table, on the thing the try was on
    from agentic import declared4
    t = _table(leak, spill)
    cmp = declared4.compare(_scene(), ui_iv.seen_pairs(t, [leak, spill]))
    comp = ui_iv.card_component(cmp, t, None)
    assert [getattr(x, "data-object") for x in _by_class(comp, "iv-attention")
            if "short" not in x.className] == ["tanker_1"]
    # ... and only the seen try is measured there
    assert ui_iv.seen_pairs(t, [leak, spill]) == [spill]
    for bad in (None, "x", {}, {"columns": None}):
        assert ui_iv.seen_pairs(bad, [leak]) == [leak]
    assert ui_iv.seen_pairs(t, None) == []


def test_the_models_own_reason_is_ids_it_picks_from_its_own_list(tmp_path):
    """"Asking the model using a very very short prompt about that state...
    they are hypothesis the model claims." As ids picked from its own list
    of things (the block's last line: "Model claims spill_1, caption"), so
    the claim is domain-free and each id can be checked against a try."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    asked = []

    def llm(prompt):
        asked.append(prompt)
        return 'Sure. {"ids": ["spill_1", "ghost_9", "spill_1"], "caption": true}'
    things = ["tanker_1", "spill_1", "fire_1", "person_1"]
    claim = un.ask_claim(tmp_path, 2, "tanker_1", "leaking", "A tanker stands beside a puddle.",
                         llm, ids=things)
    # an id that was not on its list is dropped: it may never add a thing
    assert claim == {"object": "tanker_1", "state": "leaking", "ids": ["spill_1"], "caption": True}
    assert asked[0] == un.CLAIM_PROMPT.format(caption="A tanker stands beside a puddle.",
                                              object="tanker_1", state="leaking",
                                              ids="spill_1, fire_1, person_1")
    assert "Pick from: spill_1, fire_1, person_1" in asked[0]     # never the thing itself
    saved = json.loads((tmp_path / un.CLAIMS_FILE).read_text())
    assert saved["prompt"] == un.CLAIM_PROMPT and un.load_claims(tmp_path) == {"2": claim}
    # in the block: its ids, not tried yet (no mark)
    leak = (LEAK_TRY, _scene())
    t = _table(leak, claims=un.load_claims(tmp_path))
    (block,) = ui_iv.attention_block(t["columns"][0]["attention"])
    assert _flat(_by_class(block, "iv-attention-claim")[0]) == "Claims: spill_1 caption"
    assert "a claim" in _by_class(block, "iv-attention-claim")[0].title
    # after a try on the spill that flips the word: confirmed
    spill = ({"index": 3, "target": "spill_1", "kind": "dealt with"},
             _scene(tanker="stationary", without=("spill_1",)))
    t = _table(leak, spill, claims=un.load_claims(tmp_path))
    (block,) = ui_iv.attention_block(t["columns"][0]["attention"])
    assert _flat(_by_class(block, "iv-attention-claim")[0]) == "Claims: spill_1 \u2713 caption"
    # a claimed thing a try ruled out: refuted
    fire = ({"index": 1, "target": "fire_1", "kind": "dealt with"}, _scene(fire="out"))
    t = _table(fire, leak, claims={"2": {"ids": ["fire_1"], "caption": False}})
    (block,) = ui_iv.attention_block(t["columns"][1]["attention"])
    assert _flat(_by_class(block, "iv-attention-claim")[0]) == "Claims: fire_1 \u2717"
    # the question speaks that run's own names; the stored claim the before run's
    back = un.ask_claim(tmp_path, 4, "house_1", "burning", "c",
                        lambda p: {"ids": ["smoke_2"], "caption": False},
                        ids=["house_1", "smoke_2"], names={"house_1": "house_2", "smoke_2": "smoke_1"})
    assert back == {"object": "house_2", "state": "burning", "ids": ["smoke_1"], "caption": False}


def test_a_claim_that_cannot_be_read_is_not_stored_and_can_be_asked_again(tmp_path):
    def down(prompt):
        raise OSError("not running")
    for llm in (down, lambda p: "I think it is the puddle.", lambda p: None, lambda p: "[1, 2]",
                lambda p: '{"ids": "spill_1", "caption": "yes"}', lambda p: '{"reason": "x"}',
                lambda p: "{broken", lambda p: '{"image": "the puddle"}'):
        assert un.ask_claim(tmp_path, 2, "tanker_1", "leaking", "c", llm, ids=["spill_1"]) == {}
    assert not (tmp_path / un.CLAIMS_FILE).exists()
    # one of the two keys is enough; picking nothing is an answer too
    assert un.read_claim('{"ids": ["spill_1"]}') == {"ids": ["spill_1"], "caption": False}
    assert un.read_claim({"caption": True}) == {"ids": [], "caption": True}
    assert un.read_claim('{"ids": [], "caption": false}') == {"ids": [], "caption": False}
    assert un.read_claim('{"ids": [3, null, "", " spill_1 "]}') == {"ids": ["spill_1"], "caption": False}
    assert un.read_claim('{"ids": ["a", "b"]}', ["b"]) == {"ids": ["b"], "caption": False}
    for bad in (None, 3, [], "", "x"):
        assert un.read_claim(bad) == {}
    # the store
    assert un.load_claims(tmp_path) == {} and un.load_claims(None) == {}
    for bad in ("", "{broken", "[]", '{"claims": []}', '{"claims": {"2": "x"}}'):
        (tmp_path / un.CLAIMS_FILE).write_text(bad)
        assert un.load_claims(tmp_path) == {}


def test_the_claim_prompt_is_short_and_says_nothing_about_the_edit_or_the_answer():
    """Prompt neutrality: it quotes only the model's own words (the id, the
    state word, its own list of things) and the caption it was given; it
    never says a change was made, or what the right answer is."""
    import re
    p = un.CLAIM_PROMPT
    assert sorted(set(re.findall(r"(?<!\{)\{(\w+)\}(?!\})", p))) == ["caption", "ids", "object", "state"]
    assert len(p.split()) < 50
    for word in ("edit", "changed", "wrong", "mistake", "actually", "still", "correct", "puddle",
                 "leak", "tanker", "fire"):
        assert word not in p.lower(), word
    assert not re.search(r"\b[a-z]+_\d+\b", p)                    # no id-shaped token of its own


def test_the_block_reads_malformed_input_without_raising():
    from agentic import ui_intervene as ui_iv
    for bad in (None, "x", 3, [], {}, {"object": None, "state": "x"}, {"object": "a", "state": ""},
                {"object": 3, "state": 4}):
        assert ui_iv.attention_block(bad) == [] and ui_iv.attention_block(bad, short=True) == []
    (b,) = ui_iv.attention_block({"object": "a", "state": "s", "ruled_out": "x", "found": None,
                                  "claim": "x", "by_rec": None, "try": None})
    assert b is not None
    assert un.attention(None, None, None, None, None, None) == {}
    assert un.attention({}, {"target": "a"}, {}, {"seen": True, "was": "s"}, {}, []) == {}
    got = un.attention("x", {"target": "a", "index": 1}, 3, {"seen": False, "was": "s"}, "x", "y",
                       claims="z")
    assert got["object"] == "a" and got["found"] == [] and got["claim"] is None


def _fake_run(tmp_path, monkeypatch, tbl, tries):
    from agentic import grounding4, ui_intervene
    monkeypatch.setattr(ui_intervene, "load_tries", lambda d: tries)
    things = [{"object_id": x} for x in ("tanker_1", "spill_1", "person_1")]
    monkeypatch.setattr(ui_intervene, "try_pairs",
                        lambda b, r, ts: ({}, [(t, {"caption": "after caption",
                                                    "detected_objects": things}) for t in ts]))
    monkeypatch.setattr(grounding4, "table", lambda *a, **k: tbl)
    return tmp_path


def test_the_model_is_asked_once_for_each_unseen_try_and_never_for_a_seen_one(tmp_path, monkeypatch):
    """Sunny, 2026-12-03: "wire it". After a try is saved, the model is
    asked for its reason on every try it did not see, once."""
    tries = [{"index": 1, "status": "measured", "after_run": "ui_a"},
             {"index": 2, "status": "measured", "after_run": "ui_b",
              "edited_caption": "the edited caption", "settings": {"subject": "m"}}]
    tbl = {"columns": [{"index": 1, "unseen": False},
                       {"index": 2, "unseen": True,
                        "attention": {"object": "tanker_1", "state": "leaking"}}]}
    d = _fake_run(tmp_path, monkeypatch, tbl, tries)
    seen = []

    def llm_for(after_dir, subject):
        def llm(prompt):
            seen.append((after_dir.name, subject, prompt))
            return {"ids": ["spill_1"], "caption": True}
        return llm
    assert un.ask_run(d, d, llm_for) == {"asked": 1, "stored": 1, "of": 1}
    (name, subject, prompt), = seen
    assert (name, subject) == ("ui_b", "m")                       # the EDITED run's picture
    assert 'Caption: "the edited caption"' in prompt and 'tanker_1 as "leaking"' in prompt
    assert "Pick from: spill_1, person_1" in prompt               # that run's things, not itself
    assert un.load_claims(d)["2"] == {"object": "tanker_1", "state": "leaking",
                                      "ids": ["spill_1"], "caption": True}
    # an older claim in free words (before the question asked for ids) is asked again
    (d / un.CLAIMS_FILE).write_text(json.dumps({"claims": {"2": {"image": "the puddle"}}}))
    assert un.ask_run(d, d, llm_for)["asked"] == 1 and "ids" in un.load_claims(d)["2"]
    seen.pop()
    # a try with a stored claim is not asked again
    assert un.ask_run(d, d, llm_for) == {"asked": 0, "stored": 0, "of": 1} and len(seen) == 1


def test_a_model_that_cannot_be_reached_leaves_nothing_and_never_raises_into_the_page(tmp_path, monkeypatch):
    tries = [{"index": 2, "status": "measured", "after_run": "ui_b"}]
    tbl = {"columns": [{"index": 2, "unseen": True,
                        "attention": {"object": "tanker_1", "state": "leaking"}}]}
    d = _fake_run(tmp_path, monkeypatch, tbl, tries)

    def down(after_dir, subject):
        def llm(prompt):
            raise OSError("not running")
        return llm
    assert un.ask_run(d, d, down) == {"asked": 1, "stored": 0, "of": 1}
    assert not (d / un.CLAIMS_FILE).exists()

    def no_picture(after_dir, subject):
        raise OSError("the run folder is gone")
    assert un.ask_run(d, d, no_picture) == {"asked": 0, "stored": 0, "of": 1}
    # the background thread swallows everything, and waits for the judge first
    order = []
    import threading
    first = threading.Thread(target=lambda: order.append("judge"))
    first.start()
    monkeypatch.setattr(un, "ask_run", lambda *a, **k: order.append("claim") or 1 / 0)
    t = un.ask_in_background(d, d, after=first)
    t.join(5)
    assert order == ["judge", "claim"] and not t.is_alive() and t.daemon


def test_a_state_that_takes_two_changes_together_is_one_pill_of_both():
    """Sunny, 2026-12-03, C ui_a485e566: the leak shut off alone kept
    "leaking" (#2), the puddle removed alone kept it (#3), both together gave
    "stationary" (#4). The block read "Rests on:" empty and "Not on: spill_1"."""
    rows = [{"index": 1, "units": ["brush_1", "fire_1"], "unit": "brush_1 + fire_1",
             "own": False, "changed": False},
            {"index": 2, "units": ["tanker_1"], "unit": "tanker_1", "own": True, "changed": False},
            {"index": 3, "units": ["spill_1"], "unit": "spill_1", "own": False, "changed": False},
            {"index": 4, "units": ["tanker_1", "spill_1"], "unit": "tanker_1 + spill_1",
             "own": True, "changed": True}]
    p = un.pills("tanker_1", "leaking", rows)
    assert [(x["index"], x["label"]) for x in p["rests"]] == [(4, "tanker_1 \u00b7 leaking + spill_1")]
    assert [(x["index"], x["label"]) for x in p["not_on"]] == [
        (1, "brush_1 + fire_1"), (2, "tanker_1 \u00b7 leaking"), (3, "spill_1")]
    # the claim: only together = half; alone and held = no; alone and changed = yes
    assert un.claim_mark("spill_1", p) == "half"
    assert un.claim_mark("brush_1", p) == "" and un.claim_mark("ghost_9", p) == ""
    solo = un.pills("tanker_1", "leaking", rows[:3])
    assert un.claim_mark("spill_1", solo) == "no"
    yes = un.pills("tanker_1", "leaking", [{**rows[2], "changed": True}])
    assert un.claim_mark("spill_1", yes) == "yes"
    # malformed: nothing, never raises
    for bad in (None, "x", 3, [None, 4, "x", {}], {"a": 1}):
        assert un.pills("tanker_1", "leaking", bad) == {"rests": [], "not_on": []}
        assert un.claim_mark("spill_1", bad) == ""
    assert un.pills(None, None, rows)["rests"]
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    (block,) = ui_iv.attention_block({"object": "tanker_1", "state": "leaking", "index": 2,
                                      "pills": p, "claim": {"ids": ["spill_1"], "caption": True}})
    assert _flat(_by_class(block, "iv-attention-rests")[0]) == "Rests on: tanker_1 \u00b7 leaking + spill_1 #4"
    assert _flat(_by_class(block, "iv-attention-claim")[0]) == "Claims: spill_1 \u25d0 caption"
    for bad in (None, "x", [], {"rests": "x", "not_on": [None, 3]}):
        assert ui_iv.attention_block({"object": "tanker_1", "state": "leaking", "pills": bad})


def test_an_unseen_try_is_one_of_its_features_tries_in_the_feature_table():
    """The red block sits in a row of its own under the feature, on the same
    rail as its other tries, and the feature's line counts it."""
    from agentic import ui_intervene as ui_iv
    from agentic.test_ui_views import _by_class, _flat
    a = {"object": "tanker_1", "state": "leaking", "index": 2}
    r = {"object_id": "tanker_1", "tries": [{"index": 4, "label": "dealt with", "shift": 0.3}]}
    td = {"borderBottom": "1px solid #e2e8f0"}
    rows = ui_iv.try_rows(r, td, False, a, 6)
    # two tries in all: two rows (the seen one, marked as the one shown above; the red block)
    assert len(rows) == 2 and "unseen" in rows[1].className
    assert _flat(_by_class(rows[0], "iv-try-rail")[0]) == "#4 dealt with · shown above"
    rows = rows[1:]
    assert _flat(_by_class(rows[0], "iv-try-rail")[0]) == "#2"
    assert _by_class(rows[0], "iv-attention") and rows[0].children[1].colSpan == 5
    assert all(c.style["borderBottom"] == td["borderBottom"] for c in rows[0].children)
    assert _flat(ui_iv.tries_toggle(r, 1)[0]) == "▾ 2 tries"
    # only the unseen try: still a group of one, never lost
    assert _flat(ui_iv.tries_toggle({"object_id": "tanker_1"}, 1)[0]) == "▾ 1 try"
    assert len(ui_iv.try_rows({"object_id": "tanker_1"}, td, False, a, 6)) == 1
    for bad in (None, "x", 3, [], {}, {"object": 4}):
        assert ui_iv.try_rows(r, td, False, bad, 6) == []
        assert isinstance(ui_iv.tries_toggle(r, bad), list)
    assert ui_iv.try_rows(r, td, False, a, None)[-1].children[1].colSpan == 1
