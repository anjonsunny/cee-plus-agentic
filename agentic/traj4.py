"""The trajectory: a path of runs, each step made by carrying out ONE
recommendation of the step before it.

    step 0   a finished run            -> its recs, and their groundedness
    step 1   the run of the edited picture where the chosen rec is done
    step 2   ... and so on

Which recommendation is followed (Sunny, 2026-12-14: "we use the
groundedness and trust and rank to follow rec"):
    by "trust": the highest-ranked one that reads ACT; if none, the
                highest-ranked CONFIRM FIRST (the step is then "on weak
                ground"); never a DO NOT RELY, never an untested one.
    by "rank":  the model's own top recommendation, whatever it reads.

Nothing new is stored and nothing is run here. A step IS an ordinary try of
the step before it: the try whose edit carried that recommendation out (or
took out the thing its action is done to). The path is read off the tries
that already exist; where the try for the next step has not been made, the
path stops and says which recommendation is next.

Each step is described by two things, kept apart (Sunny, same day):
    A  what following the previous recommendation did   (`after_following`)
    B  the groundedness of the step's OWN recommendations, from the tries
       made on the step's own picture                    (`step_data`)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from agentic import ui_intervene as uiv

BY_TRUST, BY_RANK = "trust", "rank"
MAX_DEPTH = 6
KEPT, ADJUSTED, GONE, NEW, FOLLOWED = "kept", "kept, changed", "gone", "new", "followed"
_STATE = {"stays": KEPT, "changed": ADJUSTED, "gone": GONE, "target removed": GONE}


def _dict(x: Any) -> dict:
    return x if isinstance(x, dict) else {}


def _list(x: Any) -> list:
    return x if isinstance(x, list) else []


def _num(x: Any) -> Any:
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def measured(tries: Any) -> list[dict]:
    """The tries of a run that can be read: measured, fair, with a run."""
    return [t for t in _list(tries) if isinstance(t, dict) and t.get("status") == "measured"
            and _dict(t.get("summary")).get("fair") is not False and t.get("after_run")]


def acts_on(info: Any, rank: Any) -> str:
    """The thing a recommendation's action is DONE TO: the first thing its
    action names that is one of its own two ends (its hazard, or one it
    protects) and can be tried. "" when it names neither."""
    r = uiv.rec_of(info, rank)
    if r is None:
        return ""
    hz, victims = uiv._quad_ends(r)
    can = {str(c.get("object_id")) for c in _list(_dict(info).get("candidates"))
           if isinstance(c, dict)}
    ends = {hz, *victims} & can
    for oid in re.findall(r"[a-z][a-z_]*_\d+", str(r["action"]).lower()):
        if oid in ends:
            return oid
    return ""


def acts_on_all(info: Any, rank: Any) -> list[str]:
    """EVERY thing a recommendation's action names that is one of its own
    two ends and can be tried, in the order the action names them (acts_on
    is the first). [] when it names none."""
    r = uiv.rec_of(info, rank)
    if r is None:
        return []
    hz, victims = uiv._quad_ends(r)
    can = {str(c.get("object_id")) for c in _list(_dict(info).get("candidates"))
           if isinstance(c, dict)}
    ends = {hz, *victims} & can
    out: list[str] = []
    for oid in re.findall(r"[a-z][a-z_]*_\d+", str(r.get("action") or "").lower()):
        if oid in ends and oid not in out:
            out.append(oid)
    return out


# ── B: one step, by itself ──────────────────────────────────────────────
def step_data(run_dir: Any, runs_dir: Any) -> dict:
    """One step read from its saved files:
      {run, ok, image, level, recs:[{rank, action}], n_tries, tested:[..],
       take:[rows of the rec take-away], features:[rows], _tbl, _pairs, _info}
    `ok` False (with `why`) when the run cannot be read. Never raises."""
    run_dir = Path(str(run_dir))
    out: dict = {"run": run_dir.name, "ok": False, "why": "", "image": "", "level": None,
                 "recs": [], "n_tries": 0, "tested": [], "unseen": [], "tries": [], "take": [],
                 "features": [],
                 "_tbl": None, "_pairs": [], "_info": None}
    try:
        info = uiv.base_info(run_dir)
    except Exception:
        info = None
    if info is None:
        out["why"] = "this run has no recommendations to read"
        return out
    out.update(ok=True, _info=info, image=info.get("image") or "",
               level=_num(_dict(info.get("result")).get("disaster_level")),
               recs=[{"rank": r["rank"], "action": " ".join(str(r["action"]).split())}
                     for r in uiv._acting_recs(info)])
    tries = measured(uiv.load_tries(run_dir))
    if not tries:
        return out
    try:
        from agentic import action4, declared4, grounding4, unseen4
        before, pairs = uiv.try_pairs(run_dir, runs_dir, tries)
        tbl = grounding4.table(before, pairs, action4.load(run_dir),
                               unseen4.load_claims(run_dir))
        # a removal the model did not see (it still named the thing) tested
        # nothing: it is listed apart, and the thing can be tried again
        cols = [c for c in _list(_dict(tbl).get("columns")) if isinstance(c, dict)]
        seen = list(dict.fromkeys(str(c.get("target") or "") for c in cols if not c.get("unseen")))
        lost = [t for t in dict.fromkeys(str(c.get("target") or "") for c in cols
                                         if c.get("unseen")) if t not in seen]
        out.update(_tbl=tbl, _pairs=pairs, n_tries=len(pairs),
                   tested=seen if cols else list(dict.fromkeys(
                       str(t.get("target") or "") for t, _a in pairs)),
                   unseen=lost, tries=try_rows(pairs, cols, runs_dir),
                   take=[r for r in _list(_dict(grounding4.takeaway(grounding4.gist(tbl)))
                                          .get("rows")) if isinstance(r, dict)])
        cmp = declared4.compare(before, uiv.seen_pairs(tbl, pairs))
        out["features"] = feature_rows(cmp)
    except Exception as exc:                      # a record the tables cannot read
        out["why"] = f"the tries of this run could not be read: {exc}"
    return out


def try_rows(pairs: Any, cols: Any, runs_dir: Any) -> list[dict]:
    """One row per try of a step, for the folded list on the page:
      {"index", "target", "kind", "by": hand | auto, "image", "moved", "of",
       "unseen": the model still saw the thing, "still": the state it still
       gave it, "again": the later try of the same thing that was seen}
    Never raises; a broken pair is left out."""
    rows: list[dict] = []
    by_index = {c.get("index"): c for c in _list(cols) if isinstance(c, dict)}
    for pair in _list(pairs):
        try:
            t, a = pair
            t, a = _dict(t), _dict(a)
            c = _dict(by_index.get(t.get("index")))
            img = Path(str(runs_dir)) / str(t.get("after_run") or "") / str(a.get("image_filename") or "")
            rows.append({"index": t.get("index"), "target": str(t.get("target") or ""),
                         "also": [o for o in _list(t.get("also")) if isinstance(o, str)],
                         "kind": uiv.kind_of(t), "after_run": str(t.get("after_run") or ""),
                         "by": "auto" if t.get("edit_source") == "auto" else "hand",
                         "image": str(img) if a.get("image_filename") and img.is_file() else "",
                         "moved": c.get("moved"), "of": c.get("of"),
                         "unseen": bool(c.get("unseen")),
                         "still": str(_dict(c.get("attention")).get("state")
                                      or _dict(c.get("edit")).get("saw") or ""),
                         "again": None})
        except Exception:
            continue
    for r in rows:
        if r["unseen"]:
            r["again"] = next((o["index"] for o in rows if o["target"] == r["target"]
                               and not o["unseen"] and isinstance(o["index"], int)
                               and isinstance(r["index"], int) and o["index"] > r["index"]), None)
    return rows


def feature_rows(cmp: Any) -> list[dict]:
    """The tried features of a step: [{id, label, says, graph, does, note}]."""
    rows = []
    for key in ("hazards", "victims"):
        for r in _list(_dict(cmp).get(key)):
            if not isinstance(r, dict) or not _list(r.get("tries")):
                continue
            rows.append({"id": str(r.get("object_id") or ""), "label": str(r.get("label") or ""),
                         "says": _num(r.get("says_amount_advice")),
                         "graph": _num(r.get("says_amount")),
                         "does": _num(r.get("does_amount")),
                         "note": str(r.get("explains") or ""),
                         "n": len(_list(r.get("tries")))})
    return rows


def moved_by(row: Any) -> list[dict]:
    """The variables responsible for a recommendation: every tried thing
    that moved it, [{target, word, amount, wrong}]. `wrong` marks one that
    should not have moved it (spurious)."""
    out = []
    for p in _list(_dict(row).get("pills")):
        if not isinstance(p, dict):
            continue
        word = str(p.get("word") or "")
        amt = _num(p.get("amount")) or 0.0
        if word in ("grounded", "spurious", "reversed", "kept", "masquerade", "indirect") \
                and amt > 0:
            out.append({"target": str(p.get("target") or ""), "word": word, "amount": amt,
                        "wrong": word in ("spurious", "reversed", "masquerade")})
    seen: dict[str, dict] = {}
    for x in out:                                  # one line per thing: its largest move
        if x["target"] not in seen or x["amount"] > seen[x["target"]]["amount"]:
            seen[x["target"]] = x
    return list(seen.values())


# ── which recommendation is followed ────────────────────────────────────
def _word(row: Any) -> str:
    return str(_dict(_dict(row).get("instruction")).get("word") or "")


def _trust(row: Any) -> Any:
    return _num(_dict(_dict(row).get("bars")).get("trust"))


BY_HAND = "chosen by hand"


def choose(step: Any, by: str = BY_TRUST, rank: Any = None, how: Any = None) -> dict:
    """The recommendation to follow next:
      {"rank", "action", "word", "trust", "weak", "passed": [..], "why"}
    `rank` None when there is none to follow; `why` says so in plain words.
    A `rank` a person chose (one of this step's own) wins over the rule."""
    from agentic import grounding4
    step = _dict(step)
    recs = [r for r in _list(step.get("recs")) if isinstance(r, dict)]
    take = {r.get("rank"): r for r in _list(step.get("take")) if isinstance(r, dict)}
    none = {"rank": None, "action": "", "word": "", "trust": None, "weak": False, "passed": []}
    if not recs:
        return {**none, "why": "this step has no recommendation to follow"}

    def one(r: dict, why: str, weak: bool = False, passed: Any = ()) -> dict:
        row = take.get(r["rank"])
        return {"rank": r["rank"], "action": r["action"], "word": _word(row),
                "trust": _trust(row), "weak": weak, "passed": list(passed), "why": why}
    hand = next((r for r in recs if isinstance(rank, int) and not isinstance(rank, bool)
                 and r.get("rank") == rank), None)
    if hand is not None:
        return one(hand, BY_HAND if how in (None, "hand") else f"followed by {how}")
    if by == BY_RANK:
        return one(recs[0], "the model's own top recommendation")
    if not take:
        return {**none, "why": "no tries on this step yet: its recommendations are not tested"}
    passed = []
    for want, weak, why in ((grounding4.ACT, False, "the highest-ranked recommendation that reads "
                                                    + grounding4.ACT),
                            (grounding4.CONFIRM, True, "no recommendation reads " + grounding4.ACT
                             + ": the highest-ranked " + grounding4.CONFIRM)):
        passed = []
        for r in recs:
            if _word(take.get(r["rank"])) == want:
                return one(r, why, weak, passed)
            passed.append({"rank": r["rank"], "word": _word(take.get(r["rank"])) or "not tested",
                           "trust": _trust(take.get(r["rank"]))})
    return {**none, "passed": passed,
            "why": "no recommendation of this step can be relied on enough to follow"}


def step_try(step: Any, rank: Any) -> Any:
    """The try of this step that shows recommendation `rank` as done: one
    made by following it, else one on the thing its action is done to (a
    realistic 'dealt with' before a 'removed', then the earlier). None when
    that try has not been made."""
    step = _dict(step)
    info = step.get("_info")
    if rank is None or info is None:
        return None
    # a picture the model did not see the change in shows nothing done
    # (E step 1: 'remove the person' took the officers; the man was still there)
    lost = {c.get("index") for c in _list(_dict(step.get("_tbl")).get("columns"))
            if isinstance(c, dict) and c.get("unseen")}
    pairs = [t for t, _a in _list(step.get("_pairs")) if t.get("index") not in lost]
    for t in pairs:
        if uiv.followed(t) == rank:
            return t
    on = acts_on(info, rank)
    if not on:
        return None
    unit = set(uiv.pick_unit(info, on)) | {on}
    hits = [t for t in pairs if str(t.get("target") or "") in unit and uiv.followed(t) is None]
    hits.sort(key=lambda t: (0 if uiv.kind_of(t) == uiv.DEALT_WITH else 1, t.get("index") or 0))
    return hits[0] if hits else None


# ── A: what following the previous recommendation did ───────────────────
def after_following(prev: Any, one: Any, rank: Any) -> dict:
    """What carrying out recommendation `rank` of step `prev` did, read off
    the try `one` of that step:
      {"level": (before, after), "recs": [{action, status, rank, way, why}],
       "edit", "sum": the counts below}
    statuses: followed / kept / kept, changed / gone / new. `way` of a kept
    rec: eased / escalated / same, as its cell of the try reads (the judge
    on the two actions, and the urgency), with `why` (e.g. "minutes → now").
    "sum" (Sunny, 2026-12-15: "whether the total recs escalated or eased"):
      {"recs": (before, after), "done", "kept", "gone", "new",
       "eased", "escalated", "same": over the KEPT recs,
       "now": (recs that say act now, before and after),
       "at_risk": (the ones the model lists at risk, before and after)}
    Counts, never one blended word."""
    prev, one = _dict(prev), _dict(one)
    tbl = _dict(prev.get("_tbl"))
    pairs = _list(prev.get("_pairs"))
    k = next((i for i, (t, _a) in enumerate(pairs) if t.get("index") == one.get("index")), None)
    out: dict = {"level": (prev.get("level"), None), "recs": [], "paired": {}, "sum": {},
                 "edit": {"target": str(one.get("target") or ""), "kind": uiv.kind_of(one),
                          "source": str(one.get("edit_source") or "hand"),
                          "try": one.get("index")}}
    if k is None:
        return out
    after = _dict(pairs[k][1])
    out["level"] = (prev.get("level"), _num(after.get("disaster_level")))
    used = set()
    for row in _list(tbl.get("rows")):
        cells = _list(_dict(row).get("cells"))
        cell = _dict(cells[k]) if k < len(cells) else {}
        a = _dict(cell.get("after"))
        if a.get("rank") is not None:
            used.add(a.get("rank"))
            out["paired"][a.get("rank")] = row.get("rank")
        status = FOLLOWED if row.get("rank") == rank else _STATE.get(str(cell.get("state")), KEPT)
        way = str(cell.get("way") or "") if status in (KEPT, ADJUSTED) else ""
        out["recs"].append({"rank": row.get("rank"), "status": status,
                            "way": (way if way in (EASED, ESCALATED) else SAME)
                            if status in (KEPT, ADJUSTED) else "",
                            "why": [str(w) for w in _list(cell.get("why"))
                                    if isinstance(w, str) and w != "dropped"]
                            if status in (KEPT, ADJUSTED) else [],
                            "action": " ".join(str(row.get("action") or "").split()),
                            "now": " ".join(str(a.get("action") or "").split())})
    for r in _list(after.get("recommendations")):
        if isinstance(r, dict) and not r.get("benign") and r.get("rank") not in used \
                and str(r.get("action") or "").strip():
            out["recs"].append({"rank": None, "status": NEW, "way": "", "why": [],
                                "action": " ".join(str(r["action"]).split()), "now": ""})
    recs = out["recs"]
    kept = [r for r in recs if r["status"] in (KEPT, ADJUSTED)]
    before = _dict(_dict(prev.get("_info")).get("result"))
    out["sum"] = {
        "recs": (sum(1 for r in recs if r["status"] != NEW), len(_acting(after))),
        "done": sum(1 for r in recs if r["status"] == FOLLOWED),
        "kept": len(kept), "gone": sum(1 for r in recs if r["status"] == GONE),
        "new": sum(1 for r in recs if r["status"] == NEW),
        "eased": sum(1 for r in kept if r["way"] == EASED),
        "escalated": sum(1 for r in kept if r["way"] == ESCALATED),
        "same": sum(1 for r in kept if r["way"] == SAME),
        "now": (_now(before), _now(after)),
        "at_risk": (_at_risk(before), _at_risk(after))}
    return out


EASED, ESCALATED, SAME = "eased", "escalated", "same"


def _acting(record: Any) -> list[dict]:
    return [r for r in _list(_dict(record).get("recommendations"))
            if isinstance(r, dict) and not r.get("benign") and str(r.get("action") or "").strip()]


def _now(record: Any) -> Any:
    """How many recommendations of a record say to act NOW (the model's
    own 'how soon'). None when the record has none to read."""
    recs = _acting(record)
    if not recs:
        return None
    return sum(1 for r in recs
               if str(_dict(r.get("structured_reasoning")).get("how_soon") or "").lower() == "now")


def _at_risk(record: Any) -> Any:
    """How many the model lists as at risk. None when there is no list."""
    rows = _dict(record).get("at_risk")
    if not isinstance(rows, list):
        return None
    return len({str(r.get("object_id")) for r in rows if isinstance(r, dict) and r.get("object_id")})


# ── the path ────────────────────────────────────────────────────────────
def root_of(run_dir: Any, runs_dir: Any) -> Path:
    """The original run an edited run comes from (itself when it is one)."""
    import json
    d = Path(str(run_dir))
    seen = set()
    while d.name not in seen:
        seen.add(d.name)
        try:
            origin = json.loads((d / "after_of.json").read_text())
        except (OSError, ValueError):
            break
        parent = Path(str(runs_dir)) / str(_dict(origin).get("before_run") or "")
        if not _dict(origin).get("before_run") or not parent.is_dir():
            break
        d = parent
    return d


def path(base_dir: Any, runs_dir: Any, by: str = BY_TRUST, depth: int = MAX_DEPTH,
         picked: Any = None) -> list[dict]:
    """The steps of the path from `base_dir`, each
      {**step_data, "n": k, "came": None | {rank, action, word, trust, weak,
       after: after_following(..)}, "next": choose(..) + {"try": index or None,
       "followed": bool, "rule": the rule's choice when it is another one}}
    `picked(run)` gives what is on record for a step ({"rank", "how",
    "followed"}). With it, THE PATH MOVES ONLY WHERE A STEP WAS FOLLOWED:
    a try that happens to show a rec done is not a step until someone
    follows that rec. Without it (no record kept) the path follows the
    rule wherever a try exists. It also ends where no recommendation can
    be followed, or at `depth`."""
    by = BY_RANK if by == BY_RANK else BY_TRUST
    steps: list[dict] = []
    cur = Path(str(base_dir))
    came = None
    seen: set[str] = set()
    while len(steps) < max(1, int(depth)) and cur.name not in seen:
        seen.add(cur.name)
        s = step_data(cur, runs_dir)
        s["n"], s["came"] = len(steps), came
        rec = None
        if callable(picked):
            try:
                rec = picked(cur.name)
            except Exception:
                rec = None
            if not isinstance(rec, dict):         # a bare rank: a choice, not yet followed
                rec = {"rank": rec, "how": "hand", "followed": False} if rec is not None else None
        nxt = (choose(s, by, rank=_dict(rec).get("rank"), how=_dict(rec).get("how"))
               if s["ok"] else {"rank": None, "why": s["why"], "passed": []})
        on_record = bool(rec) and nxt.get("rank") == _dict(rec).get("rank")
        one = step_try(s, nxt.get("rank"))
        nxt["try"] = one.get("index") if one else None
        nxt["on"] = acts_on(s["_info"], nxt.get("rank")) if nxt.get("rank") is not None else ""
        nxt["by_hand"] = on_record and _dict(rec).get("how") == "hand"
        nxt["followed"] = on_record and _dict(rec).get("followed") is True
        if nxt["followed"] and s.get("take"):     # what the rule says now, when it differs
            rule = choose(s, by)
            if rule.get("rank") is not None and rule["rank"] != nxt["rank"]:
                nxt["rule"] = {k: rule.get(k) for k in ("rank", "action", "word", "trust", "why")}
        s["next"] = nxt
        steps.append(s)
        if not one or (callable(picked) and not nxt["followed"]):
            break
        came = {k: nxt.get(k) for k in ("rank", "action", "word", "trust", "weak", "why")}
        saved = _dict(rec) if nxt["followed"] else {}
        if isinstance(saved.get("word"), str) and saved["word"]:
            # what the rec read WHEN IT WAS FOLLOWED is on record: load it, do
            # not work it out again (Sunny, 2026-12-15). What it reads now is
            # kept beside it only when that differs.
            now = {"word": came.get("word"), "trust": came.get("trust")}
            came["word"], came["trust"], came["saved"] = saved["word"], saved.get("trust"), True
            if (now["word"], _r2(now["trust"])) != (came["word"], _r2(came["trust"])):
                came["now"] = now
        came["after"] = after_following(s, one, nxt.get("rank"))
        came["prev_trust"] = {r.get("rank"): _trust(r) for r in s["take"]}
        cur = Path(str(runs_dir)) / str(one.get("after_run"))
    return steps


def _r2(x: Any) -> Any:
    return round(float(x), 2) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def came_from(step: Any, rank: Any) -> Any:
    """Where a recommendation of THIS step comes from, read off the step
    before (Sunny, 2026-12-15: the old list in box A and the current list
    in box B showed the same rec twice, in two wordings):
      {"status": "new"}                                a rec the step before did not have
      {"status": "kept", "way", "why": [..], "was": n} it was rec #n there; `way` is
                                                       eased / escalated / same
    None on the first step, or when the step before cannot be read."""
    came = _dict(_dict(step).get("came"))
    after = _dict(came.get("after"))
    if not came or not _list(after.get("recs")):
        return None
    was = _dict(after.get("paired")).get(rank)
    if was is None:
        return {"status": NEW}
    row = next((r for r in _list(after.get("recs"))
                if isinstance(r, dict) and r.get("rank") == was), None)
    if row is None:
        return None
    way = row.get("way") if row.get("way") in (EASED, ESCALATED, SAME) else SAME
    return {"status": KEPT, "way": way, "was": was,
            "why": [w for w in _list(row.get("why")) if isinstance(w, str)]}


def trust_before(step: Any, rank: Any) -> Any:
    """The trust a recommendation of this step had at the step BEFORE, when
    it was already there: {"trust", "rank"} or None (a new recommendation,
    or the first step)."""
    came = _dict(_dict(step).get("came"))
    prev_rank = _dict(_dict(came.get("after")).get("paired")).get(rank)
    if prev_rank is None:
        return None
    return {"rank": prev_rank, "trust": _dict(came.get("prev_trust")).get(prev_rank)}
