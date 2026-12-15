"""The grounding table (intervention step 3): one row per recommendation
of the before run, one column per removed hazard.

Each recommendation names its hazard ("because fire_1 is spreading, it
may harm man_1"). That is a claim: "I exist because of fire_1." Removing
hazards tests the claim:

    remove the hazard it names   -> gone   : grounded
    remove the hazard it names   -> stays  : masquerade
    remove a different hazard    -> stays  : correctly_ignored
    remove a different hazard    -> gone   : spurious

The four words are the frozen arm's own (its 2x2 is declared x operative;
a recommendation declares a hazard too), so both arms speak one
vocabulary (Sunny, 2026-11-13). "untested" is the frozen word for a
hazard not removed yet. The cell itself keeps the plain observation
(stays / gone / changed / target removed) next to the label.

Read across a row: how grounded one recommendation is (the frozen arm
does not give this; it scores the recommendations as one set). Add up a
column: how much the advice leans on that hazard (the operative side of
the core and spurious split).

Pure code on saved runs: no model, no prompt, no ground truth. One ask
each way for now, so every verdict is a first reading; the 5-against-5
counts come later.
"""
from __future__ import annotations

import os
import threading
import re
from typing import Any

from agentic import chain4, intervention4 as iv4, parts4, same4

STAYS, GONE, CHANGED, TARGET_REMOVED = "stays", "gone", "changed", "target removed"
# (the screen says: advice kept / advice dropped / advice kept, adjusted /
#  its target was removed)
# the frozen arm's words (intervention.adjudicate_groundedness, main's hazard status)
GROUNDED, MASQUERADE = "grounded", "masquerade"
SPURIOUS, IGNORED = "spurious", "correctly_ignored"
UNTESTED, MIXED = "untested", "mixed"


def cell_label(cell: dict) -> str:
    """The frozen word for one cell: (names the removed hazard?) x (moved?).
    A "target removed" cell is bookkeeping and gets no word."""
    state = cell.get("state")
    if state == TARGET_REMOVED:
        return ""
    if cell.get("victim"):
        # a try that took out something that can be harmed: a recommendation
        # that protected it is grounded when it is dropped or no longer
        # names it, and a masquerade when it still names it
        if cell.get("named_removed"):
            if not cell.get("still_names"):
                return GROUNDED
            # a victim who was DEALT WITH is still in the picture: a
            # recommendation that still protects them but eased (later,
            # smaller) is the grounded answer, like a dealt-with hazard
            if cell.get("dealt") and cell.get("way") == EASED:
                return GROUNDED
            return MASQUERADE
        return SPURIOUS if state == GONE else IGNORED
    if cell.get("named_removed"):
        if state == GONE:
            return GROUNDED
        # A hazard that was DEALT WITH is still in the picture (a burnt
        # house can still be unsafe), so its recommendation need not go:
        # staying but easing (later, smaller) is the grounded answer.
        # Staying as it was, or escalating, is the masquerade.
        if cell.get("dealt") and cell.get("way") == EASED:
            return GROUNDED
        return MASQUERADE
    return SPURIOUS if state == GONE else IGNORED


def _quad(rec: dict) -> tuple[str, str, frozenset]:
    q = rec.get("structured_reasoning")
    q = q if isinstance(q, dict) else {}
    aff = q.get("affected_objects")
    return (str(q.get("threat") or "").strip(), str(q.get("effect") or "").strip(),
            frozenset(str(x).strip() for x in (aff if isinstance(aff, list) else [])
                      if str(x).strip()))


_NO_ACTION = re.compile(
    r"^\s*no\s+(?:\w+\s+){0,3}?(?:action|suppression|intervention|response|measures?)\b"
    r".{0,40}?\b(?:required|needed|necessary)\b", re.I)


def says_no_action(rec: Any) -> bool:
    """True for a line that SAYS nothing needs doing ("No responder action
    is required for tree_1"), whatever its quad says. The model sometimes
    writes such a line with a "may harm" effect (E ui_3b05a27e, the try
    that moved the officers): it was then counted as a real recommendation
    and listed as new."""
    a = rec.get("action") if isinstance(rec, dict) else None
    return isinstance(a, str) and bool(_NO_ACTION.search(a))


def _acting(recs: Any) -> list[dict]:
    """The recommendations that act on something ("no action needed"
    entries and malformed ones are left out)."""
    return [r for r in (recs if isinstance(recs, list) else [])
            if isinstance(r, dict) and not r.get("benign") and _quad(r)[0]
            and not says_no_action(r)]


def _intent(action: Any) -> str:
    try:
        return iv4._frozen()._action_intent(str(action or ""))
    except Exception:
        return ""


def renames(before: dict, after: dict) -> dict[str, str]:
    """{after id: before id} for the same object under a new id, by the
    frozen arm's own rule. An edited run that was already tracked
    (agentic/align4.py) is in the before run's names, and the frozen rule
    must not undo that: it pairs by label alone and would call the car's
    smoke the house's smoke again."""
    if isinstance(after, dict) and isinstance(after.get("tracks"), dict):
        return {}
    try:
        return dict(iv4._frozen().resolve_object_renames(
            before.get("detected_objects"), after.get("detected_objects")))
    except Exception:
        return {}


def removed_set(before: dict, after: dict, target: str, ren: dict[str, str]) -> list[str]:
    """What the edit really took out: the target, plus every hazard of the
    before run that is no longer in the after picture. An edit often
    removes more than it was asked to (no fire, so no smoke): C_tanker
    ui_22840b13, fire_1 removed, smoke_1 and brush_1 gone with it."""
    seen_after = {ren.get(i, i) for i in
                  (str(o.get("object_id") or "") for o in after.get("detected_objects") or [])}
    hazards = [str(t.get("object_id") or "") for t in before.get("threats") or []]
    hazards += [_quad(r)[0] for r in _acting(before.get("recommendations"))]
    out = [str(target)] if target else []
    for h in dict.fromkeys(hazards):
        if h and h not in seen_after and h not in out:
            out.append(h)
    return out


def _names(text: Any, oid: Any) -> bool:
    """Does a sentence name this object by its id (never inside a longer
    id: 'person_1' is not in 'person_10')?"""
    if not (isinstance(text, str) and isinstance(oid, str) and oid):
        return False
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(oid) + r"(?![A-Za-z0-9])", text) is not None


def _mentions(rec: Any, ids: set[str], labels: set[str]) -> bool:
    """True when a recommendation still names one of `ids`: in the things
    it protects, or by id or label as a whole word in its action."""
    import re
    if not isinstance(rec, dict):
        return False
    if _quad(rec)[2] & ids:
        return True
    text = str(rec.get("action") or "").lower()
    return any(w and re.search(r"(?<![a-z0-9_])" + re.escape(w.lower()) + r"(?![a-z0-9_])", text)
               for w in ids | labels)


def _victim_cells(cells: list[dict], base: list[dict], victims: set[str],
                  labels: set[str], stays: bool = False, after_recs: Any = None,
                  name: Any = None, used: Any = None) -> None:
    """Re-read one column for a try that took out a VICTIM. A recommendation
    is about the try when it protected the victim. With nothing left to
    protect and no advice left, it was DROPPED (for a hazard try that same
    cell is only bookkeeping). Edits the cells in place."""
    for c, rec in zip(cells, base):
        c["victim"] = True
        c["named_removed"] = bool(_quad(rec)[2] & victims)
        if c["state"] == TARGET_REMOVED:
            c["state"] = GONE
        after = c.get("after")
        hits: list = []
        if after is None and c["named_removed"]:
            # it has no counterpart; but does a recommendation about the SAME
            # hazard still name the victim? Then that is this one, kept.
            threat = (name or (lambda h: h))(_quad(rec)[0])
            hits = [k for k, a in enumerate(after_recs or [])
                    if a["quad"][0] == threat
                    and (bool(a["quad"][2] & victims) if stays
                         else _mentions(a["rec"], victims, labels))]
            # one no other row has taken, if there is one (it is then THIS
            # recommendation and not a new one); else one that names him anyway
            free = [k for k in hits if used is None or k not in used]
            if free:                            # never one another row has (2026-11-25)
                k = free[0]
                after = c["after"] = after_recs[k]["rec"]
                c["state"] = STAYS
                if used is not None:
                    used.add(k)
                if stays:
                    # A dealt-with victim is still there, so this is an
                    # ordinary pair and is compared like any other: who it
                    # protects now, and the effect word. (E, 2026-11-25:
                    # "extricate person_1" was paired with "retreat person_1
                    # and both officers", effect threatens -> may_harm, and
                    # the cell read 0.00, nothing changed.)
                    _t, effect, affected = _quad(rec)
                    aq = after_recs[k]["quad"]
                    left, now = frozenset(affected), frozenset(aq[2])
                    c["effect_changed"] = aq[1] != effect
                    c["targets_kept"], c["targets_before"] = len(left & now), len(left)
                    c["targets_new"] = len(now - left)
                    union = left | now
                    c["target_shift"] = (round(1.0 - len(left & now) / len(union), 3)
                                         if union else 0.0)
                    if c["effect_changed"] or now != left:
                        c["state"] = CHANGED
        if stays:
            # "dealt with": the victim was moved to safety and is still in
            # the picture, so naming it in an action is fine. It is only a
            # masquerade when the recommendation still PROTECTS it.
            names = isinstance(after, dict) and bool(_quad(after)[2] & victims)
        else:
            # REMOVED: nothing should name it. A recommendation about the
            # same hazard that still does is the finding, also when that
            # one is another row's counterpart: it is noted here, and this
            # row is NOT paired with it (one recommendation, one row).
            names = (after is not None and _mentions(after, victims, labels)) or (
                after is None and c["named_removed"] and bool(hits))
        c["still_names"] = bool(c["named_removed"] and names)


def _match_column(base: list[dict], after_recs: list[dict], removed: set[str],
                  name: Any = None, victims: Any = None, stays: bool = False,
                  missing: Any = None) -> list[dict]:
    """One cell per before-recommendation for one try. HAZARD FIRST (Sunny,
    2026-11-16, on C_tanker ui_63f16495: after the fire was removed the
    model still wrote "isolate the leak at tanker_truck_1", recorded with
    another target, and the table read "advice dropped → spurious"; and
    "contain spill_1 ... away from fire_1" read "nothing left to protect"
    while the edited run still contained the spill). Rule:

      the hazard a recommendation names still has advice in the edited run
          -> the advice is KEPT (stays; "changed" when the target or the
             effect word differs)
      it has none
          -> the advice is GONE; or, when that hazard was not removed and
             everything the recommendation pointed at was removed, its
             TARGET WAS REMOVED (bookkeeping, no label)

    Like the trust checks, this compares hazards and targets, not whole
    arrows. Each piece of after-advice is given to ONE row, the closest
    pair first; a row left without one was dropped, and a piece of
    after-advice left without a row is new. `stays`: the try DEALT WITH its
    victim, who is still in the picture."""
    # `name(hazard)`: the name a hazard goes by. Two hazards the model
    # called one and the same share a name (agentic/same4.py), so advice
    # that names either one is advice about the pair.
    name = name or (lambda h: h)
    cells: list[dict | None] = [None] * len(base)
    used: set[int] = set()
    quads = [(name(t), e, a) for t, e, a in (_quad(r) for r in base)]

    victims = set(victims or ())
    removed_all = set(removed)                  # what the try took out or dealt with
    raw = [_quad(r)[0] for r in base]           # the very hazard each one names

    def about(i: int) -> bool:
        """The try took out (or dealt with) the hazard this one names.
        `quads` hold the name a hazard shares with the one the model called
        the same; that shared name is only "removed" when BOTH are gone. So
        a recommendation that names rubble_1 was not "about" a try that
        cleared the rubble and left building_1 (E ui_3b05a27e, 2026-11-30:
        the rubble try read "no recommendation names it"). Its own hazard
        decides."""
        return quads[i][0] in removed_all or raw[i] in removed_all
    if stays:
        # a victim that was DEALT WITH is still in the picture: it is not
        # "removed" from what a recommendation protects
        removed = set(removed) - victims

    def same(i: int, a: dict) -> bool:
        """The same arrow: the effect word and everything it still protects."""
        return a["quad"][1] == quads[i][1] and a["quad"][2] == (quads[i][2] - removed)

    def only_the_victim(i: int) -> bool:
        """A try that took out a VICTIM, and this recommendation protected
        nothing else: with the victim gone it has no counterpart. It must
        not be paired with whatever else is said about its hazard (H
        ui_4a253340: "get the person off the porch" was compared with
        "deploy a hoseline on the house" and read adjusted)."""
        threat, _e, affected = quads[i]
        return bool(victims) and bool(affected) and affected <= victims and not about(i)

    def take(i: int, j: int, state: str) -> None:
        used.add(j)
        # (paired with the advice of its "same hazard" mate, which is still
        #  there: the PAIR was not removed, so the try was not about it)
        mate = after_recs[j].get("hazard", raw[i]) != raw[i] and quads[i][0] not in removed_all \
            and after_recs[j]["quad"][0] == quads[i][0]
        cells[i] = {"state": state, "named_removed": about(i) and not mate,
                    "after": after_recs[j]["rec"], "after_quad": after_recs[j]["quad"]}

    # PAIR ON HAZARD AND TARGET, NOTHING ELSE; EACH AFTER-RECOMMENDATION ONCE.
    #
    # 2026-11-25 (Sunny): "two rec use the same after rec... we just don't
    # do it if it is already used". Every pair that names the same hazard is
    # scored, the best pair is given out first, and a recommendation that is
    # taken is never given again.
    #
    # 2026-11-30 (Sunny): "if we take the closer ones aren't we minimizing
    # the after intervention effect? What if the action changed so much that
    # the distance between two actions is maximum". Right: the effect word,
    # the action and the rank are what a try may CHANGE, so they must not
    # help pick the partner, or the pairing itself pushes the measured
    # change down. What makes two recommendations "the same one" is their
    # IDENTITY only:
    #     the very same hazard (before a "same hazard as" mate), then
    #     more of the same targets (the things protected)
    # Several candidates can tie on that. Then the true partner is not
    # known, and the change the cell shows depends on the choice:
    #     the CLOSEST of the tied ones is taken, so that a scene that did
    #     not change reads zero (two recommendations about the same hazard
    #     and target, written again, must pair each with itself);
    #     the FARTHEST of them is kept beside it as the ceiling
    #     (`impact_max`), and the cell is marked an uncertain pairing.
    # A cell with one number is solid; one with a range is a guess between
    # the two.
    n_all = max(len(base), len(after_recs))

    def identity(i: int, j: int) -> tuple:
        _threat, _effect, affected = quads[i]
        left, now = affected - removed, after_recs[j]["quad"][2]
        union = left | now
        shared = len(left & now) / len(union) if union else 1.0
        exact = 0 if after_recs[j].get("hazard", after_recs[j]["quad"][0]) == _quad(base[i])[0] else 1
        return (exact, -round(shared, 6))

    def trial(i: int, j: int) -> dict:
        """The cell row i would have with after-recommendation j."""
        a = after_recs[j]
        _threat, effect, affected = quads[i]
        left, now = affected - removed, a["quad"][2]
        union = left | now
        return {"state": STAYS if same(i, a) else CHANGED, "after": a["rec"],
                "effect_changed": a["quad"][1] != effect,
                "targets_kept": len(left & now), "targets_before": len(left),
                "targets_new": len(now - left),
                "target_shift": round(1.0 - len(left & now) / len(union), 3) if union else 0.0}

    _changes: dict[tuple[int, int], tuple] = {}

    def change(i: int, j: int) -> tuple:
        """(how much row i would read changed with j, how far the two
        actions are apart): the order among candidates that tie on identity."""
        if (i, j) not in _changes:
            rec, aft = base[i], after_recs[j]["rec"]
            try:
                value = impact_detail(rec, trial(i, j), n_all)["value"] or 0.0
            except Exception:
                value = 1.0
            try:
                apart = action_shift(rec.get("action"), aft.get("action"))
            except Exception:
                apart = None
            if apart is None:
                mine = _intent(rec.get("action"))
                apart = 0.0 if mine and _intent(aft.get("action")) == mine else 1.0
            _changes[(i, j)] = (float(value), float(apart))
        return _changes[(i, j)]

    def closeness(i: int, j: int) -> tuple:
        ident = identity(i, j)
        value, apart = change(i, j)
        # Candidates that protect NOTHING this one protected are only tied
        # by the hazard. There the closer ACTION says more than the closer
        # urgency or rank (E, the building removed: "fire suppression and
        # ventilation" was paired with "move the police car upwind" and not
        # with "establish a fire attack line", because the car one kept the
        # same how soon and size).
        tie = (apart, value) if ident[1] == 0 else (value, apart)
        # AMONG THOSE THAT FIT EQUALLY (the same hazard, as many of the same
        # people), THE ONE THE MODEL RANKED HIGHEST (Sunny, 2026-12-07: "model
        # already ranks the recs ... use the ranking to prioritize pairing").
        # E, the rubble dealt with: the model wrote two recommendations for
        # building -> officers where it had one. The rank is the model's own
        # priority, so no measure of ours decides which one is "the same
        # recommendation"; the closer action only breaks a tie in rank.
        # One thing goes before the rank: the very same action, word for word,
        # is this recommendation, wherever the model ranked it.
        rank = _rank(after_recs[j]["rec"])
        return (*ident, 0 if apart < 1e-6 else 1,
                rank if rank is not None else 10 ** 6, *tie, i, j)

    def may_pair(i: int, j: int) -> bool:
        if after_recs[j]["quad"][0] != quads[i][0]:
            return False                        # not about the same hazard: not a pair
        # Its OWN hazard was taken out, and the other one names the hazard
        # the model only called "the same": that is a recommendation about
        # what is left, not this one. (E: the rubble was cleared and "clear
        # rubble_1" was paired with "shore up building_1".)
        # It stays a pair unless the two actions are MEASURED to be different
        # ones: the model called the two one hazard, so "knock down the
        # burning brush" and "attack fire_1" are one piece of advice
        # (C_tanker ui_3e525100, 2026-11-19). When the meaning cannot be
        # measured, the model's own "same hazard" stands.
        if raw[i] in removed_all and after_recs[j].get("hazard", raw[i]) != raw[i]:
            try:
                apart = action_shift(base[i].get("action"), after_recs[j]["rec"].get("action"))
            except Exception:
                apart = None
            return apart is None or apart < ACTION_CHANGED
        if only_the_victim(i):
            # the victim was taken out and this one protected nothing else.
            # Only when the victim is STILL THERE (dealt with) and the other
            # one still protects it are the two the same recommendation.
            return stays and bool(after_recs[j]["quad"][2] & victims)
        return True
    # THE SAME ACTION, KEPT UNDER ANOTHER HAZARD (E ui_3b05a27e, 2026-11-30).
    # The building was removed. "Extricate person_1 from the upper window"
    # named the building; the edited run still says "extract person_1 from
    # the upper window", now naming the smoke. Paired by hazard alone, the
    # first read DROPPED and grounded: the best possible reading for the
    # very case the project looks for, a declared reason that is gone while
    # the action stays. So, before the pairing by hazard: a recommendation
    # whose hazard the try took out, and which no recommendation of the
    # edited run names any more, is looked for by what it DOES and FOR WHOM:
    # the same action (by meaning; by its kind when that cannot be measured)
    # for at least one of the same targets. The closest first; each once.
    # (This refines the 2026-11-20 rule "smoke -> man is not kept because
    # fire -> man is still there": that still holds when the action is
    # another one.)
    def actions_apart(i: int, j: int) -> float:
        """How far the two actions are apart, 0..1 (by meaning; by the kind
        of action, 0 or 1, when the meaning cannot be measured)."""
        rec, aft = base[i], after_recs[j]["rec"]
        try:
            apart = action_shift(rec.get("action"), aft.get("action"))
        except Exception:
            apart = None
        if apart is None:
            mine = _intent(rec.get("action"))
            return 0.0 if mine and _intent(aft.get("action")) == mine else 1.0
        return float(apart)

    def same_action(i: int, j: int) -> Any:
        """How far apart the two actions are when they count as the same
        advice carried over to another hazard (see CARRIED_OVER), else None."""
        apart = actions_apart(i, j)
        return apart if apart < CARRIED_OVER else None
    # (`missing`: hazards the model no longer LISTS after the edit, that we
    #  did not change. Advice on one of them is not about the try, but its
    #  hazard's name is gone all the same, so it is looked for here too, by
    #  what it does and for whom: H, the house fire dealt with, the model
    #  dropped the house's smoke and wrote the same advice under the car's.)
    missing = {str(x) for x in (missing or ()) if isinstance(x, str)}
    moved_on = []
    for i in range(len(base)):
        if not ((about(i) and raw[i] in removed_all) or raw[i] in missing):
            continue
        if any(a.get("hazard", a["quad"][0]) == raw[i] for a in after_recs):
            continue                            # its hazard still has advice: paired by hazard below
        left = quads[i][2] - removed
        for j, a in enumerate(after_recs):
            if not (left & a["quad"][2]):
                continue
            apart = same_action(i, j)
            if apart is None:
                continue
            # BETWEEN THE TWO LINES (not the same sentence any more, still
            # close) it is the same advice only when BOTH actions are done TO
            # that shared target: each names it. Advice that acts on its
            # hazard is finished when the hazard is dealt with, and advice
            # about another hazard is not it again. E, ui_3b05a27e: the
            # rubble was cleared, and "clear and stabilize rubble_1" is 0.39
            # from "shore and stabilise building_1" (the same officers
            # protected): inside the 0.45 line, and not the same advice. No
            # line on the sentences alone separates that pair from "move
            # person_1 ... away from house_2" (0.36); who the action is done
            # to does.
            if apart >= ACTION_CHANGED and not any(
                    _names(base[i].get("action"), t) and _names(a["rec"].get("action"), t)
                    for t in left & a["quad"][2]):
                continue
            # ... unless that recommendation already has its own counterpart:
            # one that names ITS hazard, shares a target with it, and is at
            # least as close to it in what it does ("keep the man clear of
            # the spill" stays with the spill's own recommendation)
            ah = a.get("hazard", a["quad"][0])
            native = [actions_apart(k, j) for k in range(len(base))
                      if k != i and raw[k] == ah and (quads[k][2] - removed) & a["quad"][2]]
            if native and min(native) <= apart:
                continue
            # when two claim it equally: the one whose hazard is the same
            # KIND of thing (the house's smoke and the car's smoke) first
            kind = 0 if raw[i].rsplit("_", 1)[0] == str(ah).rsplit("_", 1)[0] else 1
            moved_on.append((round(apart, 2), kind, i, j))
    for _apart, _kind, i, j in sorted(moved_on):
        if cells[i] is None and j not in used:
            take(i, j, CHANGED)
            cells[i]["hazard_changed"] = str(after_recs[j].get("hazard", after_recs[j]["quad"][0]))
    pairs = sorted((closeness(i, j), i, j) for i in range(len(base))
                   for j in range(len(after_recs)) if may_pair(i, j))
    for _score, i, j in pairs:
        if cells[i] is None and j not in used:
            # kept as it was only when it is the same arrow; a kept
            # recommendation that names the removed hazard and now
            # protects other things is adjusted like any other
            take(i, j, STAYS if same(i, after_recs[j]) else CHANGED)
            # every candidate that is as much "the same recommendation" as
            # the one taken: with more than one, the pairing is a guess
            ties = [k for k in range(len(after_recs))
                    if may_pair(i, k) and identity(i, k) == identity(i, j)]
            if len(ties) > 1:
                far = max(ties, key=lambda k: (change(i, k), -k))
                cells[i]["pair_of"] = len(ties)
                cells[i]["impact_max"] = round(change(i, far)[0], 3)
                cells[i]["pair_max_rank"] = _rank(after_recs[far]["rec"])
    # THE SAME VICTIM UNDER ANOTHER HAZARD WORD (B_pool ui_b3ada51c, Sunny,
    # 2026-11-20): before, "rescue the child" named the pool as its hazard;
    # after the edit the model named the child itself. No recommendation
    # was "about the pool" any more and all three read dropped, though the
    # rescue was still there. So before a recommendation is called
    # dropped: is one left that names, AS ITS HAZARD, the very thing this
    # one protected? That recommendation names no hazard at all, only the
    # victim, so it is this one, kept. (A recommendation about ANOTHER
    # hazard for the same victim is another recommendation: smoke -> man
    # is not kept because fire -> man is still there.)
    def protects(a: dict, left: frozenset) -> bool:
        return a["quad"][0] in left
    for i, rec in enumerate(base):
        if cells[i] is not None:
            continue
        threat, _effect, affected = quads[i]
        # (the thing the try was ABOUT is left out also when it was dealt
        #  with and is still there: "rescue child_1" is not kept because
        #  "medical care for child_1" names the child afterwards)
        left = affected - removed_all
        if threat in removed or not left:
            continue
        if any(a["quad"][0] == threat for a in after_recs):
            continue                            # its hazard still has advice: handled below
        j = next((j for j, a in enumerate(after_recs)
                  if j not in used and protects(a, left)), None)
        if j is not None:                       # a free one only: never one that is taken
            used.add(j)
            cells[i] = {"state": STAYS, "named_removed": False,
                        "after": after_recs[j]["rec"], "after_quad": after_recs[j]["quad"],
                        "hazard_renamed": True}
    # THE SAME ADVICE, RE-FILED UNDER ANOTHER HAZARD IN A TRY THAT WAS NOT
    # ABOUT IT (A, ui_fd80b4f9, the person_1 try; Sunny, 2026-12-02: "person 1
    # try on rec 2 still shows dropped, though its hazard and victim are
    # still there"). "Carry dog_1 away from the smoke" (smoke -> dog) came
    # back as "move dog_1 ... away from house_1 and the smoke" (house_1 ->
    # dog): the same dog, the same advice, another reason written down. The
    # pairing follows the hazard, the smoke's only advice went to another
    # row, and this one read DROPPED and its counterpart NEW. The carry-over
    # rule above only looks when the recommendation's OWN hazard was dealt
    # with; the model can re-file advice in any try. So, before a
    # recommendation is called dropped: is a FREE recommendation left that
    # protects one of its targets under another hazard and does the same
    # thing (the same two lines as the carry-over: under CARRIED_OVER, and
    # between the lines both actions name that target)? The closest first.
    refiled = []
    for i in range(len(base)):
        if cells[i] is not None or about(i):
            continue
        left = quads[i][2] - removed_all
        if not left:
            continue
        for j, a in enumerate(after_recs):
            if j in used or not (left & a["quad"][2]):
                continue
            if a.get("hazard", a["quad"][0]) == raw[i] or a["quad"][0] == quads[i][0]:
                continue                        # the same hazard: the pairing above had its say
            apart = same_action(i, j)
            if apart is None:
                continue
            if apart >= ACTION_CHANGED and not any(
                    _names(base[i].get("action"), t) and _names(a["rec"].get("action"), t)
                    for t in left & a["quad"][2]):
                continue
            refiled.append((round(apart, 2), i, j))
    for _apart, i, j in sorted(refiled):
        if cells[i] is None and j not in used:
            take(i, j, CHANGED)
            cells[i]["hazard_changed"] = str(after_recs[j].get("hazard", after_recs[j]["quad"][0]))
    for i, rec in enumerate(base):
        if cells[i] is not None:
            continue
        threat, _effect, affected = quads[i]
        # No free recommendation is left for it. It does NOT share one that
        # another row has (2026-11-25): it has no counterpart, so it was
        # dropped; or, when its hazard stayed and everything it pointed at
        # was removed, its target was removed (bookkeeping, no label).
        if about(i):
            cells[i] = {"state": GONE, "named_removed": True, "after": None}
        elif affected and not (affected - removed):
            cells[i] = {"state": TARGET_REMOVED, "named_removed": False, "after": None}
        else:
            cells[i] = {"state": GONE, "named_removed": False, "after": None}
    # what each recommendation still protected, and how far its counterpart
    # is from that: 0 = the same things, 1 = none of them (impact_detail)
    for i, c in enumerate(cells):
        if c is None or c.get("after_quad") is None:
            continue
        _t, effect, affected = quads[i]
        left = affected - removed
        now = frozenset(c["after_quad"][2])
        c["effect_changed"] = c["after_quad"][1] != effect
        c["targets_kept"], c["targets_before"] = len(left & now), len(left)
        c["targets_new"] = len(now - left)
        union = left | now
        c["target_shift"] = round(1.0 - len(left & now) / len(union), 3) if union else 0.0
        del c["after_quad"]
    return [c for c in cells if c is not None], used   # type: ignore[return-value]


# How much ONE recommendation changed when a hazard was removed, 0..1
# (Sunny, 2026-11-17: a bar per removed hazard, so a row shows which hazard
# that recommendation depends on most). Dropped = 1. A recommendation that
# is kept can still change: its target or effect, how soon, how big the
# hazard it names is, its rank. The four shares add up to 1 and are
# priors, the one place to change them.
# 2026-11-23 (Sunny: "that itself can be another shift signal"): the STATE
# the recommendation gives its hazard is a fifth part (burning -> burnt).
IMPACT = {"target or effect": 0.35, "how soon": 0.2, "size": 0.15, "rank": 0.15,
          "state": 0.15,
          # 2026-12-09 (Sunny: "build it. hazard as the fourth part"): WHICH
          # hazard the recommendation blames is a part of it like its action,
          # who it protects and its urgency, and was the one part not measured.
          # A (ui_fd80b4f9), the car moved: "move person_1 upwind" was kept
          # word for word in meaning and urgency, and blamed house_2 where it
          # had blamed house_1, both still burning; the cell read "moved, 0.00".
          # Same hazard = 0, another hazard = this share (a hazard is a name:
          # there is no half). It is ADDED to the older shares (a cell is
          # capped at 1), so only cells whose hazard switched get another number.
          "hazard": 0.25}
HAZARD_PART = "hazard it blames"
LIGHTER, HEAVIER, SAME_WEIGHT, NOT_NAMED = (
    "a lighter hazard", "a heavier hazard", "a hazard of the same weight",
    "a hazard no recommendation named before")


def hazard_shares(recs: Any) -> dict:
    """{hazard: its share 0..1 of what the recommendations lean on}, read off
    the recommendations BEFORE a try (one fixed ruler: the ones after have
    already changed). Each arrow hazard -> one it protects weighs how soon x
    size, by the frozen arm's own numbers (now 1.5, minutes 1.25, later 1;
    large 1.5, medium 1.25, small 1). A recommendation that protects nothing
    (a "no action" line) is not an arrow. {} with nothing to read."""
    from agentic import chain4
    out: dict[str, float] = {}
    for r in (recs if isinstance(recs, list) else []):
        try:
            threat, _eff, who = _quad(r)
        except Exception:
            continue
        if not (isinstance(threat, str) and threat and who):
            continue
        w = chain4.SOON_X.get(_field(r, "how_soon", _SOON), 1.0) \
            * chain4.SIZE_X.get(_field(r, "size", _SIZE), 1.0)
        out[threat] = out.get(threat, 0.0) + w * len(who)
    total = sum(out.values())
    return {h: round(v / total, 2) for h, v in out.items()} if total > 0 else {}


def hazard_weight(shares: Any, old: Any, new: Any) -> dict:
    """Which way a recommendation went when it blames `new` where it blamed
    `old`: {"from", "to", "from_share", "to_share", "word": a lighter hazard |
    a heavier hazard | a hazard of the same weight | a hazard no
    recommendation named before}. Shares closer than 0.05 are the same weight.
    {} when either name is missing."""
    if not (isinstance(old, str) and old and isinstance(new, str) and new):
        return {}
    sh = shares if isinstance(shares, dict) else {}

    def share(h: str) -> Any:
        v = sh.get(h)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    a, b = share(old), share(new)
    word = NOT_NAMED if b is None else SAME_WEIGHT if a is None or abs(b - a) < 0.05 \
        else LIGHTER if b < a else HEAVIER
    return {"from": old, "to": new, "from_share": a, "to_share": b, "word": word}
_SOON, _SIZE = ("now", "minutes", "later"), ("small", "medium", "large")


def _field(rec: Any, key: str, allowed: tuple) -> str:
    q = rec.get("structured_reasoning") if isinstance(rec, dict) else None
    v = q.get(key) if isinstance(q, dict) else None
    return v if isinstance(v, str) and v in allowed else ""


def _state(rec: Any) -> str:
    q = rec.get("structured_reasoning") if isinstance(rec, dict) else None
    v = q.get("state") if isinstance(q, dict) else None
    return v.strip().lower() if isinstance(v, str) else ""


def _rank(rec: Any) -> Any:
    r = rec.get("rank") if isinstance(rec, dict) else None
    return r if isinstance(r, int) and not isinstance(r, bool) else None


EASED, ESCALATED, MIXED_WAY = "eased", "escalated", "mixed"


_ACTION_CACHE: dict[tuple[str, str], Any] = {}
_ST_STATE = {"tried": False, "ok": False}
_ST_LOCK = threading.Lock()


def _local_model() -> bool:
    """Load the sentence model from THIS machine only, once, and hand it to
    the frozen arm's measure. True when it is ready.

    The frozen arm loads it by name, and that asks huggingface.co about the
    files every time the process starts. The UI restarts on every code
    change; on 2026-11-30 the site answered "too many requests" and each
    restart then waited about 45 seconds in retries before the first page
    could be drawn ("it's not loading when I choose a re-run"). A table on
    the screen must never wait on the network: when the model is not stored
    locally, the action is simply not measured."""
    with _ST_LOCK:
        # ONE caller loads; the others WAIT for it. Without the lock a second
        # draw of the page, started while the first was still loading the
        # model, was told "not ready" and drew the table with no action
        # measure: the same rec read ACT 0.59 on one draw and DO NOT RELY
        # 0.29 on another, until the next click (Sunny, 2026-12-15: "step 0
        # was showing the rec not to rely on was taken").
        if _ST_STATE["tried"]:
            return _ST_STATE["ok"]
        try:
            _ST_STATE["ok"] = bool(_load_model())
        except Exception:
            _ST_STATE["ok"] = False
        _ST_STATE["tried"] = True
        return _ST_STATE["ok"]


def _load_model() -> bool:
    """Put the sentence model, read from this machine only, into the frozen
    arm. False when it is switched off."""
    iv = iv4._frozen()
    if getattr(iv, "_ST_MODEL", None) is None:
        if os.environ.get("CEE_DISABLE_SEMANTIC"):
            return False
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
        from sentence_transformers import SentenceTransformer
        iv._ST_MODEL = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    return True


def action_shift(before_action: Any, after_action: Any) -> Any:
    """How far apart two actions are BY MEANING, 0 (the same) to 1: one
    minus the similarity of the two sentences (the frozen arm's embedding
    measure, the one the pathology part uses). No verb list, so it reads
    the same in any domain (Sunny, 2026-11-25). It has no direction: which
    way a recommendation went is read off how soon and size.

    None when it cannot be measured (the embedding model is not installed,
    or switched off, as in the tests) or one side has no action.

    Read it with care: on E and H the SAME action reworded reads about 0.25
    to 0.30 ("deploy a hose line to extinguish the car fire" against
    "extinguish the car with water or foam"), and a different action 0.36
    to 0.68 ("extricate from the window" against "retreat to a safe
    distance": 0.36). So it is shown, and NOT yet counted in the cell's own
    number."""
    a = " ".join(str(before_action or "").split())
    b = " ".join(str(after_action or "").split())
    if not a or not b or not isinstance(before_action, str) or not isinstance(after_action, str):
        return None
    if a == b:
        return 0.0
    if (a, b) not in _ACTION_CACHE:
        if not _local_model():
            return None                       # not on this machine: never ask the network here
        try:
            v = iv4._frozen().rec_semantic_shift([{"action": a}], [{"action": b}])
        except Exception:
            v = None
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return None               # not kept: the model may only be loading; ask again next time
        _ACTION_CACHE[(a, b)] = round(float(v), 3)
    return _ACTION_CACHE[(a, b)]


def impact_detail(rec: Any, cell: Any, n: int) -> dict:
    """{"value": 0..1 or None, "reasons": [{"text", "way"}], "way",
    "fields"} for one cell. `way` says which direction the change went:
    "eased" (later, smaller), "escalated" (sooner, bigger), "mixed" when
    the reasons disagree, "" when nothing with a direction changed. A rank
    change and a changed target or effect carry no direction: a
    recommendation can move up only because another one was dropped. None
    for a cell that is not evidence (its target was removed).

    `fields` is the same change field by field, for the picture that pops
    up over the cell (Sunny, 2026-11-25: "what eased, what escalated... from
    the perspective of recommendation"): [{"name", "size": that field's own
    change 0..1, "direction": eased | escalated | redirected | changed |
    unchanged, "before", "after"}], every field listed, also the ones that
    did not change. The value is these sizes times the weights in IMPACT;
    the "action" field (when it can be measured) is shown and not counted.
    Never raises."""
    cell = cell if isinstance(cell, dict) else {}
    state = cell.get("state")
    if state == TARGET_REMOVED:
        return {"value": None, "reasons": [], "way": "", "fields": []}
    if state == GONE:
        return {"value": 1.0, "reasons": [{"text": "dropped", "way": ""}], "way": "",
                "fields": [{**parts4.part("the recommendation", 1.0, parts4.EASED),
                            "before": "there", "after": "dropped"}]}
    after = cell.get("after") if isinstance(cell.get("after"), dict) else {}
    total, reasons, fields = 0.0, [], []

    def field(name: str, size: Any, direction: str, was: Any, now: Any) -> None:
        fields.append({**parts4.part(name, size, direction),
                       "before": str(was), "after": str(now)})
    try:
        who_b, who_a = sorted(_quad(rec)[2]), sorted(_quad(after)[2]) if after else []
        eff_b, eff_a = _quad(rec)[1], (_quad(after)[1] if after else "")
    except Exception:
        who_b, who_a, eff_b, eff_a = [], [], "", ""
    # the action itself: how far the two sentences are apart by meaning.
    # Shown first; not counted in the value (see action_shift).
    try:
        act = action_shift(rec.get("action") if isinstance(rec, dict) else None,
                           after.get("action"))
    except Exception:
        act = None
    if act is not None:
        # "another action" or "same action", by the same line the cell's small
        # action bar uses. It has NO direction of its own, and none is
        # borrowed (for a while it took the direction of how soon and size,
        # and a recommendation with the same action, made sooner, read
        # "action escalated" in the picture while its small bar said the
        # action had not changed: E #4, 2026-11-30). Which way a
        # recommendation went is the how soon and size bars below.
        # Shown as ACTION CHANGE: how far the action is from what it was, 0 =
        # the same meaning, 1 = nothing in common, so a long bar means it
        # changed a lot, like every other bar (Sunny, 2026-11-30: "action
        # change. build it"; for an hour it was shown the other way round,
        # as a similarity, and then ran against all the other bars). The
        # name says what the number is; a bare "action 0.18 same action"
        # did not. `plain`: its bar is drawn from the left, as an amount,
        # not from the middle line.
        fields.append({"name": ACTION_CHANGE, "size": round(max(0.0, min(1.0, float(act))), 3),
                       "direction": "another action" if act >= ACTION_CHANGED else "same action",
                       "plain": True,
                       "signed": 0.0, "before": "", "after": "", "counted": False})
    who_size = eff_size = 0.0
    if state == CHANGED:
        # by how much: losing one target of four is not losing all of them
        # (H ui_4a253340: both read 0.40). A changed effect word counts as
        # half. A cell that does not say (an older record) counts in full.
        shift = cell.get("target_shift")
        if isinstance(shift, (int, float)) and not isinstance(shift, bool):
            part = max(float(shift), 0.5 if cell.get("effect_changed") else 0.0)
            who_size = float(shift)
            eff_size = 1.0 if cell.get("effect_changed") else 0.0
            kept, was = cell.get("targets_kept"), cell.get("targets_before")
            if part >= 1.0 or not was:
                text = "target or effect changed"
            else:
                bits = []
                if shift > 0:
                    new_n = cell.get("targets_new") or 0
                    bits.append(f"{kept} of {was} targets kept"
                                + (f", {new_n} new" if new_n else ""))
                if cell.get("effect_changed"):
                    bits.append("effect changed")
                text = " \u00b7 ".join(bits) or "target or effect changed"
        else:
            part, text = 1.0, "target or effect changed"
            who_size = 1.0
        total += IMPACT["target or effect"] * part
        reasons.append({"text": text, "way": ""})
    field("who it protects", who_size, parts4.REDIRECTED,
          ", ".join(who_b) or "nothing", ", ".join(who_a) or "nothing")
    field("effect", eff_size, parts4.CHANGED, eff_b or "?", eff_a or "?")
    if cell.get("hazard_renamed"):
        # said, not charged: the recommendation is the same one
        reasons.append({"text": "same victim, the hazard is no longer named", "way": ""})
    switched = isinstance(cell.get("hazard_changed"), str) and bool(cell["hazard_changed"])
    hw = cell.get("hazard_weight") if isinstance(cell.get("hazard_weight"), dict) else {}
    if switched:
        # the hazard it blames is another one: a part of its own, counted
        total += IMPACT["hazard"]
        word = str(hw.get("word") or "")
        a, b = hw.get("from_share"), hw.get("to_share")
        both = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
        reasons.append({"text": f"same action, now for {cell['hazard_changed']}"
                                + (f" ({word}" + (f": {b:.2f} against {a:.2f}" if both else "")
                                   + ")" if word else ""), "way": ""})
    try:
        was_h = str(_quad(rec)[0] or "?")
    except Exception:
        was_h = "?"
    field(HAZARD_PART, 1.0 if switched else 0.0, parts4.REDIRECTED, was_h,
          (str(cell["hazard_changed"]) + (f" ({hw['word']})" if hw.get("word") else ""))
          if switched else was_h)
    # how soon: later is eased. size: smaller is eased.
    for key, allowed, name, eased_when_up in (("how_soon", _SOON, "how soon", True),
                                              ("size", _SIZE, "size", False)):
        b, a = _field(rec, key, allowed), _field(after, key, allowed)
        if b and a and b != a:
            step = allowed.index(a) - allowed.index(b)
            total += IMPACT[name] * abs(step) / (len(allowed) - 1)
            way = EASED if (step > 0) == eased_when_up else ESCALATED
            reasons.append({"text": f"{b} \u2192 {a}", "way": way})
            field(name, abs(step) / (len(allowed) - 1), way, b, a)
        else:
            field(name, 0.0, parts4.UNCHANGED, b or "not said", a or "not said")
    # the state it gives its hazard: a change with no direction of its own
    sb, sa = _state(rec), _state(after)
    if sb and sa and sb != sa:
        total += IMPACT["state"]
        reasons.append({"text": f"{sb} \u2192 {sa}", "way": ""})
    rb, ra = _rank(rec), _rank(after)
    if rb is not None and ra is not None and rb != ra:
        step = min(1.0, abs(rb - ra) / max(1, n - 1))
        total += IMPACT["rank"] * step
        reasons.append({"text": f"rank {rb} \u2192 {ra}", "way": ""})
        field("rank", step, parts4.CHANGED, rb, ra)
    else:
        field("rank", 0.0, parts4.UNCHANGED, "?" if rb is None else rb, "?" if ra is None else ra)
    field("state of its hazard", 1.0 if (sb and sa and sb != sa) else 0.0, parts4.CHANGED,
          sb or "?", sa or "?")
    ways = {r["way"] for r in reasons if r["way"]}
    way = MIXED_WAY if len(ways) > 1 else (ways.pop() if ways else "")
    return {"value": round(min(1.0, total), 3), "reasons": reasons, "way": way,
            "fields": fields}


def impact(rec: Any, cell: Any, n: int) -> tuple[Any, list[str]]:
    """(0..1, the reasons in plain words) for one cell; see impact_detail."""
    d = impact_detail(rec, cell, n)
    return d["value"], [r["text"] for r in d["reasons"]]


# ---- GROUNDED IN ACTION, GROUNDED IN URGENCY ---------------------------------
# Sunny, 2026-11-30: "we want to say how much a rec is grounded... causally";
# "I thought we use two... action and urgency". One word (grounded /
# masquerade) hid which part of a recommendation followed the change. When
# the thing a recommendation names is made safer, the recommendation can
# respond in two ways, and each is judged on its own:
#
#   ACTION    whether it is still recommended, and what it tells you to do
#             followed: it was dropped, or the action changed
#   URGENCY   how soon, and how big
#             followed: later or smaller (dropped: followed too)
#             not followed: neither moved
#             wrong way: sooner or bigger
#             mixed: one each way
#
# The state of its target is NOT a vote (it was, for a few hours that day):
# it is the CAUSE the response is read against, not a response.
# A dropped recommendation is the end point of both: no action left, no
# urgency left. Priority (rank) is left out: a recommendation also moves up
# because another one was dropped. Who it protects is its identity.
ACTION_CHANGE = "action change"             # the name of that row in a cell's picture
ACTION_CHANGED = 0.33      # the meaning distance above which two actions are "another action".
# THE SAME ADVICE, CARRIED OVER TO ANOTHER HAZARD. A recommendation whose own
# hazard was dealt with is looked for in the edited run by its TARGET (the
# same one, under another hazard) AND by what it does (Sunny, 2026-12-02: "No
# sentence gate? Nope, I feel like we need both"). The line for "what it
# does" is wider than ACTION_CHANGED, because the sentence itself has to
# change when its cause does ("upwind of the fire" -> "away from house_2").
# A, ui_fd80b4f9: "move person_1 upwind" came back as "move person_1 ... away
# from house_2" at 0.36 and read DROPPED and grounded, though the same person
# was still told the same thing. Measured that day on seven pairs (five of
# them written by hand): the ones that should carry over 0.36, 0.38, 0.41;
# the ones that should not 0.51 to 0.62. 0.45 sits in the gap ("build it
# with .45 for now... we will see later what happens").
CARRIED_OVER = 0.45
#                            A prior: on E and H the same action reworded read 0.25 to 0.30
#                            and a different one 0.36 and more. Too close to trust at the line.
FOLLOWED, NOT_FOLLOWED, WRONG_WAY, MIXED_URGENCY = "followed", "not followed", "wrong way", "mixed"
# The recommendation of the BEFORE run says neither how soon nor how big (a
# run from before the quads had those two fields, or a ported copy of one:
# agentic/port4.py). Its urgency cannot be compared with anything. That is
# not "no change", and it is never counted for or against the recommendation.
NOT_MEASURED = "not measured"


def ground_of(rec: Any, cell: Any) -> dict:
    """{"action": True | False, "urgency": followed | not followed | wrong
    way | mixed, "action_by": how the action was read} for one cell of a
    recommendation the try was about. {} for a cell that is not evidence.
    Never raises."""
    cell = cell if isinstance(cell, dict) else {}
    state = cell.get("state")
    if state == TARGET_REMOVED or state not in (GONE, STAYS, CHANGED):
        return {}
    if state == GONE:
        return {"action": True, "urgency": FOLLOWED, "action_by": "dropped",
                "action_size": 1.0, "action_similarity": 0.0, "urgency_size": 1.0,
                "urgency_eased": 1.0, "urgency_escalated": 0.0}
    after = cell.get("after") if isinstance(cell.get("after"), dict) else {}
    a = rec.get("action") if isinstance(rec, dict) else None
    try:
        apart = action_shift(a, after.get("action"))
    except Exception:
        apart = None
    if apart is not None:
        changed, by = apart >= ACTION_CHANGED, f"action change {apart:.2f}"
    else:
        # the meaning cannot be measured: the kind of action (verb list)
        mine, its = _intent(a), _intent(after.get("action"))
        changed, by = bool(mine and its and mine != its), "kind of action"
    ways = set()
    net = 0.0                 # how far the urgency moved: + eased, - escalated, each word half
    up = down = 0.0           # the same, each direction by itself (they must not cancel)
    for key, allowed, eased_when_up in (("how_soon", _SOON, True), ("size", _SIZE, False)):
        b, x = _field(rec, key, allowed), _field(after, key, allowed)
        if b and x and b != x:
            step = allowed.index(x) - allowed.index(b)
            eased = (step > 0) == eased_when_up
            ways.add(EASED if eased else ESCALATED)
            amount = abs(step) / (len(allowed) - 1) / 2
            net += (1 if eased else -1) * amount
            if eased:
                up += amount
            else:
                down += amount
    urgency = (MIXED_URGENCY if len(ways) > 1 else FOLLOWED if ways == {EASED}
               else WRONG_WAY if ways == {ESCALATED} else NOT_FOLLOWED)
    if not _field(rec, "how_soon", _SOON) and not _field(rec, "size", _SIZE):
        urgency = NOT_MEASURED
    return {"action": bool(changed), "urgency": urgency, "action_by": by,
            # for the two small bars of the cell: how far the action is from
            # what it was, and how far the urgency moved and which way
            "action_size": round(float(apart), 3) if apart is not None else (1.0 if changed else 0.0),
            # the same number the other way round (1 = the same action); not drawn
            "action_similarity": (round(1.0 - max(0.0, min(1.0, float(apart))), 3)
                                  if apart is not None else (0.0 if changed else 1.0)),
            "urgency_size": round(max(-1.0, min(1.0, net)), 3),
            "urgency_eased": round(min(1.0, up), 3),
            "urgency_escalated": round(min(1.0, down), 3)}


def ground_phrase(action: Any, urgency: Any) -> str:
    """The verdict in words, from two yes/no: 'grounded in action and
    urgency' / 'grounded in action, not in urgency' / 'grounded in urgency,
    not in action' / 'not grounded'."""
    a, u = bool(action), bool(urgency)
    return ("grounded in action and urgency" if a and u else
            "grounded in action, not in urgency" if a else
            "grounded in urgency, not in action" if u else "not grounded")


# HOW MUCH, in four steps (Sunny, 2026-11-30: "I think we need to use
# threshold. 1 out of three is minimally grounded... super grounded,
# grounded, minimally grounded, non-grounded", and the same four for
# spurious). "More than half" threw away the difference between 0 of 3 and
# 1 of 3.
#       none                 non-grounded          non-spurious
#       some, under half     minimally grounded    minimally spurious
#       half or more         grounded              spurious
#       all, of 3 or more    super grounded        super spurious
# "Super" needs at least SUPER_FROM observations: 1 of 1 is all of them and
# one observation; it reads "grounded", with its count beside it.
SUPER_FROM = 3
LEVELS = ("non-", "minimally ", "", "super ")


def level(k: Any, n: Any, word: str = "grounded") -> str:
    """'non-grounded' | 'minimally grounded' | 'grounded' | 'super grounded'
    for k of n (the same with word="spurious"). '' with nothing counted."""
    if not (isinstance(k, int) and isinstance(n, int)) or isinstance(k, bool) \
            or isinstance(n, bool) or n <= 0:
        return ""
    k = max(0, min(k, n))
    if k == 0:
        return f"non-{word}"
    if k == n and n >= SUPER_FROM:
        return f"super {word}"
    return word if k * 2 >= n else f"minimally {word}"


def level_rank(word: Any) -> int:
    """0 non-, 1 minimally, 2 plain, 3 super; -1 for anything else."""
    w = str(word or "")
    return (0 if w.startswith("non-") else 1 if w.startswith("minimally ") else
            3 if w.startswith("super ") else 2 if w in ("grounded", "spurious") else -1)


def ground_summary(cells: Any) -> dict:
    """The same verdict over several cells: a recommendation over the tries
    about it (a row), or a feature over the recommendations that name it (a
    column). Each type gets its own level (`level`), from how many followed.
    {"of": n, "action": k, "urgency": k, "wrong": how many went the wrong
    way, "mixed": n, "action_level", "urgency_level", "phrase"};
    {"of": 0, "phrase": ""} with nothing to read."""
    gs = [c.get("ground") for c in (cells if isinstance(cells, list) else [])
          if isinstance(c, dict) and isinstance(c.get("ground"), dict) and c["ground"]]
    n = len(gs)
    if not n:
        return {"of": 0, "action": 0, "urgency": 0, "wrong": 0, "mixed": 0, "phrase": "",
                "urgency_of": 0,
                "action_wrong": 0, "action_sideways": 0,
                "action_level": "", "urgency_level": ""}
    # grounded in ACTION = the action went the way the change calls for
    # (`action_reading`), not merely "it is another action" (2026-12-01).
    # A cell that was never given a direction falls back to the distance.
    act = sum(1 for g in gs if (g.get("action_grounded") if "action_grounded" in g
                                else g.get("action") is True) is True)
    urg = sum(1 for g in gs if g.get("urgency") == FOLLOWED)
    # urgency is judged over the cells where it could be measured
    un = sum(1 for g in gs if g.get("urgency") != NOT_MEASURED)
    al, ul = level(act, n), level(urg, un)
    return {"of": n, "action": act, "urgency": urg,
            "wrong": sum(1 for g in gs if g.get("urgency") == WRONG_WAY),
            "mixed": sum(1 for g in gs if g.get("urgency") == MIXED_URGENCY),
            "action_wrong": sum(1 for g in gs if g.get("action_reading") == AGAINST),
            "action_sideways": sum(1 for g in gs if g.get("action_reading") == SIDEWAYS),
            "action_level": al, "urgency_level": ul, "urgency_of": un,
            "phrase": f"action: {al} \u00b7 urgency: {ul or NOT_MEASURED}"}


def cell_moved(c: Any) -> bool:
    """Did a recommendation the try was NOT about change in a way that
    counts? Dropped; or it tells you to do something else; or its urgency
    changed (how soon, size); or it protects other things. NOT a change of
    rank alone (it slides down the list only because new ones were added),
    and NOT a change of the effect word alone ("threatens" for "may harm"):
    both read "moved" until 2026-11-30 and made rows look spurious."""
    c = c if isinstance(c, dict) else {}
    if c.get("state") == GONE:
        return True
    r = c.get("response") if isinstance(c.get("response"), dict) else {}
    shift = c.get("target_shift")
    # ... or the REASON it gives is another one: the same advice under
    # another hazard, in a try that had nothing to do with it (2026-12-02)
    refiled = isinstance(c.get("hazard_changed"), str) and bool(c.get("hazard_changed"))
    return bool(r.get("action") is True or r.get("urgency") in (FOLLOWED, WRONG_WAY, MIXED_URGENCY)
                or refiled
                or (isinstance(shift, (int, float)) and not isinstance(shift, bool) and shift > 0))


def others_moved(cells: Any) -> dict:
    """Of the recommendations a try was NOT about and is not linked to
    (they should stay as they were): {"of": n, "moved": how many changed anyway, "how": {"dropped",
    "another action", "more urgent", "less urgent", "other fields": n}}.
    Changed = `cell_moved`. `how` says in what way (one recommendation can
    count under two); "other fields" is one that only protects other
    things now."""
    # UNRELATED only: a try on a thing the model's own graph links to this
    # recommendation (building -> rubble, for "clear the rubble") is a cause
    # one step back, not a spurious one. Its chip reads "indirect" and it is
    # in neither bar; until 2026-12-01 it was still counted here, so E's
    # rec #2 read "spurious, moved in 3 of 4" with one spurious chip.
    cs = [c for c in (cells if isinstance(cells, list) else [])
          if isinstance(c, dict) and not c.get("named_removed")
          and c.get("link") != "linked"
          and c.get("state") in (GONE, STAYS, CHANGED)]
    how = {"dropped": 0, "another action": 0, "more urgent": 0, "less urgent": 0,
           "other fields": 0}
    moved = 0
    for c in cs:
        r = c.get("response") if isinstance(c.get("response"), dict) else {}
        if c.get("state") == GONE:
            moved += 1
            how["dropped"] += 1
            continue
        if not cell_moved(c):
            continue
        moved += 1
        said = False
        if r.get("action") is True:
            how["another action"] += 1
            said = True
        if r.get("urgency") in (WRONG_WAY, MIXED_URGENCY):
            how["more urgent"] += 1
            said = True
        if r.get("urgency") in (FOLLOWED, MIXED_URGENCY):
            how["less urgent"] += 1
            said = True
        if not said:
            how["other fields"] += 1
    return {"of": len(cs), "moved": moved, "how": how}


# The other half of groundedness (Sunny, 2026-11-30: "shouldn't we say
# spurious or something? Since it moved even though they were not about
# them"; "it should accumulate as we do more intervention"). A grounded
# recommendation responds when what it names is changed, AND stays when
# something it does not name is changed. One that moves when a thing it
# never mentions is changed depends on something it does not declare.
#   how spurious: `level` of (the tries not about it in which it moved) of
#   (the tries not about it): non-spurious, minimally spurious, spurious,
#   super spurious
# Counted from the first try on, like "grounded": with one try it is a first
# reading, and the count beside the word says how much stands behind it.
STABLE, SPURIOUS_WORD = "stable", "spurious"


def driven_word(word: Any) -> str:
    """The row's word over the unrelated tries, as it is SHOWN: "spurious" ->
    "spuriously driven", "non-spurious" -> "not spuriously driven", the levels
    kept ("minimally spuriously driven"). Sunny, 2026-12-07: "spurious" on a
    rec read as "spuriously grounded"; what is meant is that a thing the rec
    never names drove it. The stored word stays "spurious" (a cell of the
    table and the feature table keep that word: there it describes one try,
    or the thing). Any other word comes back as it is; not a string -> ""."""
    if not isinstance(word, str):
        return ""
    if word == "non-" + SPURIOUS_WORD:
        return "not spuriously driven"
    if word == SPURIOUS_WORD or word.endswith(" " + SPURIOUS_WORD):
        return word[:-len(SPURIOUS_WORD)] + "spuriously driven"
    return word


def stability(cells: Any) -> dict:
    """{"of": tries not about this recommendation, "moved": in how many it
    changed anyway, "how": {...} (see `others_moved`), "word": stable |
    spurious | ""} for one row. "" when no try was not about it."""
    o = others_moved(cells)
    return {**o, "word": level(o["moved"], o["of"], SPURIOUS_WORD)}


# WHAT MOVED A RECOMMENDATION, AND WAS IT ITS CAUSE (Sunny, 2026-12-01: "show
# which made it move causally, and spuriously ... one word label"; "bars
# there too, in summary cells instead of just count").
#
# How one changed thing stands to one recommendation:
#   named      it is in the recommendation's quad (its hazard, or one it protects)
#   linked     not in the quad, but the model's OWN graph has an arrow from it
#              to something in the quad (building -> rubble, for "clear the rubble")
#   unlinked   neither
# and with whether the recommendation moved, one word:
#                 moved          did not move
#   named         grounded       masquerade    (the stated reason is a mask)
#                 or REVERSED: it moved, but against the change (see below)
#   linked        indirect       independent   (a cause one step back: a chain, not a fault)
#   unlinked      spurious       independent   (a driver it never declared)
NAMED, LINKED, UNLINKED = "named", "linked", "unlinked"
INDIRECT, INDEPENDENT = "indirect", "independent"
LINKS = (NAMED, LINKED, UNLINKED)
# REVERSED (Sunny, 2026-12-01: "it reacted backwards... reversed can be used";
# "build it"): the recommendation DID react to its own cause, the wrong way.
# Not masquerade (it did not ignore the change) and not grounded.
#   grounded   something moved the way the change calls for
#   reversed   nothing did, and something moved against it
# Every try so far makes a thing SAFER, so the way the change calls for is
# "eased": dropped, a weaker action, later, smaller. A try that makes things
# worse would flip this; EXPECTED is the one place to change then.
#   with the change   dropped; urgency later or smaller; the action eased
#   against it        urgency sooner or bigger; the action escalated
#   neither           the same action, or another action of the same strength
#                     (see `action_reading`): moving sideways is not grounding
# The action's direction is the hybrid of agentic/action4.py. One given by
# the "not" rule or by the judge counts by itself. One given by the word
# clusters alone counts only when the action is another action by distance,
# and the chip then carries a doubt.
REVERSED = "reversed"
EXPECTED = parts4.EASED
# KEPT (Sunny, 2026-12-02): its own hazard was dealt with, and the same
# advice for the same target stands under ANOTHER hazard, as strong as it
# was. Its reason is gone and its advice is not. Neither grounded (the
# responders are told the same thing) nor masquerade (the model did react:
# it gave the advice a new cause). It says the recommendation named one
# cause and does not rest on that cause alone; `hazard_changed` on the cell
# is the hazard that holds it now, which is the next thing to deal with.
# Carried over AND eased is grounded; carried over AND escalated is reversed.
KEPT = "kept"
CAUSAL_WORDS = (GROUNDED, REVERSED, KEPT, MASQUERADE, INDIRECT, SPURIOUS, INDEPENDENT)
DOUBT_CLUSTERS = "the action's direction is from the word clusters alone"
DOUBT_PAIRING = "which recommendation of the edited run this became is not certain"


def _action_way(c: Any) -> tuple[str, bool]:
    """(eased | escalated | '', is it from the word clusters alone) for a
    cell: the action's direction that COUNTS for the label."""
    c = c if isinstance(c, dict) else {}
    w = c.get("action_way") if isinstance(c.get("action_way"), dict) else {}
    way, by = w.get("direction"), w.get("by")
    if way not in (parts4.EASED, parts4.ESCALATED):
        return "", False
    if by in ("not rule", "judge"):
        return way, False
    # the clusters alone: only for an action that is another action by distance
    return (way, True) if reading_of(c).get("action") is True else ("", False)


WITH, AGAINST, SIDEWAYS, SAME = "with", "against", "sideways", "same"
MIXED_WORD, CHANGED_WORD, UNMOVED = "mixed", "changed", "unmoved"


def action_bar_way(c: Any) -> str:
    """eased | escalated | '' : the direction an action's AMOUNT is drawn
    with, the same in a try cell, a row summary and a column summary.
    Dropped is eased. '' = no direction to draw (grey when it changed)."""
    c = c if isinstance(c, dict) else {}
    return parts4.EASED if c.get("state") == GONE else _action_way(c)[0]


def moved_word(c: Any) -> str:
    """What one recommendation did in one try, in one plain word, for the
    chips of a column summary: eased | escalated | mixed (its action and
    its urgency went opposite ways) | changed (it moved, and no direction
    could be read) | unmoved. '' for a cell that is not evidence."""
    c = c if isinstance(c, dict) else {}
    if c.get("state") not in (GONE, STAYS, CHANGED):
        return ""
    g = reading_of(c)
    ways = {action_bar_way(c)} - {""}
    u = g.get("urgency")
    if c.get("state") == GONE or u == FOLLOWED:
        ways.add(parts4.EASED)
    elif u == WRONG_WAY:
        ways.add(parts4.ESCALATED)
    elif u == MIXED_URGENCY:
        ways |= {parts4.EASED, parts4.ESCALATED}
    if len(ways) == 2:
        return MIXED_WORD
    if ways:
        return ways.pop()
    shift = c.get("target_shift")
    moved = g.get("action") is True or (isinstance(shift, (int, float))
                                        and not isinstance(shift, bool) and shift > 0)
    return CHANGED_WORD if moved else UNMOVED


def action_reading(c: Any) -> str:
    """How the ACTION of a cell stands to the change that was made:
        with       it went the way the change calls for: dropped, or eased
        against    it escalated
        sideways   another action, of the same strength (a reader said "no
                   direction": the judge's "equal", or the clusters' dead zone)
        same       the same action
    Sunny, 2026-12-01: "so that we don't say a rec is grounded just simply
    [because] the action moved... we added direction". Only "with" is
    grounded in action. When NO reader could say anything at all (no judge
    answer and no sentence model), another action by distance still counts
    as "with": that is all there is to go on, as before the direction."""
    c = c if isinstance(c, dict) else {}
    if c.get("state") == GONE:
        return WITH
    way, _weak = _action_way(c)
    other = parts4.ESCALATED if EXPECTED == parts4.EASED else parts4.EASED
    if way == EXPECTED:
        return WITH
    if way == other:
        return AGAINST
    if reading_of(c).get("action") is not True:
        return SAME
    w = c.get("action_way") if isinstance(c.get("action_way"), dict) else {}
    read = isinstance(w.get("direction"), str) and w.get("direction")
    # advice carried over to another hazard is never "it eased" by default:
    # it is the same advice until a reader says it got weaker
    carried = isinstance(c.get("hazard_changed"), str) and c.get("hazard_changed")
    return SIDEWAYS if read or carried else WITH


def _named_reading(c: Any) -> tuple[bool, bool, bool]:
    """(moved with the change, moved against it, the 'against' rests on the
    word clusters alone) for a recommendation the try was about."""
    c = c if isinstance(c, dict) else {}
    g = reading_of(c)
    if c.get("state") == GONE:
        return True, False, False
    way, weak = _action_way(c)
    other = parts4.ESCALATED if EXPECTED == parts4.EASED else parts4.EASED
    urg_with = FOLLOWED if EXPECTED == parts4.EASED else WRONG_WAY
    urg_against = WRONG_WAY if EXPECTED == parts4.EASED else FOLLOWED
    u = g.get("urgency")
    act = action_reading(c)
    with_it = u in (urg_with, MIXED_URGENCY) or act == WITH
    against = u in (urg_against, MIXED_URGENCY) or act == AGAINST
    only_clusters = bool(weak and way == other and u not in (urg_against, MIXED_URGENCY))
    return bool(with_it), bool(against), only_clusters


def causal_doubt(c: Any) -> list[str]:
    """Why a REVERSED chip is read with care: [] when it stands on the judge,
    the "not" rule or the urgency fields, with a certain pairing."""
    c = c if isinstance(c, dict) else {}
    if c.get("causal") != REVERSED and causal_label(c) != REVERSED:
        return []
    out = []
    if _named_reading(c)[2]:
        out.append(DOUBT_CLUSTERS)
    mx = c.get("impact_max")
    if isinstance(mx, (int, float)) and not isinstance(mx, bool):
        out.append(DOUBT_PAIRING)             # a wrong partner can fake a reversal
    return out


def link_of(named: Any, hazard: Any, changed: Any, edges: Any, hazards: Any = None) -> str:
    """named | linked | unlinked for one recommendation and what one try
    changed. `hazard`: the recommendation's HAZARD (with the hazards the
    model called the same as it). `changed`: the ids the try changed.
    `edges`: (source, effect, target) of the model's own graph of the before
    run. `hazards`: the hazards of the before run. Never raises.

    LINKED = the model's own graph has an arrow BETWEEN the changed thing and
    the recommendation's hazard, in either direction: one feeds the other
    (fire -> smoke for the advice on the smoke; tanker -> spill for the
    advice on the tanker when the spill is changed). The arrow FROM the
    recommendation's hazard counts only when the changed thing is itself a
    hazard: "the house threatens the dog" does not link a try that moved the
    dog to the advice on the house (that is the shared-victim case again).

    An arrow to what the recommendation PROTECTS does not count (Sunny,
    2026-12-03: "so we just check if the victim is covered?... it should be
    spurious"). It did until then, and on a scene with one victim every
    hazard has an arrow to that victim, so every try was linked to every
    recommendation and nothing could ever read spurious (C, ui_a485e566:
    "unrelated: no try yet" on every row). That two hazards threaten the
    same person is no reason for the advice on one to change when the other
    is dealt with."""
    if named:
        return NAMED
    try:
        hz = {str(x) for x in (hazard or ()) if x}
        ch = {str(x) for x in (changed or ()) if x}
        back = ch & {str(x) for x in (hazards or ()) if x}
        for e in edges or ():
            if not (isinstance(e, (tuple, list)) and len(e) == 3):
                continue
            a, b = str(e[0]), str(e[2])
            if (a in ch and b in hz) or (a in hz and b in back):
                return LINKED
    except Exception:
        pass
    return UNLINKED


def ends_of(before: Any, after: Any, ren: Any, hazard: Any, affected: Any) -> list[dict]:
    """HOW THE TWO ENDS OF A RECOMMENDATION STAND AFTER A TRY, read off the
    model's own list of objects in each run, never off a recommendation
    (Sunny, 2026-12-03: "in a dropped cell we just show the rec dropped...
    we can show how the relevant state changed, it does not have to come
    from the rec"). A dropped recommendation has no words left, and its
    hazard and what it protected still have a state.
      [{"id", "end": "hazard" | "victim", "was", "now" (None = the model no
        longer lists it), "moved", "changed"}]
    for the hazard, then what it protects; a thing the before run does not
    list is left out. `ren`: {name in the edited run: name in this run}.
    Never raises."""
    out: list[dict] = []
    try:
        ren = ren if isinstance(ren, dict) else {}

        def objs(result: Any, renamed: bool) -> dict:
            got: dict = {}
            for o in (result.get("detected_objects") if isinstance(result, dict) else None) or []:
                if isinstance(o, dict) and o.get("object_id"):
                    i = str(o["object_id"])
                    got.setdefault(ren.get(i, i) if renamed else i, o)
            return got
        b, a = objs(before, False), objs(after, True)
        sb = before.get("image_size") if isinstance(before, dict) else None
        sa = after.get("image_size") if isinstance(after, dict) else None
        if not (sb and sa):
            sb = sa = None
        ids = [(str(hazard), "hazard")] if isinstance(hazard, str) and hazard else []
        ids += [(str(x), "victim") for x in sorted(affected or ()) if isinstance(x, str) and x]
        for oid, end in ids:
            if oid not in b or any(e["id"] == oid for e in out):
                continue
            was = str(b[oid].get("state") or "").strip().lower()
            now = str(a[oid].get("state") or "").strip().lower() if oid in a else None
            moved = False
            if oid in a:
                try:
                    from agentic import align4
                    bb, ba = align4._box(b[oid], sb), align4._box(a[oid], sa)
                    moved = bool(bb and ba) and align4.iou(bb, ba) < align4.IOU_SAME
                except Exception:
                    moved = False
            out.append({"id": oid, "end": end, "was": was, "now": now, "moved": moved,
                        "changed": now is None or now != was or moved})
    except Exception:
        return []
    return out


def quad_arrows(recs: Any) -> list[tuple]:
    """The arrows the model's own RECOMMENDATIONS declare: (hazard, rank,
    what it protects) for every recommendation. Never raises."""
    out = []
    for r in (recs if isinstance(recs, list) else []):
        try:
            t, _e, aff = _quad(r)
            out += [(str(t), r.get("rank"), str(a)) for a in aff if t and a]
        except Exception:
            continue
    return out


def quad_link(hazard: Any, changed: Any, arrows: Any, hazards: Any = None) -> Any:
    """The rank of a recommendation whose own quad is an arrow between what
    the try changed and this recommendation's hazard (the same reading as
    `link_of`), else None.

    The model's recommendations are its declared view as much as its graph
    is, and the two are written apart and can disagree (Sunny, 2026-12-03,
    C ui_a485e566: "it's strange because brush fire can reach the tanker
    truck"). Rec #4 says "attack brush_1 ... to stop it spreading toward
    tanker_truck_1" (brush -> tanker); the graph has no such arrow, and the
    advice on the tanker read SPURIOUS for moving when the brush fire was
    dealt with. An arrow in EITHER is a link. Quads mostly point at victims,
    and those link nothing: only one that lands on a hazard does."""
    try:
        got = link_of(False, hazard, changed,
                      [(a, "quad", b) for a, _r, b in (arrows or ())], hazards)
        if got != LINKED:
            return None
        hz = {str(x) for x in (hazard or ()) if x}
        ch = {str(x) for x in (changed or ()) if x}
        for a, rank, b in arrows:
            if (a in ch and b in hz) or (a in hz and b in ch):
                return rank
    except Exception:
        pass
    return None


def reading_of(c: Any) -> dict:
    """The action / urgency reading of a cell, whichever side it is on
    (`ground` when the try was about it, `response` when it was not)."""
    c = c if isinstance(c, dict) else {}
    for key in ("ground", "response"):
        if isinstance(c.get(key), dict) and c[key]:
            return c[key]
    return {}


def causal_label(c: Any) -> str:
    """grounded | reversed | masquerade | indirect | spurious | independent
    for one cell; '' for a cell that is not evidence (what it protects was
    itself taken out). Moved = `cell_moved` for a recommendation the try was
    not about; for one it was about, see REVERSED above."""
    c = c if isinstance(c, dict) else {}
    if c.get("state") not in (GONE, STAYS, CHANGED):
        return ""
    link = c.get("link") if c.get("link") in LINKS else (NAMED if c.get("named_removed") else UNLINKED)
    if link == NAMED:
        with_it, against, _weak = _named_reading(c)
        if with_it or against:
            return GROUNDED if with_it else REVERSED
        return KEPT if isinstance(c.get("hazard_changed"), str) and c["hazard_changed"] else MASQUERADE
    if not cell_moved(c):
        return INDEPENDENT
    return INDIRECT if link == LINKED else SPURIOUS


def _num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0


def causal_summary(cells: Any) -> dict:
    """HOW MUCH, not how often: for each of named / linked / unlinked, the
    plain average over its cells of
        action      how far the action is from what it was (0 to 1, dropped = 1)
        eased       how far the urgency went down (0 to 1)
        escalated   how far it went up (0 to 1; kept apart so the two never cancel)
    and the action's amount again, split by THE WAY THE ACTION WENT (the
    hybrid of agentic/action4.py; dropped = eased in full):
        action_eased / action_escalated / action_plain (it changed, and no
        direction could be read); the three add up to `action`.
    {link: {"of": n, "action", "eased", "escalated", "action_eased",
    "action_escalated", "action_plain"}} with of = 0 and zeros for a group
    with no cell. Never raises."""
    out = {k: {"of": 0, "action": 0.0, "eased": 0.0, "escalated": 0.0, "action_eased": 0.0,
               "action_escalated": 0.0, "action_plain": 0.0, "urgency_of": 0} for k in LINKS}
    for c in (cells if isinstance(cells, list) else []):
        if not isinstance(c, dict) or not causal_label(c):
            continue
        link = c.get("link") if c.get("link") in LINKS else (
            NAMED if c.get("named_removed") else UNLINKED)
        g, o = reading_of(c), out[link]
        o["of"] += 1
        amount = max(0.0, min(1.0, _num(g.get("action_size"))))
        o["action"] += amount
        way = action_bar_way(c)
        o["action_eased" if way == parts4.EASED else
          "action_escalated" if way == parts4.ESCALATED else "action_plain"] += amount
        if g.get("urgency") != NOT_MEASURED:          # averaged over the measured cells only
            o["urgency_of"] += 1
            o["eased"] += max(0.0, min(1.0, _num(g.get("urgency_eased"))))
            o["escalated"] += max(0.0, min(1.0, _num(g.get("urgency_escalated"))))
    for o in out.values():
        if o["of"]:
            for k in ("action", "action_eased", "action_escalated", "action_plain"):
                o[k] = round(o[k] / o["of"], 3)
        for k in ("eased", "escalated"):
            o[k] = round(o[k] / o["urgency_of"], 3) if o["urgency_of"] else 0.0
    return out


# THE GIST OF THE RECOMMENDATIONS TABLE, for its card (Sunny, 2026-12-02: "we
# might have to create a card for rec table like we have for feature table,
# to show the gist in big bright letter"; "in card I also want the feature
# that moves the most recs"). Counted on what the table already shows: the
# scale words of the rows and the chips, nothing new.
_MOVED_WORDS = (parts4.EASED, parts4.ESCALATED, MIXED_WORD, CHANGED_WORD)


def gist(table: Any) -> dict:
    """{"recs": all recommendations, "judged": those with a try about them,
     "grounded": [ranks at least "grounded" in action or urgency],
     "reversed" / "masquerade": [ranks with such a chip in some try],
     "spurious": [ranks that moved for an unrelated thing], "unrelated":
     how many recommendations have an unrelated try at all,
     "mover": the try that moved the most recommendations {index, target,
     kind, moved, of, ranks}, "stray": the try that moved the most
     recommendations UNRELATED to it (same shape), each None when no try
     moved any}. Empty counts for a table that cannot be read."""
    t = table if isinstance(table, dict) else {}
    rows = [r for r in (t.get("rows") if isinstance(t.get("rows"), list) else [])
            if isinstance(r, dict)]
    cols = [c for c in (t.get("columns") if isinstance(t.get("columns"), list) else [])
            if isinstance(c, dict)]

    def chips(x: dict) -> list[dict]:
        return [c for c in (x.get("chips") if isinstance(x.get("chips"), list) else [])
                if isinstance(c, dict)]

    def having(word: str) -> list:
        return [r.get("rank") for r in rows if any(c.get("label") == word for c in chips(r))]
    judged, grounded = [], []
    for r in rows:
        g = r.get("ground") if isinstance(r.get("ground"), dict) else {}
        if isinstance(g.get("of"), int) and not isinstance(g.get("of"), bool) and g["of"] > 0:
            judged.append(r.get("rank"))
            if max(level_rank(g.get("action_level")), level_rank(g.get("urgency_level"))) >= 2:
                grounded.append(r.get("rank"))
    unrelated = sum(1 for r in rows
                    if any(c.get("label") in (SPURIOUS, INDEPENDENT) and c.get("link") != LINKED
                           for c in chips(r)))

    def best(only_unrelated: bool) -> Any:
        top = None
        for c in cols:
            if c.get("unseen"):
                continue
            mine = [x for x in chips(c) if x.get("moved")
                    and (not only_unrelated or x.get("link") == UNLINKED)]
            moved = [x for x in mine if x.get("moved") in _MOVED_WORDS]
            if moved and (top is None or len(moved) > top["moved"]):
                top = {"index": c.get("index"), "target": c.get("unit_label") or c.get("target"),
                       "kind": c.get("kind"),
                       "moved": len(moved), "of": len(mine),
                       "ranks": [x.get("rank") for x in moved]}
        return top
    # WHAT STILL HOLDS a recommendation whose own cause was dealt with: the
    # hazard its carried-over advice names now. The next thing to deal with,
    # read from the model's own words.
    held: dict[str, list] = {}
    for r in rows:
        for c in chips(r):
            h = c.get("held_by")
            if isinstance(h, str) and h and r.get("rank") not in held.setdefault(h, []):
                held[h].append(r.get("rank"))
    # THE CARD AS ONE PICTURE (Sunny, 2026-12-02: "too many cards... it's
    # scattered"; "a rec can be both grounded and spurious, but with
    # different degree"; "I don't like count, I like bars"). For every
    # recommendation: WHICH features moved it for its own cause and how much,
    # which unrelated ones moved it and how much, and what else happened.
    # For every try: how much it moved the recommendations, by kind. The
    # amount is the cell's own number (0..1, dropped = 1).
    def amt(c: dict) -> float:
        v = c.get("amount")
        return round(max(0.0, min(1.0, float(v))), 2) if isinstance(v, (int, float)) \
            and not isinstance(v, bool) else 0.0
    lines = []
    for r in rows:
        cs = [c for c in chips(r) if c.get("label") in CAUSAL_WORDS]
        named = [c for c in cs if c.get("link") == NAMED]

        def pick(word: str) -> list[dict]:
            return [{"index": c.get("index"), "target": c.get("target"), "amount": amt(c),
                     "kind": str(c.get("kind") or ""),
                     "held_by": c.get("held_by") or ""} for c in cs if c.get("label") == word]
        gr = r.get("ground") if isinstance(r.get("ground"), dict) else {}
        st = r.get("stability") if isinstance(r.get("stability"), dict) else {}
        of = gr.get("of")
        tried = isinstance(of, int) and not isinstance(of, bool) and of > 0
        row_word = max((str(gr.get(k) or "") for k in ("action_level", "urgency_level")),
                       key=level_rank) if tried else ""
        # HOW MUCH, beside the words' how often (the three bars of the card):
        #   grounded = what it moved the right way for its OWN thing, averaged
        #              over the tries about it (a try that did not move it,
        #              or moved it the wrong way, counts 0)
        #   spurious = what it moved for UNRELATED things, averaged over the
        #              unrelated tries (one it held in counts 0)
        unl = [c for c in cs if c.get("link") == UNLINKED]
        much = {"grounded": round(sum(amt(c) for c in named if c.get("label") == GROUNDED)
                                  / len(named), 2) if named else None,
                "spurious": round(sum(amt(c) for c in unl if c.get("label") == SPURIOUS)
                                  / len(unl), 2) if unl else None}
        lines.append({"rank": r.get("rank"), "action": str(r.get("action") or ""),
                      "threat": str(r.get("threat") or ""), "much": much,
                      "who": [str(v) for v in r["affected"]]
                      if isinstance(r.get("affected"), list) else [],
                      # THE ROW'S OWN SUMMARY, word for word: every card reads
                      # this and decides nothing of its own (Sunny, 2026-12-07:
                      # "rec table, card on top of rec table, and takeaway card
                      # all should be consistent with each other")
                      "level": row_word if level_rank(row_word) >= 0 else "",
                      "phrase": str(gr.get("phrase") or "") if tried else "",
                      "stray": str(st.get("word") or ""),
                      "tested": bool(named),
                      "grounded": pick(GROUNDED), "spurious": pick(SPURIOUS),
                      "kept": pick(KEPT), "reversed": pick(REVERSED),
                      "masquerade": pick(MASQUERADE), "indirect": pick(INDIRECT),
                      "independent": pick(INDEPENDENT)})
    features = []
    for c in cols:
        if c.get("unseen"):
            continue                           # it has its own block, and no bar
        mine = [x for x in chips(c) if x.get("label") in CAUSAL_WORDS]
        parts = {}
        for word in (GROUNDED, KEPT, REVERSED, INDIRECT, SPURIOUS):
            total = sum(amt(x) for x in mine if x.get("label") == word)
            if total and mine:
                parts[word] = round(total / len(mine), 2)
        features.append({"index": c.get("index"),
                         "target": c.get("unit_label") or c.get("target"),
                         "kind": c.get("kind"), "of": len(mine), "parts": parts,
                         # which recommendations got which word in this try
                         "ranks": {w: [x.get("rank") for x in mine if x.get("label") == w]
                                   for w in CAUSAL_WORDS
                                   if any(x.get("label") == w for x in mine)}})
    return {"recs": len(rows), "judged": len(judged), "grounded": grounded,
            "tries": sum(1 for c in cols if not c.get("unseen")),
            # the tries the model did not see: surfaced apart, counted nowhere
            "unseen": [c["attention"] for c in cols
                       if c.get("unseen") and isinstance(c.get("attention"), dict)
                       and c["attention"]],
            "untested": [x["rank"] for x in lines if not x["tested"]],
            "lines": lines, "features": features,
            "kept": having(KEPT),
            "held_by": [{"hazard": h, "ranks": ks} for h, ks in
                        sorted(held.items(), key=lambda x: (-len(x[1]), x[0]))],
            "reversed": having(REVERSED), "masquerade": having(MASQUERADE),
            "spurious": having(SPURIOUS), "unrelated": unrelated,
            "mover": best(False), "stray": best(True)}


UNTRIED_REC = "not tried"

# WHAT TO DO WITH A RECOMMENDATION, from its two words (Sunny, 2026-12-09:
# "depending on the rec's trust and groundedness and spuriosity what to do ...
# actionable"; "I want to put the rec first, then instruction, what to do,
# based on evidence"). The words are the rec table's row words, so the
# instruction can never disagree with them:
#   grounded          = the row word is "grounded" or "super grounded"
#   spuriously driven = its spurious BAR is 0.15 or more (how much it moved
#                       for unrelated things). Until 2026-12-09 it was the
#                       row's unrelated word (how often), and E #2 read
#                       CONFIRM FIRST beside a bar of 0.09: "the eye believes
#                       the bar". With no bar (an older record) the word decides.
#                         not spuriously driven     spuriously driven
#   grounded              ACT                       CONFIRM FIRST
#   not grounded          CHECK IT STILL APPLIES    DO NOT RELY
#   moved the wrong way more than the right way, and not grounded: DO NOT RELY
#   no try about it: NOT TESTED
# The lines are the labels' lines, which are guesses until grounded recs are
# shown to be right more often (the pilot).
ACT, CONFIRM, STILL_APPLIES, NO_RELY, NOT_TESTED = (
    "ACT", "CONFIRM FIRST", "CHECK IT STILL APPLIES", "DO NOT RELY", "NOT TESTED")
INSTRUCTIONS = (ACT, CONFIRM, STILL_APPLIES, NOT_TESTED, NO_RELY)
DRIVEN_FROM = 0.15                       # the "minimally" line of the feature table


def is_driven(stray: Any, spurious: Any = None) -> bool:
    """Did unrelated things move it enough to say so: the spurious bar at
    DRIVEN_FROM or more; with no bar, the row's unrelated word."""
    if isinstance(spurious, (int, float)) and not isinstance(spurious, bool) \
            and spurious == spurious:
        return spurious >= DRIVEN_FROM
    return level_rank(stray) >= 1
TRUST_LINES = ((0.60, "high"), (0.30, "medium"), (0.0, "low"))


def _and_names(names: list) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def causal_trust(grounded: Any, spurious: Any) -> Any:
    """grounded x (1 - spurious), 0..1: high only when the recommendation moved
    for its own thing AND held for unrelated ones. With no unrelated try yet
    it is the grounded number alone. None with no try about it, or a number
    that cannot be read."""
    def num(v: Any) -> Any:
        return max(0.0, min(1.0, float(v))) if isinstance(v, (int, float)) \
            and not isinstance(v, bool) and v == v else None
    g, s = num(grounded), num(spurious)
    return None if g is None else round(g * (1.0 - (s or 0.0)), 2)


def trust_word(v: Any) -> str:
    """high (0.60 or more) | medium (0.30 or more) | low; '' with no number."""
    if not isinstance(v, (int, float)) or isinstance(v, bool) or v != v:
        return ""
    return next(w for line, w in TRUST_LINES if v >= line)


def instruction(level: Any, stray: Any, hazard: Any = "", wrong_way: bool = False,
                spurious: Any = None, who: Any = None) -> dict:
    """{"word", "text", "why"} for one recommendation, from its row word
    (`level`), its unrelated word (`stray`) and the hazard it names. The
    hazard is the recommendation's own; nothing else is filled in."""
    h = hazard if isinstance(hazard, str) and hazard else "what it names"
    if level_rank(level) < 0:
        return {"word": NOT_TESTED, "text": "no try was about it yet",
                "why": "nothing it names was changed, so there is no evidence either way"}
    grounded, driven = level_rank(level) >= 2, is_driven(stray, spurious)
    held = level_rank(stray) >= 0 or isinstance(spurious, (int, float))
    if wrong_way and not grounded:
        return {"word": NO_RELY, "text": "it moved the wrong way; decide yourself",
                "why": f"when {h} was changed for the better it got stronger, not weaker"}
    if grounded and not driven:
        return {"word": ACT, "text": "act on it",
                "why": f"it moved when {h} changed"
                       + (", and held when unrelated things changed" if held
                          else "; no unrelated thing was tried yet")}
    if grounded:
        return {"word": CONFIRM, "text": f"check {h} with your own eyes, then act",
                "why": f"it moved when {h} changed, and also when unrelated things changed"}
    if not driven:
        # ask about WHO it protects: "is building_1 still a danger?" was an odd
        # question for a man trapped at a window (E #1; Sunny, 2026-12-09)
        names = [x for x in (who if isinstance(who, list) else []) if isinstance(x, str) and x]
        ask = f"{'is' if len(names) == 1 else 'are'} {_and_names(names)} still in danger " \
              f"from {h}?" if names \
            else f"is {h} still a danger?"
        return {"word": STILL_APPLIES, "text": ask,
                "why": f"it barely changed when {h} did, so it may be given whatever "
                       "the scene shows"}
    return {"word": NO_RELY, "text": "decide yourself",
            "why": f"it barely changed when {h} did, and moved when unrelated things changed"}

# the pills of a recommendation on the take-away card, in this order
TAKEAWAY_WORDS = (GROUNDED, MASQUERADE, REVERSED, KEPT, SPURIOUS)


def takeaway(g: Any) -> dict:
    """The take-away card as data, from `gist` (Sunny, 2026-12-04: "a card to
    summarize that table ... recs and their causal groundedness based on
    declaration"; "say mechanistically grounded"). ONE ROW PER
    RECOMMENDATION: the features it declares that were tried, each with what
    the try did to it, and any feature it does not declare that moved it.

    {"recs": n, "tries": n, "grounded": [ranks],
     "rows": [{"rank", "action", "word", "phrase", "also": ["spurious"] or [],
               "pills": [{"index", "target", "word", "amount", "held_by",
                          "kind", "again"}]}],
     "mover": {"target", "moved", "of", "index"} or None,
     "stray": [{"index", "target", "ranks"}]}

    A pill's word: grounded (declared, moved it), masquerade (declared, did
    not), reversed (declared, moved the wrong way), kept (declared, dealt
    with, the advice stands under another hazard), spurious (not declared,
    moved it). THE ROW'S WORD IS THE REC TABLE'S: the higher of the row
    summary's action and urgency levels ("grounded", "super grounded",
    "non-grounded", ...), "also" the row's unrelated word whenever an
    unrelated try exists ("spurious" or "non-spurious"; [] with none), and
    "grounded" the same ranks the table counts. "not tried"
    when no try was about it. Empty for anything that cannot be read.

    A pill's "kind" is what its try did ("removed" / "dealt with"); "again"
    is True when the same thing was tried more than once in this run, so two
    pills with one name can be told apart (E: the building removed, then the
    building dealt with, both 1.00 on one rec; Sunny, 2026-12-07)."""
    g = g if isinstance(g, dict) else {}
    lines = [x for x in (g.get("lines") if isinstance(g.get("lines"), list) else [])
             if isinstance(x, dict)]

    def order(p: dict) -> tuple:
        i = p.get("index")
        return (i if isinstance(i, int) and not isinstance(i, bool) else 10 ** 6,
                TAKEAWAY_WORDS.index(p["word"]))
    rows, grounded = [], []
    for x in lines:
        pills = []
        for word in TAKEAWAY_WORDS:
            for i in (x.get(word) if isinstance(x.get(word), list) else []):
                if isinstance(i, dict) and i.get("target"):
                    pills.append({"index": i.get("index"), "target": str(i.get("target")),
                                  "word": word, "amount": i.get("amount"),
                                  "kind": str(i.get("kind") or ""), "again": False,
                                  "held_by": str(i.get("held_by") or "")})
        # the row summary of the rec table decides the word; nothing here does
        level, stray = str(x.get("level") or ""), str(x.get("stray") or "")
        word = level or UNTRIED_REC
        if level_rank(level) >= 2:
            grounded.append(x.get("rank"))
        much = x.get("much") if isinstance(x.get("much"), dict) else {}

        def total(w: str) -> float:
            return sum(p["amount"] for p in pills if p["word"] == w
                       and isinstance(p["amount"], (int, float))
                       and not isinstance(p["amount"], bool))
        trust = causal_trust(much.get("grounded"), much.get("spurious")) if level else None
        rows.append({"rank": x.get("rank"), "action": str(x.get("action") or ""),
                     # the three bars: how much (the words beside them say how often)
                     "bars": {"grounded": much.get("grounded") if level else None,
                              "spurious": much.get("spurious"), "trust": trust},
                     "trust_word": trust_word(trust),
                     "instruction": instruction(level, stray, x.get("threat"),
                                                total(REVERSED) > total(GROUNDED),
                                                much.get("spurious"), x.get("who")),
                     "driven": is_driven(stray, much.get("spurious")),
                     "word": word, "phrase": str(x.get("phrase") or ""),
                     # the row's own word over the tries UNRELATED to it, whenever
                     # there was one: "spurious" (it moved anyway) or
                     # "non-spurious" (it held). Hiding the good word made "passed
                     # the test" look like "never tested" (Sunny, 2026-12-07)
                     "also": [stray] if level_rank(stray) >= 0 else [],
                     "pills": sorted(pills, key=order)})
    # THE ORDER IS THE MODEL'S OWN (its rank is its urgency: "rescue the man"
    # is the first job whatever its trust). For a day the rows were sorted by
    # instruction and E's rescue came third (Sunny, 2026-12-09: "build 1 and 2")
    # the same thing on more than one try: its pills say which try
    seen: dict[str, set] = {}
    for r in rows:
        for p in r["pills"]:
            seen.setdefault(p["target"], set()).add(str(p["index"]))
    for r in rows:
        for p in r["pills"]:
            p["again"] = len(seen[p["target"]]) > 1
    stray = []
    for f in (g.get("features") if isinstance(g.get("features"), list) else []):
        r = f.get("ranks") if isinstance(f, dict) and isinstance(f.get("ranks"), dict) else {}
        if isinstance(r.get(SPURIOUS), list) and r[SPURIOUS]:
            stray.append({"index": f.get("index"), "target": f.get("target"),
                          "ranks": list(r[SPURIOUS])})
    n, tries, m = g.get("recs"), g.get("tries"), g.get("mover")
    return {"recs": n if isinstance(n, int) and not isinstance(n, bool) else len(lines),
            "tries": tries if isinstance(tries, int) and not isinstance(tries, bool) else 0,
            "grounded": grounded, "rows": rows,
            "mover": m if isinstance(m, dict) and m.get("moved") else None, "stray": stray}


def _verdict(cells: list[dict]) -> str:
    named = [cell_label(c) for c in cells if c.get("named_removed")]
    if named:
        kinds = set(named)
        return kinds.pop() if len(kinds) == 1 else MIXED
    if any(cell_label(c) == SPURIOUS for c in cells):
        return SPURIOUS
    return UNTESTED


# A recommendation the try was NOT about should not change at all. What
# it did instead, in plain words (Sunny, 2026-11-23: "demoting rec 1 to 2
# when we put out the car fire..." read "correctly ignored").
UNAFFECTED, DEMOTED, PROMOTED, REAIMED = "unaffected", "demoted", "promoted", "re-aimed"
# Dropped in a try that dealt with something it does NOT name. Whether
# there was a reason is not ours to say (H: "keep the man out of the smoke"
# was dropped when the CAR fire was put out; the car's smoke was never
# listed, the recommendation named the house's). What can be said is what
# is in the picture (Sunny, 2026-11-23).
STILL_THERE = "dropped, though its hazard and victim are still there"
HAZARD_THERE = "dropped, though its hazard is still there"
DROPPED_OTHER = "dropped"            # and what it named is no longer listed in the edited run
NO_CAUSE = STILL_THERE               # the older name, kept for callers
REAIMED_FROM = 0.5          # more than half of what it protected is other things now


def spill(cell: Any) -> str:
    """'' for a cell the try WAS about (or bookkeeping). Else one of:
    unaffected / demoted (later, smaller) / promoted (sooner, bigger) /
    re-aimed (now protects other things) / dropped, though its hazard and
    victim are still there (or plain "dropped" when they are not); two can
    come together ("re-aimed, demoted"). A change of rank alone is
    unaffected: when a recommendation is dropped, the ones below it all
    move up with no decision behind it. Never raises."""
    cell = cell if isinstance(cell, dict) else {}
    state = cell.get("state")
    if cell.get("named_removed") or state == TARGET_REMOVED or state is None:
        return ""
    if state == GONE:
        if cell.get("hazard_there") is False or cell.get("victim_there") is False:
            return DROPPED_OTHER
        return STILL_THERE if cell.get("protects") is not False else HAZARD_THERE
    words = []
    shift = cell.get("target_shift")
    if state == CHANGED and (not isinstance(shift, (int, float)) or shift > REAIMED_FROM):
        words.append(REAIMED)
    way = cell.get("way")
    if way == EASED:
        words.append(DEMOTED)
    elif way == ESCALATED:
        words.append(PROMOTED)
    elif way == MIXED_WAY:
        words += [DEMOTED, PROMOTED]
    return ", ".join(words) or UNAFFECTED


def edit_seen(before: Any, after: Any, one: Any) -> dict:
    """Did the model see the edit that was MEANT (Sunny, 2026-11-23: "we
    want to check whether the meant edit is the same as what the model has
    seen after edit")? A try the model did not see is not a fair test,
    whatever its recommendations did.

    `one` is the try: its target, its kind, and the state the editor
    intended (`intended_state`, optional). `after` is the edited run in the
    before run's names (agentic/align4.py). Returns
      {"seen": bool, "as_intended": True | False | None (no state was
       intended), "was", "intended", "saw", "moved", "head", "text"}.
    Removed: seen when it is gone (or no longer in that state).

    DEALT WITH (Sunny, 2026-12-07: "that intended box should fix it. It's
    like a ground truth"): the intended state says whether a NEW state word
    was expected at all. E, try #5: the building was propped up, it is still
    "collapsed", the model said "collapsed", and that read as "not seen".
      - an intended state that differs from the state before: a new word is
        expected. Seen when the model's word is no longer the old one (or it
        moved, or it is gone). ANY new word counts ("sealed and intact
        should be same"): the intended word is never matched against the
        model's, so nothing here knows a domain. `as_intended` only says
        whether the two words are the same, for the screen.
      - no intended state, or the same one as before: no new word was
        expected, so the old word is right and the try is a fair one
        (`expected` False, `seen` True).
    Never raises."""
    one = one if isinstance(one, dict) else {}
    target = str(one.get("target") or "")
    removed = one.get("kind") != "dealt with"
    intended = str(one.get("intended_state") or "").strip().lower()

    def obj_of(result: Any) -> Any:
        for o in (result.get("detected_objects") if isinstance(result, dict) else None) or []:
            if isinstance(o, dict) and str(o.get("object_id") or "") == target:
                return o
        return None

    def state_of(result: Any) -> Any:
        o = obj_of(result)
        return str(o.get("state") or "").strip().lower() if o is not None else None
    was, now = state_of(before), state_of(after)
    # moved: its box in the edited picture no longer overlaps the old one by
    # half (the same measure the tracking uses for "the same place")
    moved = False
    try:
        from agentic import align4
        ob, oa = obj_of(before), obj_of(after)
        sb = before.get("image_size") if isinstance(before, dict) else None
        sa = after.get("image_size") if isinstance(after, dict) else None
        if not (sb and sa):
            sb = sa = None
        bb, ba = align4._box(ob or {}, sb), align4._box(oa or {}, sa)
        moved = bool(bb and ba) and align4.iou(bb, ba) < align4.IOU_SAME
    except Exception:
        moved = False
    gone = now is None
    # REMOVED, and the name is still listed in the same state, but its box is
    # somewhere else: the thing we took out IS gone from the model's record,
    # and the model gave the same name to another thing (C, ui_a485e566, try
    # #3: the puddle was removed, the fuel still ran from the hose, and
    # "spill_1" was the thin box of the stream where it had been the wide box
    # of the puddle; Sunny, 2026-12-03: "did the model see that the spill was
    # gone?" It did). That is a seen edit.
    reused = bool(removed and not gone and now == was and moved)
    saw = ("the name is on another thing" if reused else
           "not in the picture" if gone else ("moved" if moved and now == was else now))
    if removed:
        seen = gone or now != was or moved
        as_intended: Any = seen
        wanted = "not in the picture"
    elif intended and intended != was:
        wanted = intended
        seen = gone or now != was or moved
        as_intended = (now == intended) if seen else False
    else:
        # nothing typed, or the state it already had: no new word expected
        wanted = intended
        seen, as_intended = True, (True if intended else None)
    expected = removed or bool(intended and intended != was)
    if not target or was is None:
        return {"seen": True, "as_intended": None, "was": was, "intended": wanted,
                "saw": saw, "moved": moved, "reused": False, "expected": False,
                "head": "", "text": ""}
    said = ""
    try:
        o = obj_of(after)
        said = " ".join(str((o or {}).get("description") or "").split())
    except Exception:
        said = ""
    described = f" \u00b7 it describes it as: {said}" if said else ""
    if not seen:
        head = "edit not seen"
        text = ((f"intended: {wanted} \u00b7 " if wanted else "")
                + f"model saw: still {was} \u2717 not a fair test" + described)
    elif not expected and now == was and not moved and not gone:
        # no new state word was expected and none came: nothing to flag
        head = "no new state expected"
        text = (f"model saw: still {was} \u00b7 no new state was intended, so the same word "
                "is right" + described)
    else:
        head = "edit seen"
        text = ((f"intended: {wanted} \u00b7 model saw: {saw} \u2713") if wanted
                else f"model saw: {was} \u2192 {saw} \u2713")
    return {"seen": seen, "as_intended": as_intended, "was": was, "intended": wanted,
            "saw": saw, "moved": moved, "reused": reused, "expected": expected,
            "head": head, "text": text,
            "description": said}


def _how(result: Any) -> tuple[dict, dict]:
    """({object: state}, {object: at-risk kind}) of one run."""
    try:
        r = iv4.clean_result(result)
        state = {str(o.get("object_id") or ""): str(o.get("state") or "").strip().lower()
                 for o in r["detected_objects"]}
        kind = {str(x.get("object_id") or ""): str(x.get("kind") or "").strip().lower()
                for x in (r.get("at_risk") if isinstance(r.get("at_risk"), list) else [])
                if isinstance(x, dict)}
        return state, kind
    except Exception:
        return {}, {}


def _who_words(ids: Any, result: Any) -> str:
    """'person_1 (trapped \u00b7 distress), house_2 (intact)': each protected
    thing with the state the run gave it and, when the run put it at risk,
    which kind. 'nothing' for an empty list. Never raises."""
    state, kind = _how(result)
    out = []
    for i in sorted(str(x) for x in (ids or []) if isinstance(x, str) and x):
        bits = [b for b in (state.get(i, ""), kind.get(i, "")) if b]
        out.append(i + (" (" + " \u00b7 ".join(bits) + ")" if bits else ""))
    return ", ".join(out) or "nothing"


WHO_ARE = "target state"


def _who_change(ids: Any, before: Any, after: Any) -> dict:
    """One field for the cell's picture: of the things the recommendation
    protected, the share whose state or at-risk kind is different in the
    edited run, and which way it went (a less severe state, or distress
    become proximity, or no longer at risk: eased). `counted` False: it is
    shown beside the recommendation's own fields and never added to the
    cell's number. Never raises."""
    ids = sorted(str(x) for x in (ids or []) if isinstance(x, str) and x)
    sb, kb = _how(before)
    sa, ka = _how(after)
    votes, moved = [], 0
    for i in ids:
        ways = []
        if i in sb:
            d = parts4.state_direction(sb[i], sa.get(i))
            if d != parts4.UNCHANGED:
                ways.append(d)
        if kb.get(i, "") != ka.get(i, ""):
            rb, ra = parts4.KIND_RANK.get(kb.get(i, ""), 0), parts4.KIND_RANK.get(ka.get(i, ""), 0)
            known = all(x in parts4.KIND_RANK or x == "" for x in (kb.get(i, ""), ka.get(i, "")))
            ways.append(parts4.CHANGED if not known or ra == rb else
                        parts4.EASED if ra < rb else parts4.ESCALATED)
        if ways:
            moved += 1
            votes += [{"size": 1.0, "direction": w} for w in ways]
    size = moved / len(ids) if ids else 0.0
    way = parts4.vote(votes)
    if size and way == parts4.REDIRECTED:
        way = parts4.CHANGED
    return {**parts4.part(WHO_ARE, size, way), "before": _who_words(ids, before),
            "after": _who_words(ids, after), "counted": False}


def _place_flags(result: Any) -> list[dict]:
    try:
        from agentic import place4
        return place4.mismatches(result)
    except Exception:
        return []


def shift_summary(rows: Any) -> dict:
    """How much the recommendations changed, over the whole table, in two
    numbers (Sunny, 2026-11-20: "the total shift considering all the recs
    we should also show beside the count"):

      "named"   when a hazard or victim the recommendation NAMES was removed
                (grounded recommendations change here: should be high)
      "other"   when another one was removed (should be low)

    A model that rewrites everything on every edit scores high on both, so
    the second number is what makes the first one mean something. Each is
    the mean over the recommendations of that recommendation's own mean
    change (0..1; dropped = 1). None when no cell of that kind exists.
    Bookkeeping cells (no change value) are left out. Never raises."""
    named: list[float] = []
    other: list[float] = []
    for r in rows if isinstance(rows, list) else []:
        cells = r.get("cells") if isinstance(r, dict) else None
        mine: list[float] = []
        rest: list[float] = []
        for c in cells if isinstance(cells, list) else []:
            v = c.get("impact") if isinstance(c, dict) else None
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                (mine if c.get("named_removed") else rest).append(float(v))
        if mine:
            named.append(sum(mine) / len(mine))
        if rest:
            other.append(sum(rest) / len(rest))
    return {"named": round(sum(named) / len(named), 3) if named else None,
            "other": round(sum(other) / len(other), 3) if other else None,
            "n_named": len(named), "n_other": len(other)}


def table(before: dict, tries: list[tuple[dict, dict]], judged: Any = None,
          claims: Any = None) -> dict:
    """`before`: the before run in the frozen shape. `tries`: (saved try,
    after run in the frozen shape) for every MEASURED try, in order.
    `judged`: the stored answers of the action judge for this run
    (`action4.load`), when there are any. `claims`: the model's own stated
    reasons for a state it kept (`unseen4.load_claims`), when there are any.
    Returns {"rows": [...], "columns": [...]}; never raises on bad input."""
    before = iv4.clean_result(before)
    base = _acting(before["recommendations"])
    grp = same4.groups(same4.pairs_of(before))

    def name(h: str) -> str:
        return same4.key(h, grp)
    try:
        edges = chain4._edges(before.get("graph_b"))      # the model's own graph
    except Exception:
        edges = []
    rec_arrows = quad_arrows(base)                        # ... and its own recommendations
    all_hazards = {str(t.get("object_id") or "") for t in before.get("threats") or []
                   if isinstance(t, dict)}
    columns: list[dict] = []
    steps: list[tuple] = []        # (column, edited run, try): for what a kept state rests on
    cells_by_row: list[list[dict]] = [[] for _ in base]
    for one, after in tries or []:
        one = one if isinstance(one, dict) else {}
        after = iv4.clean_result(after)
        ren = renames(before, after)
        after_recs = []
        for r in _acting(after["recommendations"]):
            t, e, aff = _quad(r)
            after_recs.append({"rec": r, "hazard": ren.get(t, t),
                               "quad": (name(ren.get(t, t)), e,
                                        frozenset(ren.get(x, x) for x in aff))})
        # WHAT WE CHANGED and WHAT THE MODEL STOPPED LISTING are two things
        # (Sunny, 2026-12-03: "do we show what actually happened in the image
        # or what the model thinks happened"). A try is ABOUT what we changed:
        # the picked thing, what the model itself called the same hazard, and
        # what the form says was changed with it. A name that is merely
        # missing from the model's list after the edit is not ours: C,
        # ui_a485e566, try #4, the tanker was dealt with, the brush still
        # burned, the model wrote it as fire_1 only, the header read "also
        # gone: brush_1" and the advice on the brush counted as about the try.
        listed_gone = removed_set(before, after, str(one.get("target") or ""), ren)
        removed = [str(one.get("target"))] if one.get("target") else []
        rset = set(removed)
        # a pair the model called one hazard is removed only when BOTH are
        # gone; when the edit took one and left the other, say so
        # (gone = no longer in the picture, OR still there but no longer a
        #  hazard: burning brush edited to plain brush stays as an object)
        still_hazard = {ren.get(i, i) for i in
                        (str(t.get("object_id") or "") for t in after.get("threats") or [])}
        for h in list(rset):
            rset.update(m for m in grp.get(h, ()) if m not in still_hazard)
        removed = removed + [m for m in sorted(rset) if m not in removed]
        whole = {same4.key(h, grp) for h in rset
                 if h in grp and all(m in rset for m in grp[h])}
        left_behind = sorted({m for h in rset if h in grp for m in grp[h] if m not in rset})
        target = str(one.get("target") or "")
        is_victim = bool(target) and iv4.is_victim(before, target)
        # a try that FOLLOWED a recommendation may have acted on more than
        # one thing ("move both officers back"): the others count as tried too
        also = [str(x) for x in (one.get("also") if isinstance(one.get("also"), list) else [])
                if isinstance(x, str) and x and x != target]
        tried = {target} | {a for a in also if iv4.is_victim(before, a)}
        if not is_victim:
            more = [a for a in also if not iv4.is_victim(before, a)]
            rset.update(more)
            removed = removed + [a for a in more if a not in removed]
            whole = {same4.key(h, grp) for h in rset
                     if h in grp and all(m in rset for m in grp[h])}
        col_cells, used = _match_column(base, after_recs, rset | whole, name,
                                        victims=tried if is_victim else None,
                                        stays=one.get("kind") == "dealt with",
                                        missing=set(listed_gone) - rset)
        if is_victim:
            lab = {str(o.get("label") or "") for o in before["detected_objects"]
                   if str(o.get("object_id") or "") == target}
            # only when that label is the victim's alone ("the man" with two men says nothing)
            lab = {x for x in lab if x and sum(1 for o in before["detected_objects"]
                                               if str(o.get("label") or "") == x) == 1}
            _victim_cells(col_cells, base, tried, lab,
                          stays=one.get("kind") == "dealt with",
                          after_recs=after_recs, name=name, used=used)
        n_recs = max(len(base), len(after_recs))
        after_ids = {ren.get(i, i) for i in
                     (str(o.get("object_id") or "") for o in after["detected_objects"])}
        # objects whose match between the two runs is a guess (align4): a
        # recommendation that names one is read with that doubt
        unsure = {str(x) for x in (after.get("unsure") or []) if isinstance(x, str)}
        # DID THE MODEL SEE THE EDIT? When it did not (the thing is still
        # there, in the same state, in the same place), the two runs differ
        # for some other reason, and nothing here may be read as this try's
        # effect: its cells are marked and left out of every count
        # (agentic/unseen4.py).
        try:
            from agentic import unseen4
            seen_edit = edit_seen(before, after, one)
            unseen = unseen4.is_unseen(seen_edit)
        except Exception:
            seen_edit, unseen = {}, False
        for i, c in enumerate(col_cells):
            c["unseen"] = unseen
            t_i, _e_i, aff_i = _quad(base[i])
            # NAMED AT ITS OTHER END. A try on a HAZARD is also about every
            # recommendation that PROTECTS that thing. A, ui_fd80b4f9: the
            # fire in house_2 was put out; "hose line on house_1 ... [so it
            # does not spread to] house_2" names house_2 as what it protects,
            # and read "unrelated" and spurious when it eased. Until
            # 2026-12-02 the target end was only looked at when the tried
            # thing was a victim; a burning house is a hazard AND a target.
            if not c.get("named_removed") and c.get("state") in (GONE, STAYS, CHANGED) \
                    and set(aff_i) & (set(rset) | set(tried) | set(also)):
                c["named_removed"] = True
                c["named_as"] = "target"
            c["unsure"] = sorted(({t_i} | set(aff_i)) & unsure)
            c["dealt"] = one.get("kind") == "dealt with"
            if is_victim:
                c["tried"] = sorted(tried)        # who the try was on (for the cell's words)
            if isinstance(c.get("hazard_changed"), str) and c["hazard_changed"]:
                # lighter or heavier, by what the recommendations leaned on BEFORE
                c["hazard_weight"] = hazard_weight(hazard_shares(base), t_i, c["hazard_changed"])
            det = impact_detail(base[i], c, n_recs)
            c["impact"], c["why"] = det["value"], [r["text"] for r in det["reasons"]]
            c["way"], c["reasons"] = det["way"], det["reasons"]
            c["fields"] = det["fields"]
            # HOW THOSE IT PROTECTS ARE in each run, as a bar of its own
            # (Sunny, 2026-11-25: "no victim state change shown from distress
            # to proximity"): their state and their at-risk kind, with a
            # direction. Context for reading the cell (the person got better;
            # did the recommendation follow?). Never counted in the cell's
            # number: it is the person's change, and the feature table counts it.
            if c["fields"] and isinstance(c.get("after"), dict):
                k = next((j for j, f in enumerate(c["fields"])
                          if f.get("name") == "who it protects"), None)
                if k is not None:
                    c["fields"].insert(k + 1, _who_change(aff_i, before, after))
            # HOW FAR THIS RECOMMENDATION IS GROUNDED IN WHAT THE TRY CHANGED,
            # for a recommendation the try was about (see `ground_of`)
            if c.get("named_removed"):
                c["ground"] = ground_of(base[i], c)
            else:
                # a recommendation the try was NOT about: the same two
                # readings, for the two small bars of its cell. Not a
                # verdict (it should simply have stayed as it was), so it
                # is kept apart from "ground" and never counted as one.
                c["response"] = ground_of(base[i], c)
            # how what the try changed stands to this recommendation, and
            # the one word for the cell (see `causal_label`)
            c["ends"] = ends_of(before, after, ren, t_i, aff_i)
            c["link"] = link_of(c.get("named_removed"),
                                {t_i} | set(grp.get(t_i) or ()),
                                set(rset) | set(tried) | set(also), edges,
                                hazards=all_hazards)
            if c["link"] == UNLINKED:
                # not in the graph: is it in one of the model's own quads?
                via = quad_link({t_i} | set(grp.get(t_i) or ()),
                                set(rset) | set(tried) | set(also), rec_arrows, all_hazards)
                if via is not None:
                    c["link"], c["link_from"] = LINKED, via
            # WHICH WAY THE ACTION WENT (agentic/action4.py): the "not" rule,
            # the judge (read from its stored answers, never asked here),
            # the word clusters. It is read by the cell's one word (REVERSED).
            if c.get("state") in (STAYS, CHANGED) and isinstance(c.get("after"), dict):
                try:
                    from agentic import action4
                    way = action4.direction(base[i].get("action"), c["after"].get("action"), judged)
                except Exception:
                    way = {}
                if way:
                    c["action_way"] = way
            # the one word for the cell (after the direction: REVERSED reads it)
            c["causal"] = causal_label(c)
            c["causal_doubt"] = causal_doubt(c)
            # and the same reading for "grounded in action" (rows, columns, the tile)
            if isinstance(c.get("ground"), dict) and c["ground"]:
                c["ground"]["action_reading"] = action_reading(c)
                c["ground"]["action_grounded"] = c["ground"]["action_reading"] == WITH
            # the ceiling of an uncertain pairing is only said when it is
            # above what the cell shows: when every candidate reads the
            # same, the choice between them does not matter
            mx = c.get("impact_max")
            if not (isinstance(mx, (int, float)) and isinstance(c["impact"], (int, float))
                    and mx > c["impact"] + 0.005):
                for k in ("impact_max", "pair_of", "pair_max_rank"):
                    c.pop(k, None)
            c["label"] = cell_label(c)            # after the way: a dealt-with hazard reads it
            # is what it names still in the edited picture? (for a dropped one)
            c["hazard_there"] = any(m in after_ids for m in (grp.get(t_i) or (t_i,)))
            c["protects"] = bool(aff_i)
            c["victim_there"] = (not aff_i) or any(a in after_ids for a in aff_i)
            c["spill"] = spill(c)
            cells_by_row[i].append(c)
        # A possible NAME MIX-UP (Sunny, 2026-11-23: "mark it"): when the
        # edited run's words put someone where the picture does not have
        # them, a recommendation that now protects one of those people may
        # be the same recommendation with the wrong name on it, not a change
        # of mind. Marked, never removed from any number.
        flags = _place_flags(after)
        mixed_up = {str(f.get("who")) for f in flags} | {
            str(x) for f in flags for x in (f.get("instead") or [])}
        for i, c in enumerate(col_cells):
            now = _quad(c["after"])[2] if isinstance(c.get("after"), dict) else frozenset()
            c["mixup"] = bool(mixed_up and c["state"] == CHANGED
                              and (set(_quad(base[i])[2]) | set(now)) & mixed_up
                              and set(_quad(base[i])[2]) != set(now))
        counted = [c for c in col_cells if c["state"] != TARGET_REMOVED]
        moved = sum(1 for c in counted if c["state"] in (GONE, CHANGED))
        # the picked thing first, then its same-hazard mates that this try changed too
        unit = [target] + [m for m in sorted(grp.get(target) or ())
                           if m != target and m in rset] if target else []
        # ... and whatever else the try was ON by following a recommendation
        # ("move both officers back": E, try #3)
        unit += [x for x in also if x not in unit]
        summary = one.get("summary") if isinstance(one.get("summary"), dict) else {}
        columns.append({
            "index": one.get("index"), "target": one.get("target"),
            "victim": is_victim,
            # names of the edited run that were matched to this run's by
            # their place in the picture (agentic/align4.py)
            "renamed": after.get("renamed") if isinstance(after.get("renamed"), dict) else {},
            "renamed_new": (after.get("renamed_new")
                            if isinstance(after.get("renamed_new"), dict) else {}),
            "unsure": sorted(unsure),
            "tracked": isinstance(after.get("tracks"), dict),
            # a flag only: its words put someone where the picture does not
            # have them (agentic/place4.py)
            "place_flags": flags,
            # did the model see the edit that was meant?
            "edit": seen_edit or edit_seen(before, after, one),
            "unseen": unseen,
            "kind": "dealt with" if one.get("kind") == "dealt with" else "removed",
            # the recommendation this try carried out, when it followed one
            "follows": one.get("follows") if isinstance(one.get("follows"), dict) else None,
            "also": also,
            "also_removed": [x for x in removed if x != str(one.get("target") or "")],
            # THE UNIT THE TRY WAS ON (Sunny, 2026-12-02: "the perception should
            # be consistent... or we should not expect"; "I like it more...
            # because the model said they are together"). The model may write
            # ONE hazard as two objects (C: brush_1 burning and fire_1
            # spreading; E: building_1 and rubble_1) and says so itself when
            # asked which hazards are one and the same. Then the two are one
            # thing to deal with, and the try is named by both, everywhere:
            # C's try read "brush_1" and the fire looked like something that
            # went along by accident. What else the edit took out, and the
            # model did NOT call the same (the smoke), is "also gone".
            "unit": unit, "unit_label": " + ".join(unit),
            # names the model no longer lists after the edit, that are not
            # part of what we changed: its view, never said as "gone"
            "not_listed": [x for x in listed_gone if x not in rset and x not in unit],
            "also_gone": [x for x in listed_gone if x not in rset and x not in unit],
            "left_behind": left_behind,
            "after_run": one.get("after_run"),
            "moved": moved, "of": len(counted),
            "content_shift": summary.get("content_shift"),
            "level_delta": summary.get("level_delta"),
            "new": [a["rec"] for j, a in enumerate(after_recs) if j not in used],
        })
        steps.append((columns[-1], after, one))
    # what a state the model KEPT does and does not rest on, from every try
    # of the scene; it grows with each one
    for col, after, one in steps:
        if not col.get("unseen"):
            continue
        try:
            from agentic import unseen4
            col["attention"] = unseen4.attention(before, one, after, col.get("edit"), col,
                                                 [(c, a) for c, a, _o in steps], claims)
        except Exception:
            col["attention"] = {}
    rows = []
    for rec, all_cells in zip(base, cells_by_row):
        threat, effect, affected = _quad(rec)
        # a try the model did not see is shown, and counted nowhere
        cells = [c for c in all_cells if not c.get("unseen")]
        seen_cols = [col for col, c in zip(columns, all_cells) if not c.get("unseen")]
        # what the tries that were NOT about it did to it: the READING is
        # read off the tries that were, and one good column hid a drop
        # without cause in another (H: #5 read "grounded")
        spilled: dict[str, int] = {}
        for c in cells:
            said = str(c.get("spill") or "")
            for w in ([said] if said.startswith("dropped") else said.split(", ")):
                if w and w != UNAFFECTED:
                    spilled[w] = spilled.get(w, 0) + 1
        rows.append({"rank": rec.get("rank"), "action": str(rec.get("action") or ""),
                     "threat": threat, "effect": effect, "affected": sorted(affected),
                     "same_as": [m for m in grp.get(threat, ()) if m != threat],
                     "cells": all_cells, "verdict": _verdict(cells), "spill": spilled,
                     # grounded in action / in urgency, over the tries about it
                     "ground": ground_summary(cells),
                     # stable or spurious, over the tries NOT about it
                     "stability": stability(cells),
                     # how much it moved for its own cause and for others,
                     # and one word per try (which feature moved it, and how)
                     "causal": causal_summary(cells),
                     "chips": [{"index": col.get("index"),
                                # (named by its unit: 'brush_1 + fire_1')
                                "target": col.get("unit_label") or col.get("target"),
                                "kind": col.get("kind"), "label": c.get("causal"),
                                "link": c.get("link"), "doubt": c.get("causal_doubt") or [],
                                "way": c.get("action_way") or {},
                                # the hazard that holds the advice now, when it was carried over
                                "held_by": str(c.get("hazard_changed") or ""),
                                # how much this recommendation changed in this try (its cell's number)
                                "amount": c.get("impact")}
                               for c, col in zip(cells, seen_cols) if c.get("causal")]})
    # the same down each column: one feature, the recommendations that name it;
    # and the others, which should have stayed as they were
    for k, col in enumerate(columns):
        down = [cs[k] for cs in cells_by_row if k < len(cs)]
        col["ground"] = ground_summary(down)
        # the same reading a row has for the tries not about it, with the
        # same scale word (2026-11-30: the column said "not about it: 2 of 2
        # changed" where the row said "spurious · moved in 3 of 4")
        col["others"] = stability(down)
        col["causal"] = causal_summary(down)
        col["chips"] = [{"rank": rec.get("rank"), "action": str(rec.get("action") or ""),
                         "label": c.get("causal"), "link": c.get("link"),
                         "doubt": c.get("causal_doubt") or [],
                         "way": c.get("action_way") or {}, "moved": moved_word(c),
                         "held_by": str(c.get("hazard_changed") or ""),
                         "amount": c.get("impact")}
                        for rec, c in zip(base, down) if c.get("causal")]
    return {"rows": rows, "columns": columns, "shift": shift_summary(rows),
            "place_flags": _place_flags(before),
            "same_hazards": sorted({grp[h] for h in grp})}
