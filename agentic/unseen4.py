"""A TRY THE MODEL DID NOT SEE: needs closer attention.

C, ui_a485e566, try #2 (2026-12-02): the leak on the tanker was shut off in
the picture and the caption was changed, and the model still wrote
"tanker_truck_1: leaking". Both tables then read the difference between
the two runs as the tanker's effect ("eased", "grounded", "3 of 5 follow
their own cause"): confident readings of a change the model's own record
does not contain.

Sunny, 2026-12-03: "The model didn't see a visual change... whatever the
reason is, it happened. Our goal is to surface it"; "a red bold text saying
needs closer attention... then we can show what the try was about and what
the model did not see even though visually or caption wise we changed the
variable"; and, for what the wrong state rests on, "as we go along with
tries we can update this specific row in feature table and column in rec
table".

So such a try
    * is LEFT OUT of every count (grounded, spurious, the shift, the card);
    * shows, in red, what the try was, what we changed (picture, caption),
      and what the model still says;
    * and collects, from EVERY try on the scene, what the state it kept does
      and does not rest on. There is no other way to see inside: a state
      rests on Y when a try on Y (and not on the thing itself) changes its
      word. Each new try adds a line; nothing is run for it.

THE MODEL'S OWN REASON (a hypothesis, never an answer). The model can be
asked, in one short question, what in the image and what in the caption
makes it say that word. What it answers is a CLAIM, shown as one, and the
tries test it. The question is `CLAIM_PROMPT` (Sunny read it and said "wire
it", 2026-12-03). It is asked once per unseen try, in a thread of its own
after the try is saved, never while a page is drawn; older runs are filled
with
    python -m agentic.unseen4 ui_a485e566

Pure reading of saved runs, except `ask_claim` / `ask_run`.
"""
from __future__ import annotations

import difflib
import json
import sys
import threading
from pathlib import Path
from typing import Any, Callable

FLAG = "NEEDS CLOSER ATTENTION"
THE_EDIT = "our change"          # the edit this try made, in the list of what a state does not rest on


def is_unseen(edit: Any) -> bool:
    """The try's own check (`grounding4.edit_seen`) says the model did not
    see the edit: the thing is still there, in the same state, in the same
    place. False for anything that is not such a check."""
    return isinstance(edit, dict) and edit.get("seen") is False and bool(edit.get("was"))


def _state(result: Any, oid: str) -> Any:
    """The state word a run gives a thing; None when it is not listed."""
    for o in (result.get("detected_objects") if isinstance(result, dict) else None) or []:
        if isinstance(o, dict) and str(o.get("object_id") or "") == oid:
            return str(o.get("state") or "").strip().lower()
    return None


def caption_change(was: Any, now: Any, limit: int = 16) -> tuple[str, str]:
    """The part of the caption that differs, as (before, after) in words:
    ('leaks fuel onto a rural road', 'stands on a rural road beside a puddle
    of spilled fuel'). ('', '') when the two are the same or not text."""
    if not (isinstance(was, str) and isinstance(now, str)):
        return "", ""
    a, b = was.split(), now.split()
    if a == b:
        return "", ""
    ops = [o for o in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
           if o[0] != "equal"]
    if not ops:
        return "", ""
    i0, i1, j0, j1 = ops[0][1], ops[-1][2], ops[0][3], ops[-1][4]

    def cut(words: list[str]) -> str:
        return " ".join(words) if len(words) <= limit else " ".join(words[:limit]) + " …"
    return cut(a[i0:i1]), cut(b[j0:j1])


def trail(oid: str, was: Any, steps: Any) -> list[dict]:
    """What every try on the scene shows about ONE thing's state.
    `steps`: [(column, after run in the before run's names)], in order.
    [{"index", "unit", "own": the try was on this thing, "state": its word
      in that run (None = not listed), "changed": it differs from before}]"""
    out = []
    for item in (steps if isinstance(steps, list) else []):
        if not (isinstance(item, (tuple, list)) and len(item) == 2):
            continue
        col, after = item
        col = col if isinstance(col, dict) else {}
        unit = [str(x) for x in (col.get("unit") if isinstance(col.get("unit"), list) else [])
                if isinstance(x, str) and x] or [str(col.get("target") or "")]
        now = _state(after, oid)
        out.append({"index": col.get("index"), "units": unit,
                    "unit": col.get("unit_label") or " + ".join(unit),
                    "own": oid in unit, "state": now,
                    "changed": now is None or now != was})
    return out


def rests_on(rows: Any) -> dict:
    """{"ruled_out": [...], "found": [...]} from a thing's trail.
        a try ON it, and its word held        -> not the edit itself
        a try on ANOTHER thing, word held     -> not that thing
        a try on ANOTHER thing, word changed  -> it rests on that thing
    A try on it that DID change the word says nothing here."""
    ruled, found = [], []
    for r in (rows if isinstance(rows, list) else []):
        if not isinstance(r, dict):
            continue
        if r.get("own"):
            if not r.get("changed") and THE_EDIT not in ruled:
                ruled.append(THE_EDIT)
            continue
        name = str(r.get("unit") or "")
        if not name:
            continue
        bucket = found if r.get("changed") else ruled
        if name not in bucket:
            bucket.append(name)
    # found in one try and held in another: it is not a clean answer
    return {"ruled_out": [x for x in ruled if x not in found], "found": found}


def pills(oid: Any, state: Any, rows: Any) -> dict:
    """ONE PILL PER TRY, for the block's "Rests on" and "Not on" lines
    (Sunny, 2026-12-03, C: the leak shut off alone kept "leaking", the puddle
    removed alone kept it, both together gave "stationary"; the block read
    "Rests on:" empty and "Not on: ... spill_1"):
        {"rests":  [tries after which the word CHANGED],
         "not_on": [tries after which it HELD]}
    each {"index", "label", "ids"}. A try on the thing itself is said by its
    state ('tanker_truck_1 · leaking'), with whatever else that try changed
    ('+ spill_1'): a pill of two things says it took both. Never raises."""
    oid, state = str(oid or ""), str(state or "")
    rests, not_on = [], []
    for r in (rows if isinstance(rows, list) else []):
        if not isinstance(r, dict):
            continue
        units = [str(x) for x in (r.get("units") if isinstance(r.get("units"), list) else [])
                 if isinstance(x, str) and x]
        if r.get("own"):
            others = [u for u in units if u != oid]
            label = " + ".join([f"{oid} \u00b7 {state}" if state else oid] + others)
            ids = [oid] + others
        else:
            label, ids = str(r.get("unit") or " + ".join(units)), units
        if not label:
            continue
        (rests if r.get("changed") else not_on).append(
            {"index": r.get("index"), "label": label, "ids": ids})
    said = {p["label"] for p in rests}
    return {"rests": rests, "not_on": [p for p in not_on if p["label"] not in said]}


def claim_mark(x: Any, found: Any) -> str:
    """How a thing the model claimed stands after the tries: 'yes' (a try on
    it alone changed the word), 'half' (only together with something else),
    'no' (a try on it alone left the word), '' (not tried)."""
    found = found if isinstance(found, dict) else {}
    x = str(x or "")

    def has(key: str, alone: bool) -> bool:
        return any(isinstance(p, dict) and isinstance(p.get("ids"), list) and x in p["ids"]
                   and (len(p["ids"]) == 1) == alone
                   for p in (found.get(key) if isinstance(found.get(key), list) else []))
    if not x:
        return ""
    return ("yes" if has("rests", True) else "half" if has("rests", False)
            else "no" if has("not_on", True) else "")


def attention(before: Any, one: Any, after: Any, edit: Any, col: Any, steps: Any,
              claims: Any = None) -> dict:
    """Everything the red block says about one unseen try. {} when the try
    was seen. Never raises."""
    if not is_unseen(edit):
        return {}
    one = one if isinstance(one, dict) else {}
    col = col if isinstance(col, dict) else {}
    oid = str(one.get("target") or "")
    was = str(edit.get("was") or "")
    follows = one.get("follows") if isinstance(one.get("follows"), dict) else {}
    try:
        cap_was, cap_now = caption_change(
            (before or {}).get("caption") if isinstance(before, dict) else "",
            one.get("edited_caption") or ((after or {}).get("caption")
                                          if isinstance(after, dict) else ""))
    except Exception:
        cap_was = cap_now = ""
    try:
        rows = trail(oid, was, steps)
        rest = rests_on(rows)
    except Exception:
        rows, rest = [], {"ruled_out": [], "found": []}
    claim = (claims if isinstance(claims, dict) else {}).get(str(one.get("index")))
    return {
        "index": one.get("index"), "object": oid, "state": was,
        "unit": col.get("unit_label") or oid,
        # what the try was: the recommendation carried out, or the plain kind
        "try": " ".join(str(follows.get("action") or "").split())
               or f"{oid} {one.get('kind') or 'removed'}",
        "by_rec": follows.get("rank"),
        # WHAT WE MEANT, as a state word from our own list of states (the
        # form's "intended" box): 'leaking -> sealed'. It reads the same in
        # any scene, where the caption's words do not (Sunny, 2026-12-03:
        # "we need more specifics... what we changed"; "you are making it
        # domain dependent"). '' when it was not given.
        "intended": str(one.get("intended_state") or "").strip().lower(),
        "picture_changed": bool(one.get("image_changed")),
        "caption_changed": bool(one.get("caption_changed")) and bool(cap_was or cap_now),
        "caption_was": cap_was, "caption_now": cap_now,
        "description": str(edit.get("description") or ""),
        "trail": rows, **rest, "pills": pills(oid, was, rows),
        "claim": claim if isinstance(claim, dict) else None,
    }


# ---- the model's own reason: a claim, to be tested --------------------------
CLAIMS_FILE = "state_claims.json"
# Shown to Sunny word for word on 2026-12-03, twice: first asking for free
# words (wired at "wire it"), then this one, which asks the model to PICK
# FROM ITS OWN LIST OF THINGS, so its claim is ids (domain-free, and each
# can be checked against a try on that thing). Built at "good. Now build it"
# on the layout whose last line reads "Model claims spill_1, caption".
CLAIM_PROMPT = (
    "Caption: \"{caption}\"\n\n"
    "You described {object} as \"{state}\".\n"
    "Which of these make you say \"{state}\"? Pick from: {ids}\n"
    "Answer as JSON: {{\"ids\": [\"...\"], \"caption\": true or false}}")


def read_claim(raw: Any, allowed: Any = None) -> dict:
    """{"ids": [things it picked], "caption": True | False} from what the
    model wrote; {} for anything that is not that (not JSON, a list, no
    usable key). A JSON object inside other text is found. `allowed`: the
    list it was asked to pick from; an id that is not on it is dropped (it
    may never add a thing). An answer that picks nothing and says the
    caption plays no part is still an answer."""
    text = raw if isinstance(raw, str) else ""
    got: Any = raw if isinstance(raw, dict) else None
    if got is None and text:
        try:
            got = json.loads(text)
        except ValueError:
            a, b = text.find("{"), text.rfind("}")
            try:
                got = json.loads(text[a:b + 1]) if 0 <= a < b else None
            except ValueError:
                got = None
    if not isinstance(got, dict) or not ("ids" in got or "caption" in got):
        return {}
    ok = {str(x) for x in allowed} if isinstance(allowed, (list, tuple, set)) else None
    ids = []
    for x in (got.get("ids") if isinstance(got.get("ids"), list) else []):
        if isinstance(x, str) and x.strip() and (ok is None or x.strip() in ok) \
                and x.strip() not in ids:
            ids.append(x.strip())
    if not isinstance(got.get("ids"), list) and not isinstance(got.get("caption"), bool):
        return {}
    return {"ids": ids, "caption": got.get("caption") is True}


def load_claims(run_dir: Any) -> dict:
    """{try index as text: {"object", "state", "image", "caption"}} of one
    before run; {} when there is none or it cannot be read."""
    try:
        got = json.loads((Path(run_dir) / CLAIMS_FILE).read_text())
    except (OSError, ValueError, TypeError):
        return {}
    claims = got.get("claims") if isinstance(got, dict) else None
    return {k: v for k, v in (claims if isinstance(claims, dict) else {}).items()
            if isinstance(k, str) and isinstance(v, dict)}


def ask_claim(run_dir: Any, index: Any, obj: str, state: str, caption: str,
              llm: Callable[[str], str], ids: Any = None, names: Any = None) -> dict:
    """Ask the model which of its own things make it say that word, and
    store its answer as its CLAIM for that try. `llm(prompt) -> text` is the
    subject model looking at the edited picture (the caller binds the
    picture). `ids`: the things of that run it may pick from, in THAT run's
    own names (the model's own words). `names`: {that run's name: the before
    run's name}, so the stored claim speaks the before run's names like
    everything else on the screen. Returns the stored claim; {} when the
    answer cannot be read (nothing is stored, so it can be asked again)."""
    pick = [str(x) for x in (ids if isinstance(ids, (list, tuple)) else [])
            if isinstance(x, str) and x and x != obj]
    names = names if isinstance(names, dict) else {}
    try:
        raw = llm(CLAIM_PROMPT.format(caption=" ".join(str(caption or "").split()),
                                      object=obj, state=state, ids=", ".join(pick)))
    except Exception:
        return {}
    said = read_claim(raw, pick)
    if not said:
        return {}
    claim = {"object": str(names.get(obj, obj)), "state": state,
             "ids": [str(names.get(x, x)) for x in said["ids"]], "caption": said["caption"]}
    d = Path(run_dir)
    have = load_claims(d)
    have[str(index)] = claim
    (d / CLAIMS_FILE).write_text(json.dumps({"prompt": CLAIM_PROMPT, "claims": have}, indent=1))
    return claim


def _subject_looking_at(after_dir: Any, subject: Any = None) -> Callable[[str], str]:
    """`llm(prompt)` = the subject model with the EDITED picture of that run
    in front of it (the same call the recommendation stage makes)."""
    import base64
    import mimetypes
    from agentic import models, ui_intervene
    from agentic.recommend import _query_vlm
    if isinstance(subject, str) and subject:
        models.set_subject(subject)
    img = ui_intervene.scene_image(Path(after_dir))
    url = None
    if img is not None:
        mime = mimetypes.guess_type(str(img))[0] or "image/jpeg"
        url = f"data:{mime};base64,{base64.b64encode(img.read_bytes()).decode()}"
    return lambda prompt: _query_vlm(prompt, image_contents=url, temperature=0.0)


_LOCK = threading.Lock()


def ask_run(base_dir: Any, runs_dir: Any, llm_for: Any = None) -> dict:
    """Ask the model for its reason on every unseen try of this run that has
    no stored claim yet. `llm_for(after_dir, subject) -> llm` (the subject
    model with that run's picture, by default). {"asked", "stored", "of"}.
    A try that already has a claim is never asked again."""
    from agentic import grounding4, ui_intervene
    base_dir, runs_dir = Path(base_dir), Path(runs_dir)
    tries = [t for t in ui_intervene.load_tries(base_dir)
             if isinstance(t, dict) and t.get("status") == "measured" and t.get("after_run")]
    before, pairs = ui_intervene.try_pairs(base_dir, runs_dir, tries)
    tbl = grounding4.table(before, pairs)
    asked = stored = of = 0
    with _LOCK:
        have = load_claims(base_dir)
        for col, (one, after) in zip(tbl["columns"], pairs):
            a = col.get("attention") if col.get("unseen") else None
            if not (isinstance(a, dict) and a.get("object")):
                continue
            of += 1
            if isinstance((have.get(str(one.get("index"))) or {}).get("ids"), list):
                continue                       # asked already (an older, free-word claim is asked again)
            after_dir = runs_dir / str(one.get("after_run"))
            subject = (one.get("settings") or {}).get("subject") \
                if isinstance(one.get("settings"), dict) else None
            try:
                llm = (llm_for or _subject_looking_at)(after_dir, subject)
            except Exception:
                continue
            caption = one.get("edited_caption") or (after.get("caption")
                                                    if isinstance(after, dict) else "")
            # the question speaks the EDITED run's own names (the model's own
            # words there); the tracking's renaming is undone for it and
            # applied again to what comes back
            ren = after.get("renamed") if isinstance(after, dict) \
                and isinstance(after.get("renamed"), dict) else {}
            own = {str(v): str(k) for k, v in ren.items()}       # before name -> that run's name
            things = [str(o.get("object_id")) for o in (after.get("detected_objects") or [])
                      if isinstance(o, dict) and o.get("object_id")] \
                if isinstance(after, dict) else []
            asked += 1
            if ask_claim(base_dir, one.get("index"), own.get(a["object"], a["object"]),
                         a["state"], caption, llm,
                         ids=[own.get(x, x) for x in things],
                         names={str(k): str(v) for k, v in ren.items()}):
                stored += 1
    return {"asked": asked, "stored": stored, "of": of}


def ask_in_background(base_dir: Any, runs_dir: Any, after: Any = None) -> Any:
    """Start `ask_run` in a thread of its own (after `after`, another thread,
    has finished: the two models are not asked at once). Whatever goes wrong
    there is dropped; the block then simply has no "own reason" line."""
    def work() -> None:
        try:
            if after is not None:
                after.join(600)
            ask_run(base_dir, runs_dir)
        except Exception:
            pass
    t = threading.Thread(target=work, name="state-claim", daemon=True)
    t.start()
    return t


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "exports" / "agentic_runs"
    for name in sys.argv[1:]:
        print(name, ask_run(root / name, root))
