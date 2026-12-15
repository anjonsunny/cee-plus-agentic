"""Automatic tries, the small run: three picks on one finished run, each
edited by the image-edit model, each saved as an ordinary try.

    a finished run (the before side)
        -> three picks              (recs' graph, the model's own graph, unrelated)
        -> one edit line each       ("Remove X." and nothing more)
        -> the edit model           (mflux, FLUX.2 klein; a separate program)
        -> the caption, rewritten   (the small text model)
        -> the after runs           (the same path a hand try takes)

Two stages, because the edit model and the subject model take turns in
memory (Sunny, 2026-12-14): `--edit` makes the pictures and captions and
writes plan.json; `--run` starts the after runs from it. Between the two a
person can look at the pictures.

    python -m agentic.auto4 ui_3b05a27e --edit
    python -m agentic.auto4 ui_3b05a27e --run

Nothing here builds a prompt for the subject model. The two prompts below
go to the edit model and to the small text model, and Sunny has read them.
Every auto try says so: `edit_source` is "auto" and `auto` keeps the pick's
reason and the two prompts as they were sent.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from agentic import intervention4 as iv4
from agentic import ui_intervene as uiv

PICK_RECS, PICK_OWN, PICK_UNRELATED = "recs' graph", "own graph", "unrelated"
AUTO = "auto"
PLAN_FILE = "plan.json"
ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "exports" / "agentic_runs"
EDITS_DIR = ROOT / "exports" / "auto_edits"

# ── the two prompts (read by Sunny, 2026-12-14) ─────────────────────────
# The edit line says ONLY what to remove (Sunny, 2026-12-14). A first
# version carried out a recommendation ("Show the scene after this was done:
# deploy fire suppression ..."): the edit model drew the crews and the
# equipment, and more smoke. Other kinds of edit come later.
REMOVE_LINE = "Remove {thing}. Keep everything else the same."
CAPTION_PROMPT = """This caption describes a picture:
{caption}

The picture was then changed: {edit_line}

Rewrite the caption so it describes only the changed picture.
Do not mention the change or what was there before.
Keep everything else word for word."""

# the edit model: a separate program in its own environment
MFLUX_BIN = os.getenv("AGENTIC_MFLUX",
                      "/Users/sunny/miniconda3/envs/mflux/bin/mflux-generate-flux2-edit")
EDIT_MODEL = os.getenv("AGENTIC_EDIT_MODEL", "/Users/sunny/models/flux2-klein-9b-q8")
EDIT_BASE = os.getenv("AGENTIC_EDIT_BASE", "flux2-klein-9b")
EDIT_STEPS, EDIT_SEED = 4, 1


def _dict(x: Any) -> dict:
    return x if isinstance(x, dict) else {}


def _list(x: Any) -> list:
    return x if isinstance(x, list) else []


def _objects(info: Any) -> dict[str, dict]:
    res = _dict(_dict(info).get("result"))
    return {str(o.get("object_id")): o for o in _list(res.get("detected_objects"))
            if isinstance(o, dict) and str(o.get("object_id") or "")}


def _candidates(info: Any) -> list[str]:
    return [str(c.get("object_id")) for c in _list(_dict(info).get("candidates"))
            if isinstance(c, dict) and str(c.get("object_id") or "")]


# ── names an edit model can read ────────────────────────────────────────
DESC_WORDS = 16      # "Brief. Not too long." (Sunny, 2026-12-15)


def plain_name(info: Any, oid: Any) -> str:
    """'the person (man visible at an upper window, waving his hand for
    help)' for person_1: an id means nothing to an edit model, and a label
    alone does not say which one. The words in brackets are the subject
    model's own description of the thing, cut to DESC_WORDS words; a thing
    with no description is 'the rubble'. ALWAYS given (Sunny, 2026-12-15:
    'remove the person' took the two officers and left the man)."""
    objs = _objects(info)
    o = objs.get(str(oid))
    if o is None:
        return str(oid or "").replace("_", " ").strip() or "the object"
    label = str(o.get("label") or oid).replace("_", " ").strip()
    desc = " ".join(str(o.get("description") or "").split()[:DESC_WORDS]).strip(" ,;.")
    return f"the {label}" + (f" ({desc})" if desc else "")


def things_of(pick: Any) -> list[str]:
    """The things one removal takes out: the target, then the ones that go
    with it (`also`). Never raises."""
    pick = _dict(pick)
    if not str(pick.get("target") or ""):
        return []
    out = [str(pick.get("target"))]
    for o in pick.get("also") if isinstance(pick.get("also"), (list, tuple)) else []:
        if isinstance(o, str) and o and o not in out:
            out.append(o)
    return [o for o in out if o]


def things_label(pick: Any) -> str:
    """'police_officer_1 + police_officer_2' for a removal of two."""
    return " + ".join(things_of(pick))


def edit_line(info: Any, pick: Any) -> str:
    """The one line the edit model gets for a pick. "" when it has none.
    A removal of several things names each: 'Remove A and B. Keep ...'."""
    names = [plain_name(info, o) for o in things_of(pick)]
    if not names:
        return ""
    thing = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return REMOVE_LINE.format(thing=thing)


MAX_TOGETHER = 3     # more things in one edit and the edit model gets unreliable


def with_it(info: Any, rank: Any, target: Any) -> list[str]:
    """The others that go out WITH `target` when recommendation `rank` is
    tested, or shown as done, through one it protects (Sunny, 2026-12-15):
    every protected one its ACTION NAMES, that can realistically be removed,
    MAX_TOGETHER things in all. Read off the rec's own record only (who it
    protects, what its action names): nothing about any kind of scene. []
    when the target is the rec's hazard, or it names nobody else."""
    try:
        from agentic import traj4
        rec = uiv.rec_of(info, rank)
        if rec is None or isinstance(rank, bool):
            return []
        _hz, victims = uiv._quad_ends(rec)
        target = str(target or "")
        if target not in victims:
            return []
        others = [o for o in traj4.acts_on_all(info, rank)
                  if o in victims and o != target and realistic(info, o)]
        return others[:MAX_TOGETHER - 1]
    except Exception:
        return []


# ── the three picks ─────────────────────────────────────────────────────
def _stage4_picks(info: Any) -> dict:
    try:
        s4 = json.loads((Path(str(_dict(info).get("dir") or "")) / "stage4.json").read_text())
    except (OSError, ValueError):
        return {}
    return _dict(_dict(s4).get("picks"))


def _id_of(x: Any) -> str:
    x = _dict(x)
    return str(x.get("object_id") or x.get("threat") or "").split(" · ")[0].strip()


def recs_order(info: Any, picks: Any = None) -> list[str]:
    """Hazards by the recommendations' graph: the code's pick, then its
    ranked list."""
    p = _dict(picks) if picks is not None else _stage4_picks(info)
    out = [_id_of(p.get("a_pick"))] + [_id_of(x) for x in _list(p.get("a_ranked"))]
    return list(dict.fromkeys(x for x in out if x))


def own_order(info: Any, picks: Any = None) -> list[str]:
    """Hazards by the model's own graph: its pick, then the sources of its
    arrows, most arrows first."""
    p = _dict(picks) if picks is not None else _stage4_picks(info)
    res = _dict(_dict(info).get("result"))
    count: dict[str, int] = {}
    for e in _list(_dict(res.get("graph_b")).get("edges")):
        if isinstance(e, dict) and e.get("valid", True):
            s = str(e.get("source") or "").split(" · ")[0].strip()
            if s:
                count[s] = count.get(s, 0) + 1
    ranked = sorted(count, key=lambda k: -count[k])
    return list(dict.fromkeys(x for x in [_id_of(p.get("b_pick"))] + ranked if x))


BACKDROP = 0.20      # a box over a fifth of the picture is a backdrop, not a thing


def _area_share(info: Any, oid: Any) -> float:
    """The share of the picture a thing's box covers; 0 when not known."""
    res = _dict(_dict(info).get("result"))
    b = _dict(_objects(info).get(str(oid))).get("bbox")
    size = _list(res.get("image_size"))
    try:
        whole = float(size[0]) * float(size[1])
        area = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    except (TypeError, ValueError, IndexError):
        return 0.0
    return area / whole if whole > 0 else 0.0


def unrelated(info: Any, taken: Any = ()) -> str:
    """A thing no acting recommendation names, among the things that can be
    tried: one no arrow touches before one an arrow ends at, then the one
    with the biggest box. A backdrop (a road, the ground: a box over a
    fifth of the picture) is never picked: other things stand on it, so it
    cannot be taken out with everything else kept. "" when there is none."""
    named: set[str] = set()
    for r in uiv._acting_recs(info):
        hz, victims = uiv._quad_ends(r)
        named |= {hz, *victims}
    res = _dict(_dict(info).get("result"))
    try:
        src, tgt = iv4._graph_ends(res)
    except Exception:
        src, tgt = set(), set()
    objs = _objects(info)

    def area(oid: str) -> float:
        b = _dict(objs.get(oid)).get("bbox")
        try:
            return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
        except (TypeError, ValueError, IndexError):
            return 0.0
    size = _list(res.get("image_size"))
    try:
        whole = float(size[0]) * float(size[1])
    except (TypeError, ValueError, IndexError):
        whole = 0.0
    free = [c for c in _candidates(info)
            if c not in named and c not in src and c not in set(taken)
            and not (whole > 0 and area(c) / whole > BACKDROP)]
    free.sort(key=lambda c: (c in tgt, -area(c)))
    return free[0] if free else ""


# kinds of thing nobody takes away from a scene, whatever their size in the
# picture (Sunny, 2026-12-14: "not a kind that is never taken away")
NEVER_REMOVED = {"building", "house", "road", "bridge", "ground", "river", "sea"}


def realistic(info: Any, oid: Any) -> bool:
    """True when taking this thing out of the picture is a realistic edit:
    it can be tried, it is not a backdrop (over a fifth of the picture) and
    it is not a kind that is never taken away."""
    oid = str(oid or "")
    if oid not in set(_candidates(info)) or _area_share(info, oid) > BACKDROP:
        return False
    label = str(_dict(_objects(info).get(oid)).get("label") or "").lower().replace(" ", "_")
    stem = re.sub(r"_\d+$", "", oid.lower())
    return not ({label, stem, label.split("_")[-1], stem.split("_")[-1]} & NEVER_REMOVED)


def removal_for(info: Any, hz: Any, used: Any = ()) -> str:
    """What to remove to test hazard `hz` (Sunny, 2026-12-14): the hazard
    itself when that is realistic; if not, one it threatens, the one a
    recommendation about it acts on before the others. "" when neither end
    can realistically be taken out."""
    from agentic import traj4
    hz, used = str(hz or ""), set(used)
    ok = lambda o: bool(o) and o not in used and realistic(info, o)   # noqa: E731
    if ok(hz):
        return hz
    unit = set(uiv.pick_unit(info, hz)) | {hz}
    about = [r for r in uiv._acting_recs(info) if uiv._quad_ends(r)[0] in unit]
    for r in about:
        on = traj4.acts_on(info, r.get("rank"))
        for v in [on, *uiv._quad_ends(r)[1]]:
            if v not in unit and ok(v):
                return v
    return ""


def rec_target(info: Any, rank: Any) -> tuple[str, str]:
    """(what to remove to test recommendation `rank`, the hazard it is
    about): the rec's hazard when that is realistic; if not, the one its
    action is done to, then the others it protects. ("", hazard) when
    nothing of it can realistically be taken out."""
    from agentic import traj4
    rec = next((r for r in uiv._acting_recs(info) if r.get("rank") == rank
                and not isinstance(rank, bool)), None)
    if rec is None:
        return "", ""
    hz, victims = uiv._quad_ends(rec)
    for o in [hz, traj4.acts_on(info, rank), *victims]:
        if o and realistic(info, o):
            return o, hz
    return "", hz


def one_tests(info: Any, tried: Any = (), unseen: Any = ()) -> list[dict]:
    """One row per recommendation, for the 'test' buttons (Sunny,
    2026-12-14: "a button for each rec that says test it"):
      {"rank", "target", "about", "tested", "also": other ranks the same
       removal tests}
    then one row {"rank": None, "target"} for an unrelated thing not tried
    yet (the spurious bar needs one). `tried`: the things already removed
    on this step. `unseen`: things whose removal the model did not see (it
    still named them): such a try tested nothing, so the rec can be tested
    again and its row says "again". Never raises."""
    out: list[dict] = []
    try:
        done: set[str] = set()
        for t in tried or ():
            done |= set(uiv.pick_unit(info, str(t))) | {str(t)}
        lost = {str(u) for u in (unseen or ())} if isinstance(unseen, (list, tuple, set)) else set()
        for r in uiv._acting_recs(info):
            target, hz = rec_target(info, r.get("rank"))
            out.append({"rank": r.get("rank"), "target": target, "about": hz,
                        "with": with_it(info, r.get("rank"), target),
                        "tested": bool(target) and target in done, "also": [],
                        "again": bool(target) and target in lost and target not in done})
        for a in out:
            a["also"] = [b["rank"] for b in out
                         if b is not a and a["target"] and b["target"] == a["target"]]
        u = unrelated(info, done | {a["target"] for a in out if a["target"]})
        if u:
            out.append({"rank": None, "target": u, "about": "", "tested": False, "also": []})
    except Exception:
        return out
    return out


MAX_DRAWS = 2      # a thing the model still saw is drawn once more, then left


def all_tests(info: Any, tried: Any = (), unseen: Any = (), plan: Any = ()) -> list[dict]:
    """TEST ALL RECS (Sunny, 2026-12-15): the removals still to make on a
    step so every recommendation has its own try: one per rec, shared when
    two recs are tested by the same thing, then one unrelated thing when
    none was tried yet. A thing already drawn MAX_DRAWS times is left.
    `plan`: the step's plan items (for the draws so far). Never raises."""
    out: list[dict] = []
    try:
        rows = one_tests(info, tried, unseen)
        draws: dict[str, int] = {}
        for x in plan or ():
            if isinstance(x, dict) and x.get("status") in ("ready", "running", "done"):
                draws[str(x.get("target"))] = draws.get(str(x.get("target")), 0) + 1
        recs = [r for r in rows if r.get("rank") is not None]
        for r in recs:
            t = r.get("target")
            if not t or r.get("tested") or draws.get(t, 0) >= MAX_DRAWS \
                    or any(o["target"] == t for o in out):
                continue
            out.append({"why": f"rec #{r['rank']}", "target": t, "kind": uiv.REMOVED,
                        "follow": None, "seed": EDIT_SEED + draws.get(t, 0),
                        **({"also": r["with"]} if r.get("with") else {}),
                        **({"about": r["about"]} if r.get("about") else {})})
        # an unrelated thing: only when none of the things tried is one
        own: set[str] = set()
        for r in recs:
            for k in (r.get("target"), r.get("about")):
                if k:
                    own |= set(uiv.pick_unit(info, str(k))) | {str(k)}
        seen = {str(t) for t in (tried or ())} if isinstance(tried, (list, tuple, set)) else set()
        free = next((r for r in rows if r.get("rank") is None and r.get("target")), None)
        if free and not (seen - own):
            out.append({"why": PICK_UNRELATED, "target": free["target"], "kind": uiv.REMOVED,
                        "follow": None, "seed": EDIT_SEED})
    except Exception:
        return out
    return out


def step_todo(run: str, edits_dir: Path | None = None) -> list[dict]:
    """The removals 'test all recs' would make on this step now."""
    info = uiv.base_info(RUNS_DIR / run)
    if info is None:
        return []
    keep = load_plan(run, edits_dir)
    lost = unseen_on(run)
    tried = {str(x.get("target")) for x in keep
             if x.get("status") in ("ready", "running", "done")} - lost
    try:
        from agentic import traj4
        tried |= {str(t) for t in traj4.step_data(RUNS_DIR / run, RUNS_DIR).get("tested") or []}
    except Exception:
        pass
    return all_tests(info, tried, lost, keep)


def _test_all(run: str, say: Callable[[str], None], edits_dir: Path | None = None,
              again: bool = False) -> str:
    """Every removal of step_todo: the pictures, then the model on each.
    `again`: a thing the model still saw is drawn once more (full auto has
    nobody to look at the picture). "" or why nothing was done."""
    info = uiv.base_info(RUNS_DIR / run)
    if info is None:
        return "this step's run cannot be read"
    for go in range(2 if again else 1):
        todo = step_todo(run, edits_dir)
        if not todo:
            return "" if go else "every recommendation of this step is tested already"
        if go:
            say("drawn again: " + ", ".join(t["target"] for t in todo))
        keep = load_plan(run, edits_dir)
        items = stage_edit(info, edits_dir, say=say, todo=todo, keep=keep)
        new = {x.get("n") for x in items[len(keep):] if x.get("status") == "ready"}
        if new:
            stage_run(run, edits_dir, say=say, only=new)
    return ""


def unseen_on(run: str) -> set[str]:
    """The things removed on this step that the model still named after
    (and no other try of them was seen). Empty when it cannot be read."""
    try:
        from agentic import traj4
        return {str(u) for u in traj4.step_data(RUNS_DIR / run, RUNS_DIR).get("unseen") or []}
    except Exception:
        return set()


def _one_step(run: str, rank: Any, say: Callable[[str], None],
              edits_dir: Path | None = None) -> str:
    """ONE try on this step: the removal that tests rec `rank` (None: an
    unrelated thing). The picture, then the model. "" or why not."""
    info = uiv.base_info(RUNS_DIR / run)
    if info is None:
        return "this step's run cannot be read"
    keep = load_plan(run, edits_dir)
    tried = {str(x.get("target")) for x in keep if x.get("status") in ("ready", "running", "done")}
    lost = unseen_on(run)
    tried -= lost
    row = next((x for x in one_tests(info, tried, lost) if x["rank"] == rank), None)
    if row is None or not row["target"]:
        return "nothing of this recommendation can realistically be removed"
    if row["tested"]:
        return f"{row['target']} was removed on this step already"
    # a second go at the same thing is another draw of the picture
    before = sum(1 for x in keep if str(x.get("target")) == row["target"])
    todo = [{"why": f"rec #{rank}" if rank is not None else PICK_UNRELATED,
             "target": row["target"], "kind": uiv.REMOVED, "follow": None,
             "seed": EDIT_SEED + before,
             **({"also": row["with"]} if row.get("with") else {}),
             **({"about": row["about"]} if row["about"] else {})}]
    items = stage_edit(info, edits_dir, say=say, todo=todo, keep=keep)
    new = items[-1] if items else {}
    if new.get("status") != "ready":
        return "the picture was not made: " + str(new.get("why_failed") or "no reason given")
    stage_run(run, edits_dir, say=say, only={new.get("n")})
    now = next((x for x in load_plan(run, edits_dir) if x.get("n") == new.get("n")), {})
    return "" if now.get("status") == "done" else (
        "the model was not asked: " + str(now.get("why_failed") or "the run did not finish"))


def picks(info: Any, stage4_picks: Any = None) -> list[dict]:
    """Up to three picks, each a different thing, each REMOVED:
    [{"why", "target", "kind", "follow": None, "about"}]. The top hazard of
    the recommendations' graph, the top hazard of the model's own graph (the
    next one down when it is the same thing), and one unrelated thing. For a
    hazard that cannot realistically be removed (a building), the one it
    threatens is removed instead; `about` names the hazard the pick tests.
    Never raises; a run that names nothing gives []."""
    if not isinstance(info, dict):
        return []
    out: list[dict] = []
    used: set[str] = set()
    try:
        can = set(_candidates(info))
        both = recs_order(info, stage4_picks) + own_order(info, stage4_picks)
        for why, order in ((PICK_RECS, recs_order(info, stage4_picks)),
                           (PICK_OWN, own_order(info, stage4_picks))):
            for hz in dict.fromkeys(order + both):
                if hz in used:
                    continue
                target = removal_for(info, hz, used)
                if not target or target not in can:
                    continue
                out.append({"why": why, "target": target, "kind": uiv.REMOVED, "follow": None,
                            "about": hz})
                # hazards the model called one and the same count as one thing;
                # a hazard tested through the one it threatens is tested
                # (removed itself). A hazard tested through the one it threatens
                # leaves the hazards beside it free to be picked
                used |= {hz, target} | (set(uiv.pick_unit(info, hz)) if target == hz else set())
                break
        u = unrelated(info, used)
        if u:
            out.append({"why": PICK_UNRELATED, "target": u, "kind": uiv.REMOVED, "follow": None})
    except Exception:
        return out
    return out


# ── the caption ─────────────────────────────────────────────────────────
def _ask_text(prompt: str) -> str:
    """One answer from the small text model (never the subject)."""
    import requests

    from agentic import models as _models
    url = os.getenv("QWEN_API_URL", "http://localhost:11434/v1/chat/completions")
    r = requests.post(url, json={"model": _models.DIALOGUE_MODEL, "temperature": 0,
                                 "messages": [{"role": "user", "content": prompt}]},
                      timeout=int(os.getenv("QWEN_TIMEOUT", "600")))
    r.raise_for_status()
    return str(r.json()["choices"][0]["message"].get("content") or "")


def clean_caption(raw: Any, original: Any) -> str:
    """The rewritten caption out of the text model's answer, or "" when the
    answer cannot be used: not text, empty, several paragraphs, or far
    longer than the original. The original again is a good answer: the
    caption never mentioned the thing that was removed."""
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    text = re.sub(r"^(rewritten\s+)?caption\s*:\s*", "", text, flags=re.I).strip()
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if len(lines) != 1:
        return ""
    text = lines[0].strip("\"'“” ").strip()
    orig = " ".join(str(original or "").split())
    if not text or len(text) > max(200, 3 * len(orig)):
        return ""
    return text


def rewrite_caption(caption: str, line: str, ask: Callable[[str], str] | None = None
                    ) -> tuple[str, str]:
    """(the new caption or "", the prompt as sent)."""
    prompt = CAPTION_PROMPT.format(caption=" ".join(str(caption or "").split()),
                                   edit_line=line)
    try:
        raw = (ask or _ask_text)(prompt)
    except Exception:
        return "", prompt
    return clean_caption(raw, caption), prompt


# ── the edit model ──────────────────────────────────────────────────────
def edit_size(width: Any, height: Any) -> tuple[int, int]:
    """The size the edit model is asked for: the picture's own, each side
    rounded UP to a multiple of 16 (it accepts nothing else)."""
    def up(x: Any) -> int:
        try:
            n = int(x)
        except (TypeError, ValueError):
            n = 0
        return max(16, -(-n // 16) * 16)
    return up(width), up(height)


def edit_command(image: Any, line: str, out: Any, size: tuple[int, int],
                 seed: int = EDIT_SEED) -> list[str]:
    return [MFLUX_BIN, "--model", EDIT_MODEL, "--base-model", EDIT_BASE,
            "--image-paths", str(image), "--prompt", line,
            "--width", str(size[0]), "--height", str(size[1]),
            "--steps", str(EDIT_STEPS), "--seed", str(seed), "--output", str(out)]


def make_edit(image: Path, line: str, out: Path,
              run: Callable[..., Any] | None = None, seed: int = EDIT_SEED) -> str:
    """Make one edited picture, saved at the ORIGINAL's size (so a box at
    the same place means the same place). Returns "" or a plain reason."""
    try:
        from PIL import Image
        with Image.open(image) as im:
            size = im.size
    except Exception:
        return "the original picture could not be read"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_name(out.stem + "__raw.png")
    try:
        done = (run or subprocess.run)(edit_command(image, line, raw, edit_size(*size), seed),
                                       capture_output=True, text=True, timeout=1800)
    except Exception as exc:
        return f"the edit model could not be started: {exc}"
    if getattr(done, "returncode", 1) != 0 or not raw.exists():
        tail = str(getattr(done, "stderr", "") or "").strip().splitlines()[-1:] or [""]
        return "the edit model made no picture" + (f": {tail[0][:160]}" if tail[0] else "")
    try:
        with Image.open(raw) as im:
            im.convert("RGB").resize(size, Image.LANCZOS).save(out)
        raw.unlink()
    except Exception:
        return "the edited picture could not be read"
    return ""


# ── stage 1: pictures and captions ──────────────────────────────────────
def _seed(item: Any) -> int:
    s = _dict(item).get("seed")
    return s if isinstance(s, int) and not isinstance(s, bool) else EDIT_SEED


def plan_dir(run: str, edits_dir: Path | None = None) -> Path:
    return Path(edits_dir or EDITS_DIR) / str(run)


def load_plan(run: str, edits_dir: Path | None = None) -> list[dict]:
    try:
        data = json.loads((plan_dir(run, edits_dir) / PLAN_FILE).read_text())
    except (OSError, ValueError):
        return []
    return [x for x in _list(_dict(data).get("items")) if isinstance(x, dict)]


def save_plan(run: str, items: list[dict], edits_dir: Path | None = None) -> None:
    d = plan_dir(run, edits_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / PLAN_FILE).write_text(json.dumps({"run": run, "items": items}, indent=1))


def stage_edit(info: dict, edits_dir: Path | None = None,
               ask: Callable[[str], str] | None = None,
               run: Callable[..., Any] | None = None,
               say: Callable[[str], None] = print,
               todo: list[dict] | None = None, keep: list[dict] | None = None) -> list[dict]:
    """Make the picture and the caption of every pick and write plan.json.
    An item that failed keeps its reason and is not run later. `todo` gives
    the picks to make in place of the three; `keep` is the plan so far,
    which the new items are added to."""
    items = list(keep or [])
    d = plan_dir(info["run"], edits_dir)
    new = [{**p, "n": n, "edit_line": edit_line(info, p), "status": "queued"}
           for n, p in enumerate(picks(info) if todo is None else todo, len(items) + 1)]
    items += new
    save_plan(info["run"], items, edits_dir)       # the page shows the list from the start
    for one in new:
        n, line = one["n"], one["edit_line"]
        out = d / f"{n}__{one['target']}.png"
        say(f"{n}. {one['why']}: {things_label(one)} \u00b7 {line}")
        one["status"] = "editing"
        save_plan(info["run"], items, edits_dir)
        why = "no edit line for this pick" if not line else \
            make_edit(Path(info["image"]), line, out, run=run, seed=_seed(one))
        if not why:
            one["image"] = str(out)
            cap, prompt = rewrite_caption(info.get("caption") or "", line, ask=ask)
            one["caption_prompt"] = prompt
            one["caption"] = cap
            # the caption never mentioned the thing: only the picture changed
            same = cap == " ".join(str(info.get("caption") or "").split())
            one["modality"] = "image" if same else "both"
            if not cap:
                why = "the caption was not rewritten"
        if why:
            one.update(status="failed", why_failed=why)
            say(f"   failed: {why}")
        else:
            one["status"] = "ready"
            say(f"   caption: {one['caption']}")
        save_plan(info["run"], items, edits_dir)   # each picture shows as soon as it is made
    save_plan(info["run"], items, edits_dir)
    return items


# ── stage 2: the after runs ─────────────────────────────────────────────
def auto_note(item: Any) -> dict:
    """What an auto try keeps about how it was made."""
    item = _dict(item)
    return {"why": item.get("why"),
            "edit_line": item.get("edit_line"),
            "caption_prompt": item.get("caption_prompt"),
            "edit_model": Path(EDIT_MODEL).name, "steps": EDIT_STEPS, "seed": _seed(item)}


def stage_run(run: str, edits_dir: Path | None = None,
              say: Callable[[str], None] = print, wait: float = 10.0,
              only: Any = None) -> list[dict]:
    """Start the after run of every ready item, one after the other, through
    the same code a hand try uses, and wait for each to be measured. `only`:
    the item numbers to run (a step's waiting picture is then left alone)."""
    import threading

    from agentic import ui
    items = load_plan(run, edits_dir)
    base = RUNS_DIR / run / "events.jsonl"
    if not items or not base.exists():
        say("nothing to run: make the edits first (--edit)")
        return items
    run_id = ui.start_replay(str(base))
    for one in items:
        if one.get("status") != "ready" or (only is not None and one.get("n") not in only):
            continue
        try:
            data = base64.b64encode(Path(one["image"]).read_bytes()).decode()
        except (OSError, KeyError, TypeError):
            one.update(status="failed", why_failed="the edited picture is gone")
            continue
        by_rec = one.get("follow") is not None
        why = ui.iv_start(run_id, one.get("target"),
                          "image" if one.get("modality") == "image" else "both",
                          one.get("caption"),
                          "data:image/png;base64," + data, Path(one["image"]).name,
                          uiv.BY_REC if by_rec else uiv.REMOVED, None,
                          one.get("follow"), things_of(one)[1:] or None,
                          edit_source=AUTO, auto=auto_note(one))
        if why:
            one.update(status="failed", why_failed=why)
            say(f"{one.get('n')}. not started: {why}")
            save_plan(run, items, edits_dir)
            continue
        one["status"] = "running"
        save_plan(run, items, edits_dir)
        t0 = time.time()
        while True:
            pending = ui.iv_poll(run)
            if pending is None:
                break
            one["after_run"] = "ui_" + str(pending.get("after_run_id") or "")
            say(f"{one.get('n')}. {one.get('target')}: {pending.get('progress') or 'starting'}")
            time.sleep(wait)
        one["status"] = "done"
        one["minutes"] = round((time.time() - t0) / 60, 1)
        save_plan(run, items, edits_dir)
        say(f"{one.get('n')}. {one.get('target')}: done in {one['minutes']} min")
    # the judge and the own-reason question run in threads of their own
    for t in threading.enumerate():
        if t.name in ("action-judge", "state-claim"):
            t.join(1800)
    return items


# ── the small panel (read only: it shows plan.json, it starts nothing) ──
STATUS_COL = {"ready": "#b45309", "running": "#2563eb", "done": "#15803d", "failed": "#b91c1c"}
STATUS_WORD = {"queued": "waiting", "editing": "making the picture",
               "ready": "edited, not run yet", "running": "running", "done": "run, saved as a try",
               "failed": "failed"}


def plan_key(run: Any, edits_dir: Path | None = None) -> str:
    """Changes when the plan of this run changes (its file's time)."""
    try:
        return f"{run}|{(plan_dir(str(run), edits_dir) / PLAN_FILE).stat().st_mtime}"
    except OSError:
        return f"{run}|none"


def plan_component(info: Any, edits_dir: Path | None = None) -> list:
    """The auto tries of the run on screen: per pick, why it was picked, the
    line the edit model got, the original and the edited picture side by
    side, the caption, and where it stands. [] when there is no plan."""
    from dash import html
    info = _dict(info)
    items = load_plan(str(info.get("run") or ""), edits_dir)
    if not items:
        return []
    before = uiv.small_image(info.get("image"), 420)
    small = {"fontSize": "11px", "color": "#475569"}
    rows = []
    for one in items:
        status = str(one.get("status") or "")
        how_ = (f"by rec #{one.get('follow')}" if one.get("follow") is not None else "removed")
        after = uiv.small_image(one.get("image"), 420) if one.get("image") else None
        pics = [html.Div([html.Div("original", style=small),
                          html.Img(src=before, style={"width": "100%", "borderRadius": "4px"})],
                         style={"flex": "1"}) if before else None,
                html.Div([html.Div("auto edit", style=small),
                          html.Img(src=after, style={"width": "100%", "borderRadius": "4px"})],
                         style={"flex": "1"}) if after else None]
        rows.append(html.Div([
            html.Div([
                html.Span(f"{one.get('n')}", style={"fontWeight": "700", "marginRight": "8px"}),
                html.Span(f"{one.get('target')} \u00b7 {how_}",
                          style={"fontWeight": "600", "fontSize": "13px"}),
                html.Span(f"picked from: {one.get('why')}", style={**small, "marginLeft": "10px"}),
                html.Span(STATUS_WORD.get(status, status), className="auto-status",
                          style={"marginLeft": "10px", "fontSize": "11px", "fontWeight": "700",
                                 "color": STATUS_COL.get(status, "#475569")}),
            ]),
            html.Div(["edit line: ", html.Span(str(one.get("edit_line") or ""),
                                               style={"color": "#0f172a"})],
                     className="auto-line", style={**small, "marginTop": "3px"}),
            html.Div([p for p in pics if p is not None],
                     style={"display": "flex", "gap": "8px", "marginTop": "4px"}),
            html.Div(["caption: ", html.Span(str(one.get("caption") or "\u2013"),
                                             style={"color": "#0f172a"})],
                     className="auto-caption", style={**small, "marginTop": "3px"}),
            html.Div(str(one.get("why_failed") or ""), className="auto-why",
                     style={"fontSize": "11px", "color": "#b91c1c"})
            if one.get("why_failed") else None,
        ], className="auto-item",
            style={"borderLeft": f"4px solid {STATUS_COL.get(status, '#94a3b8')}",
                   "padding": "6px 10px", "margin": "8px 0", "background": "#f8fafc"}))
    return [html.Details([
        html.Summary(f"AUTO TRIES \u00b7 {len(items)} picks",
                     style={"fontSize": "11.5px", "color": "#0f172a", "marginTop": "4px"}),
        html.Div("made from a terminal (python -m agentic.auto4 RUN --edit, then --run); "
                 "this block only shows them", style=small),
        *rows], className="auto-plan", open=True)]


# ── the whole path, from one start (the RUN button of the trajectory page) ─
STATUS_FILE = "trajectory.json"
STEP_MINUTES = 43          # about: four removals to test a step, and the step's own edit + run


EDIT_MIN, RUN_MIN = 2.5, 6.0     # measured on E: one edit, one run of the subject
TEST_MIN = 4 * (EDIT_MIN + RUN_MIN)     # testing a step: about four removals (every rec + one unrelated)
MAKE_MIN = EDIT_MIN + RUN_MIN           # making a step: one edit, one run


def unit_minutes(text: Any) -> float:
    """The minutes of work a progress line reports as finished: an edit
    (its caption, or its failure), or a run (done, or not started)."""
    t = str(text or "").strip()
    if t.startswith(("caption:", "failed:")):
        return EDIT_MIN
    if " done in " in t or "not started:" in t:
        return RUN_MIN
    return 0.0


def progress(status: Any) -> dict:
    """{"share": 0..1, "left": minutes or None} of a status; share None
    when the status says nothing about the work."""
    status = _dict(status)
    total, done = status.get("total_min"), status.get("done_min")
    ok = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (total, done))
    if not ok or total <= 0:
        return {"share": None, "left": None}
    share = max(0.0, min(1.0, done / total))
    return {"share": share, "left": max(0, int(round(total - min(done, total))))}


def load_status(root: Any, edits_dir: Path | None = None) -> dict:
    try:
        data = json.loads((plan_dir(str(root), edits_dir) / STATUS_FILE).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def alive(status: Any) -> bool:
    """True while the program that wrote this status is still running."""
    status = _dict(status)
    pid = status.get("pid")
    if status.get("state") != "running" or not isinstance(pid, int) or isinstance(pid, bool):
        return False
    try:
        os.kill(pid, 0)
    except (OSError, ValueError, OverflowError):
        return False
    return True


def _save_status(root: str, status: dict, edits_dir: Path | None = None) -> None:
    d = plan_dir(root, edits_dir)
    d.mkdir(parents=True, exist_ok=True)
    status["updated"] = time.time()
    status["version"] = int(status.get("version") or 0) + 1
    tmp = d / (STATUS_FILE + ".tmp")
    tmp.write_text(json.dumps(status, indent=1))
    tmp.replace(d / STATUS_FILE)


def _test_step(run: str, say: Callable[[str], None]) -> None:
    """The older test: the three picks (recs' graph, own graph, unrelated)."""
    info = uiv.base_info(RUNS_DIR / run)
    if info is not None:
        stage_edit(info, say=say)
        stage_run(run, say=say)


def _test_all_auto(run: str, say: Callable[[str], None]) -> None:
    _test_all(run, say, again=True)


def _edit_step(run: str, target: str, rank: Any, say: Callable[[str], None],
               seed: int = EDIT_SEED, edits_dir: Path | None = None,
               runner: Callable[..., Any] | None = None,
               ask: Callable[[str], str] | None = None) -> str:
    """The picture of recommendation `rank` of `run` done: the thing its
    action is done to is taken out. The picture waits in the plan (not run
    yet). "" or why not."""
    info = uiv.base_info(RUNS_DIR / run)
    if info is None:
        return "this step has no recommendations"
    if not target:
        return f"rec #{rank} names nothing that can be removed"
    if _area_share(info, target) > BACKDROP:
        return f"{target} fills too much of the picture to be removed"
    also = with_it(info, rank, target)             # 'pull A and B back' done: both are gone
    todo = [{"target": target, "why": f"step: rec #{rank} done", "kind": uiv.REMOVED,
             "follow": None, "step_rank": rank, "seed": seed, **({"also": also} if also else {})}]
    keep = [x for x in load_plan(run, edits_dir) if not _waits(x)]
    items = stage_edit(info, edits_dir=edits_dir, say=say, todo=todo, keep=keep,
                       run=runner, ask=ask)
    if items[-1].get("status") != "ready":
        return "the edit failed: " + str(items[-1].get("why_failed") or "")
    return ""


def _make_step(run: str, target: str, rank: Any, say: Callable[[str], None],
               seed: int = EDIT_SEED) -> str:
    """The picture of the recommendation done, and the model asked on it."""
    why = _edit_step(run, target, rank, say, seed)
    if not why:
        stage_run(run, say=say)
    return why


# ── step by step: one part at a time, a person in between ──────────────
FOLLOW_FILE = "follow.json"


def has_tries(run: Any, edits_dir: Path | None = None) -> bool:
    """True when this step's tries were made or are being made (a plan
    with only waiting or failed items is one that never got going)."""
    return any(x.get("status") in ("ready", "running", "done")
               for x in load_plan(str(run), edits_dir))


LIVE_WORD = {"queued": "waiting", "editing": "making the picture\u2026",
             "ready": "picture made \u00b7 waiting for the model",
             "running": "asking the model\u2026", "done": "done", "failed": "failed"}


def live(run: Any, edits_dir: Path | None = None) -> list[dict]:
    """The tries of a step as they stand, for the page to show while they
    are made: [{n, target, why, status, word, image, step}]."""
    out = []
    for x in load_plan(str(run), edits_dir):
        st = str(x.get("status") or "")
        word = LIVE_WORD.get(st, st)
        if st == "done" and isinstance(x.get("minutes"), (int, float)):
            word += f" \u00b7 {x['minutes']} min"
        if st == "failed" and x.get("why_failed"):
            word += f": {x['why_failed']}"
        why = str(x.get("why") or "")
        also = things_of(x)[1:]
        if x.get("about") and x.get("about") != x.get("target"):
            why += (f" \u00b7 tests {x['about']} through the one"
                    f"{'s' if also else ''} it threatens")
        out.append({"n": x.get("n"), "target": str(x.get("target") or ""), "also": also,
                    "why": why, "status": st, "word": word,
                    "image": str(x.get("image") or ""),
                    "after_run": str(x.get("after_run") or ""),
                    "step": x.get("step_rank") is not None})
    return out


def _waits(item: Any) -> bool:
    """A step's picture that is made and not run yet."""
    item = _dict(item)
    return item.get("step_rank") is not None and item.get("status") == "ready"


def pending(run: Any, edits_dir: Path | None = None) -> dict | None:
    """The picture of a step that waits for a yes: made, not run yet."""
    return next((x for x in load_plan(str(run), edits_dir) if _waits(x)), None)


def drop_pending(run: Any, edits_dir: Path | None = None) -> None:
    items = load_plan(str(run), edits_dir)
    if any(_waits(x) for x in items):
        save_plan(str(run), [x for x in items if not _waits(x)], edits_dir)


def follow_of(run: Any, edits_dir: Path | None = None) -> dict | None:
    """What is on record for the rec to follow at this step:
      {"rank", "how": "hand" | "trust" | "rank", "followed": bool}
    and, on a followed record that has them, "word" and "trust": what the
    rec read WHEN IT WAS FOLLOWED (see `set_follow`).
    `followed` False: a rec chosen, the step not taken yet. None: nothing
    on record, the rule proposes."""
    try:
        d = _dict(json.loads((plan_dir(str(run), edits_dir) / FOLLOW_FILE).read_text()))
    except (OSError, ValueError):
        return None
    rank = d.get("rank")
    if not isinstance(rank, int) or isinstance(rank, bool):
        return None
    how = d.get("how") if d.get("how") in ("hand", "trust", "rank") else "hand"
    out = {"rank": rank, "how": how, "followed": d.get("followed") is True}
    if out["followed"] and isinstance(d.get("word"), str) and d["word"].strip():
        t = d.get("trust")
        out["word"] = d["word"].strip()
        out["trust"] = float(t) if isinstance(t, (int, float)) and not isinstance(t, bool) else None
    return out


def picked(run: Any, edits_dir: Path | None = None) -> Any:
    """The rank on record for this step, or None: the rule proposes."""
    rec = follow_of(run, edits_dir)
    return rec["rank"] if rec else None


def set_follow(run: Any, rank: Any, how: str = "hand", followed: bool = False,
               edits_dir: Path | None = None, label: Any = None) -> None:
    """Write the record. THE PATH MOVES ONLY ON A RECORD WITH followed=True
    (Sunny, 2026-12-14: a test must never make a step, or swap one).
    `label` ({"word", "trust"}): what the rec read at that moment, kept on
    a FOLLOWED record so the timeline loads it and never works it out
    again (Sunny, 2026-12-15: "why not save it and load it")."""
    d = plan_dir(str(run), edits_dir)
    if rank is None:
        (d / FOLLOW_FILE).unlink(missing_ok=True)
        return
    d.mkdir(parents=True, exist_ok=True)
    rec = {"rank": rank, "how": how if how in ("hand", "trust", "rank") else "hand",
           "followed": bool(followed), "at": time.time()}
    label = _dict(label)
    if followed and isinstance(label.get("word"), str) and label["word"].strip():
        t = label.get("trust")
        rec["word"] = label["word"].strip()
        rec["trust"] = t if isinstance(t, (int, float)) and not isinstance(t, bool) else None
    (d / FOLLOW_FILE).write_text(json.dumps(rec))


def label_of(run: Any, rank: Any, runs_dir: Path | None = None) -> dict | None:
    """What rec `rank` of this step reads now, from its tries:
    {"word", "trust"}. None when it cannot be read (nothing is invented)."""
    try:
        from agentic import traj4
        runs_dir = Path(runs_dir or RUNS_DIR)
        s = traj4.step_data(runs_dir / str(run), runs_dir)
        row = next((r for r in s.get("take") or [] if r.get("rank") == rank), None)
        word = str(_dict(_dict(row).get("instruction")).get("word") or "")
        if not word:
            return None
        t = _dict(_dict(row).get("bars")).get("trust")
        return {"word": word,
                "trust": t if isinstance(t, (int, float)) and not isinstance(t, bool) else None}
    except Exception:
        return None


def set_picked(run: Any, rank: Any, edits_dir: Path | None = None) -> None:
    """A person chooses a rec. The same one again gives the choice back to
    the rule, unless the step was already taken with it (then nothing
    changes). Another one than the followed rec: the path ends here until
    that one is followed (the old branch stays on disk)."""
    rec = follow_of(run, edits_dir)
    if rank is None:
        set_follow(run, None, edits_dir=edits_dir)
    elif rec and rec["rank"] == rank:
        if not rec["followed"]:
            set_follow(run, None, edits_dir=edits_dir)
    else:
        set_follow(run, rank, "hand", False, edits_dir)


def mark_followed(run: Any, rank: Any, by: str = "hand", edits_dir: Path | None = None,
                  runs_dir: Path | None = None, label: Any = None) -> None:
    """The step was taken with this rec. A choice a person made keeps 'hand'.
    What the rec reads at this moment is saved with it."""
    rec = follow_of(run, edits_dir)
    how = "hand" if rec and rec["rank"] == rank and rec["how"] == "hand" else by
    set_follow(run, rank, how, True, edits_dir,
               label=label if label is not None else label_of(run, rank, runs_dir))


def stamp_label(run: Any, edits_dir: Path | None = None, runs_dir: Path | None = None) -> bool:
    """A followed record made before labels were saved gets its label once
    (what the rec reads now). Nothing else of the record changes. True when
    one was written."""
    try:
        f = plan_dir(str(run), edits_dir) / FOLLOW_FILE
        d = _dict(json.loads(f.read_text()))
    except (OSError, ValueError):
        return False
    rec = follow_of(run, edits_dir)
    if not rec or not rec["followed"] or rec.get("word"):
        return False
    label = label_of(run, rec["rank"], runs_dir)
    if not label:
        return False
    f.write_text(json.dumps({**d, **label}))
    return True


ACTS = {"one": ("testing", EDIT_MIN + RUN_MIN), "test": ("testing", TEST_MIN),
        "all": ("testing", TEST_MIN), "edit": ("editing", EDIT_MIN),
        "redo": ("editing", EDIT_MIN), "accept": ("asking", RUN_MIN)}


def act(root: str, run: str, what: str, rank: Any = None, step: Any = None,
        say: Callable[[str], None] = print, edits_dir: Path | None = None,
        test: Callable[..., Any] | None = None, edit: Callable[..., str] | None = None,
        ask: Callable[..., Any] | None = None, one: Callable[..., str] | None = None,
        every: Callable[..., str] | None = None) -> dict:
    """ONE part of a step, then stop, for the step-by-step mode:
      test    the three tries on this step's picture
      edit    the picture of recommendation `rank` done (not run)
      redo    that picture again, another draw of the edit model
      accept  the model is asked on the waiting picture: the next step
    Progress and the outcome go to the root's trajectory.json."""
    from agentic import traj4
    phase, minutes = ACTS.get(what, ("", 0.0))
    status = {"root": root, "run": run, "mode": "step", "do": what, "state": "running",
              "pid": os.getpid(), "started": time.time(), "step": step, "phase": phase,
              "message": "", "total_min": minutes, "done_min": 0.0,
              "version": int(load_status(root, edits_dir).get("version") or 0)}

    def line(text: str) -> None:
        say(text)
        status["message"] = str(text)[:200]
        status["done_min"] = min(minutes, status["done_min"] + unit_minutes(text))
        _save_status(root, status, edits_dir)

    def end(state: str, message: str) -> dict:
        status.update(state=state, phase="", message=message, done_min=minutes)
        _save_status(root, status, edits_dir)
        say(message)
        return status
    _save_status(root, status, edits_dir)
    try:
        if not phase:
            return end("stopped", f"'{what}' is not something a step can do")
        if what == "one":                         # one try: a rec's own thing, or an unrelated one
            why = (one or (lambda r, k, s: _one_step(r, k, s, edits_dir)))(run, rank, line)
            return end("stopped", why) if why else end("done", "the try is done")
        if what == "all":                         # one removal for every rec not tested yet
            if every is None:                     # the bar counts the removals there really are
                minutes = max(1, len(step_todo(run, edits_dir))) * (EDIT_MIN + RUN_MIN)
                status["total_min"] = minutes
            why = (every or (lambda r, s: _test_all(r, s, edits_dir)))(run, line)
            return end("stopped", why) if why else end("done", "the recs are tested")
        if what == "test":
            if has_tries(run, edits_dir):
                return end("stopped", "this step has its tries already")
            n = len(picks(uiv.base_info(RUNS_DIR / run)))
            if n and test is None:                # the bar counts the tries there really are
                minutes = n * (EDIT_MIN + RUN_MIN)
                status["total_min"] = minutes
            (test or _test_step)(run, line)
            return end("done", "the tries are done: choose the rec to follow")
        wait = pending(run, edits_dir)
        if what == "accept":
            if wait is None:
                return end("stopped", "no picture is waiting")
            (ask or (lambda r, s: stage_run(r, say=s)))(run, line)
            now = next((x for x in load_plan(run, edits_dir)
                        if x.get("n") == wait.get("n")), {})
            if now.get("status") != "done":
                return end("stopped", "the model was not asked: "
                           + str(now.get("why_failed") or "the run did not finish"))
            mark_followed(run, wait.get("step_rank"), "hand", edits_dir)
            return end("done", "the next step is made")
        if what == "redo":
            if wait is None:
                return end("stopped", "no picture is waiting")
            target, rank, seed = wait.get("target"), wait.get("step_rank"), _seed(wait) + 1
        else:
            info = uiv.base_info(RUNS_DIR / run)
            target, seed = traj4.acts_on(info, rank), EDIT_SEED
        why = (edit or _edit_step)(run, str(target or ""), rank, line, seed)
        if why:
            return end("stopped", why)
        return end("done", "the picture is made: look at it, then ask the model")
    except Exception as exc:
        return end("failed", f"{type(exc).__name__}: {exc}")


def trajectory(root: str, by: str = "trust", depth: int = 1,
               say: Callable[[str], None] = print, edits_dir: Path | None = None,
               runs_dir: Path | None = None, test: Callable[..., Any] | None = None,
               make: Callable[..., str] | None = None, test_last: bool = True,
               todo: Callable[..., list] | None = None) -> dict:
    """Walk the path from `root` and add up to `depth` NEW steps, with no
    hand in between. At each step: test EVERY recommendation that is not
    tested yet (one removal each, and an unrelated thing), choose the one to
    follow (agentic/traj4), and, where no try shows it done, make that
    picture and run it. The last step is tested too unless `test_last` is
    False ("test all, then make the next step" stops at the new step). What
    exists already is used, never made twice.
    Writes its progress to trajectory.json; returns the last status."""
    from agentic import traj4
    runs_dir = Path(runs_dir or RUNS_DIR)
    test, make = test or _test_all_auto, make or _make_step
    todo = todo or (lambda run: step_todo(run, edits_dir))
    status = {"root": root, "by": by, "depth": depth, "state": "running", "pid": os.getpid(),
              "started": time.time(), "step": 0, "phase": "", "message": "", "made": 0,
              # the work ahead, in minutes: each new step is made and tested; one more
              # test when the path's last step is not tested yet (added when it is met)
              "total_min": depth * (MAKE_MIN + TEST_MIN), "done_min": 0.0,
              "version": int(load_status(root, edits_dir).get("version") or 0)}

    def note(phase: str, message: str = "") -> None:
        status.update(phase=phase, message=message)
        _save_status(root, status, edits_dir)

    def line(text: str) -> None:
        say(text)
        status["message"] = str(text)[:200]
        status["done_min"] += unit_minutes(text)
        _save_status(root, status, edits_dir)

    def end(state: str, message: str) -> dict:
        status.update(state=state, phase="", message=message)
        _save_status(root, status, edits_dir)
        say(message)
        return status
    try:
        cur, seen = str(root), set()
        while True:
            if cur in seen or len(seen) >= traj4.MAX_DEPTH:
                return end("done", "the path is as long as it can be")
            seen.add(cur)
            status["step"] = len(seen) - 1
            s = traj4.step_data(runs_dir / cur, runs_dir)
            if not s["ok"]:
                return end("stopped", f"step {status['step']}: {s['why']}")
            status["run"] = cur
            left = todo(cur)
            if left and status["made"] >= depth and not test_last:
                return end("done", f"{status['made']} new step(s) made")
            if left:
                mins = len(left) * (EDIT_MIN + RUN_MIN)
                # the plan counted TEST_MIN for a step this run makes; one that was there adds
                status["total_min"] += mins - (TEST_MIN if status["made"] else 0)
                at = status["done_min"]
                note("testing", f"{len(left)} removal(s) on this step's picture: "
                                + ", ".join(things_label(t) for t in left))
                test(cur, line)
                status["done_min"] = at + mins    # whatever it took, this part is over
                s = traj4.step_data(runs_dir / cur, runs_dir)
            nxt = traj4.choose(s, by, rank=picked(cur, edits_dir))
            if nxt.get("rank") is None:
                return end("done", f"step {status['step']}: {nxt.get('why')}")
            one = traj4.step_try(s, nxt["rank"])
            if one is None:
                if status["made"] >= depth:
                    return end("done", f"{status['made']} new step(s) made and tested")
                on = traj4.acts_on(s["_info"], nxt["rank"])
                if not on:
                    return end("stopped", f"rec #{nxt['rank']} cannot be shown as done: its "
                                          "action names nothing that can be removed")
                at = status["done_min"]
                note("stepping", f"rec #{nxt['rank']} done: {on} removed")
                why = make(cur, on, nxt["rank"], line)
                status["done_min"] = at + MAKE_MIN
                if why:
                    return end("stopped", f"step {status['step'] + 1} was not made: {why}")
                status["made"] += 1
                one = traj4.step_try(traj4.step_data(runs_dir / cur, runs_dir), nxt["rank"])
                if one is None:                   # the model still saw it: one more draw
                    note("stepping", f"rec #{nxt['rank']} done: {on} removed, drawn again")
                    try:
                        why = make(cur, on, nxt["rank"], line, EDIT_SEED + 1)
                    except TypeError:
                        why = "no second draw"
                    one = None if why else traj4.step_try(
                        traj4.step_data(runs_dir / cur, runs_dir), nxt["rank"])
                if one is None:
                    return end("stopped", f"step {status['step'] + 1} was run but cannot be "
                                          "read (the model may not have seen the edit)")
            mark_followed(cur, nxt["rank"], by, edits_dir)      # the path is on record
            cur = str(one.get("after_run"))
    except Exception as exc:                      # the page must see why it stopped
        return end("failed", f"{type(exc).__name__}: {exc}")


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("--")]
    if not args or not ({"--edit", "--run", "--picks", "--trajectory", "--do"} & set(argv)):
        print(__doc__)
        return 2
    run = args[0]

    def opt(name: str, default: str) -> str:
        return argv[argv.index(name) + 1] if name in argv[:-1] else default
    if "--do" in argv:
        def num(name: str) -> Any:
            try:
                return int(opt(name, ""))
            except ValueError:
                return None
        got = act(run, opt("--on", run), opt("--do", ""), num("--rank"), num("--step"))
        return 0 if got.get("state") == "done" else 1
    if "--trajectory" in argv:
        try:
            depth = max(0, min(5, int(opt("--depth", "1"))))
        except ValueError:
            depth = 1
        got = trajectory(run, opt("--by", "trust"), depth,
                         test_last="--stop-at-new" not in argv)
        return 0 if got.get("state") == "done" else 1
    if "--run" in argv:
        stage_run(run)
        return 0
    info = uiv.base_info(RUNS_DIR / run)
    if info is None:
        print("this run cannot be tried on: it has no recommendations")
        return 1
    if "--picks" in argv:
        for n, p in enumerate(picks(info), 1):
            print(f"{n}. {p['why']}: {p['target']}"
                  + (f" by rec #{p['follow']}" if p["follow"] is not None else " removed"))
            print("   " + edit_line(info, p))
        return 0
    stage_edit(info)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
