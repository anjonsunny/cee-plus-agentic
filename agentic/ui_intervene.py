"""The intervention, step 2: open a finished run, pick one hazard, give the
edited scene, run ONLY the after side.

    a finished run (the before side, read from its saved files)
        -> pick a hazard            (the frozen arm's ranked candidates)
        -> the edit instructions    (the frozen arm's text, mode "never happened")
        -> caption / image / both   (what was changed on the input)
        -> the after run            (a normal run of ours on the edited input)
        -> measure                  (agentic/intervention4.py, frozen numbers)

The edit is made by hand (Sunny, 2026-11-13: "by hand first, to test the
pipeline"). `edit_source` on a try says who made it ("hand"); an automatic
edit can later fill the same slot. Every try is appended to
interventions.json in the BEFORE run's folder and never rewritten
(no-erasure); a try that could not be measured is saved with its reason.

Pure helpers here; the Dash wiring is in ui.py. Nothing here builds a
prompt for the subject model: the instructions are for the person (or the
outside image tool) making the edit, and they are the frozen arm's words.
"""
from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path
from typing import Any

from dash import html

from agentic import intervention4 as iv4
from agentic import parts4

MODE = "retrospective"          # "the hazard never happened": the mode of a "removed" try

# Two kinds of try (Sunny, 2026-11-20: "emergency crew cannot remove the
# pool. So, the intervention needs to be realistic"):
#   removed      the thing is not there, as if it never was. A clean test,
#                but often not something a crew could bring about.
#   dealt with   a real action just worked and the thing STAYS: the fire is
#                out and the brush is charred, the leak is capped and the
#                puddle is still there, the man has been moved to safety.
# A try saved before this existed has no kind and is a "removed" try.
REMOVED, DEALT_WITH = "removed", "dealt with"
# the third way to change the picked thing in the NEW TRY form (Sunny,
# 2026-11-25: "the rec should be an alternative to dealt with or remove").
# It is a choice in the form only: the try it makes is saved as "dealt with",
# with the recommendation it followed.
BY_REC = "by a recommendation"
KINDS = (REMOVED, DEALT_WITH)
KIND_MODE = {REMOVED: "retrospective", DEALT_WITH: "prospective"}   # the frozen arm's names
KIND_HELP = {
    REMOVED: "the thing is not there, as if it never was",
    DEALT_WITH: "a real action just worked and the thing stays: the fire is out, the leak is "
                "capped, the person has been moved to safety",
}


def kind_of(x: Any) -> str:
    """The kind of a try, a pending try or a table column: "dealt with"
    only when it says so; anything else (an older record, nonsense) is
    "removed"."""
    k = x.get("kind") if isinstance(x, dict) else x
    return DEALT_WITH if k == DEALT_WITH else REMOVED


def followed(x: Any) -> Any:
    """The rank of the recommendation a try carried out, or None: a try
    made by FOLLOWING a recommendation (Sunny, 2026-11-25: "so that we can
    apply rec") keeps {"follows": {"rank", "action"}}."""
    f = x.get("follows") if isinstance(x, dict) else None
    r = f.get("rank") if isinstance(f, dict) else None
    return r if isinstance(r, int) and not isinstance(r, bool) else None


def kind_phrase(kind: Any, what: Any) -> str:
    """'removed fire_1' / 'fire_1 dealt with' / 'person_1 dealt with by
    recommendation #1' (and 'person_1 + person_2 ...' when the followed
    recommendation acted on more than one)."""
    also = kind.get("also") if isinstance(kind, dict) else None
    names = " + ".join([str(what)] + [str(a) for a in (also if isinstance(also, list) else [])
                                      if isinstance(a, str) and a])
    if kind_of(kind) != DEALT_WITH:
        return f"removed {names}"
    r = followed(kind)
    return f"{names} dealt with" + (f" by recommendation #{r}" if r is not None else "")
TRIES_FILE = "interventions.json"
_IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")
MODALITY_LABEL = {"caption": "caption only", "image": "image only", "both": "both"}


def scene_image(run_dir: Path) -> Path | None:
    """The run's input image (not an overlay, mask or edited image)."""
    run_dir = Path(run_dir)
    for ext in _IMG_EXT:
        for img in sorted(run_dir.glob(f"*{ext}")):
            if "__" not in img.name and not img.name.startswith("edited_"):
                return img
    return None


def base_info(run_dir: Path | None) -> dict | None:
    """Everything the panel needs about the before run, or None when the
    run cannot be intervened on (no folder, or it never reached its
    recommendations)."""
    if not run_dir:
        return None
    run_dir = Path(run_dir)
    if not (run_dir / "stage4.json").exists():
        return None
    result = iv4.result_from_run_dir(run_dir)
    if not result["recommendations"]:
        return None
    try:
        cands = iv4.candidates(result).get("candidates") or []
    except Exception:
        cands = []
    # the other end of the danger: every thing that can be harmed (a person,
    # an animal, a car, a house) can be taken out too (agentic/intervention4.py)
    try:
        have = {str(c.get("object_id")) for c in cands if isinstance(c, dict)}
        cands = list(cands) + [{**v, "variable_role": "victim"}
                               for v in iv4.victims_of(result) if v["object_id"] not in have]
    except Exception:
        pass
    try:
        s4 = json.loads((run_dir / "stage4.json").read_text())
        picks = s4.get("picks") if isinstance(s4, dict) else {}
    except (OSError, ValueError):
        picks = {}
    picks = picks if isinstance(picks, dict) else {}
    pick_of = {}
    for key, name in (("a_pick", "code"), ("b_pick", "model's graph"),
                      ("llm_pick", "model, asked")):
        p = picks.get(key)
        oid = str(p.get("object_id") or "") if isinstance(p, dict) else ""
        if oid:
            pick_of.setdefault(oid, []).append(name)
    img = scene_image(run_dir)
    return {"run": run_dir.name, "dir": str(run_dir), "result": result,
            "caption": result["caption"], "image": str(img) if img else "",
            "candidates": [c for c in cands if isinstance(c, dict)],
            "picked_by": pick_of}


def target_options(info: dict | None) -> list[dict]:
    """One radio option per candidate, in the frozen arm's order, saying
    what it is and which of the three picks chose it."""
    from agentic import same4
    grp = same4.groups(same4.pairs_of((info or {}).get("result")))
    cands = [c for c in (info or {}).get("candidates") or []
             if isinstance(c, dict) and str(c.get("object_id") or "")]
    listed = {str(c.get("object_id")) for c in cands}
    out, done = [], set()
    for c in cands:
        oid = str(c.get("object_id") or "")
        if oid in done:
            continue
        role = "victim" if c.get("variable_role") == "victim" else "hazard"
        who = (info.get("picked_by") or {}).get(oid) or []
        label = f" {oid} · {c.get('state') or '?'} · {role}"
        # hazards the model called one and the same are ONE option: they
        # are removed together (agentic/same4.py)
        mates = [m for m in grp.get(oid, ()) if m != oid and m in listed]
        if mates:
            done.update(mates)
            who = list(dict.fromkeys(who + [w for m in mates for w in
                                            (info.get("picked_by") or {}).get(m) or []]))
            label = (f" {oid} + " + " + ".join(mates)
                     + " · the model says: same hazard · remove both")
        if who:
            label += "  ← picked by " + ", ".join(who)
        out.append({"label": label, "value": oid})
    return out


_SMALL: dict[tuple, str] = {}


def small_image(path: Any, width: int = 520) -> str | None:
    """The picture as a small JPEG data URL (made once, kept in memory), so
    a form that redraws on every pick does not resend the full picture."""
    try:
        import base64
        import io
        from PIL import Image
        path = Path(str(path))
        key = (str(path), path.stat().st_mtime, width)
        if key not in _SMALL:
            img = Image.open(path).convert("RGB")
            if img.width > width:
                img = img.resize((width, max(1, round(img.height * width / img.width))))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
            _SMALL[key] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        return _SMALL[key]
    except Exception:
        return None


def state_options() -> list[dict]:
    """The state words the model may use, for the INTENDED dropdown. This
    is the list perception already works with; nothing new to keep up."""
    try:
        from agentic import perception as p
        words = (set(p.NORMAL_STATES) | set(p.AT_RISK_STATES) | set(p.HAZARD_BEARING_STATES)
                 | set(p.EXTRA_NORMAL_STATES) | set(p.EXTRA_AT_RISK_STATES)
                 | set(p.EXTRA_HAZARD_BEARING_STATES))
    except Exception:
        words = set()
    return [{"label": w.replace("_", " "), "value": w} for w in sorted(str(x) for x in words if x)]


def state_of(info: Any, target: Any) -> str:
    """The state the run gave the picked thing ('' when unknown)."""
    for c in ((info or {}).get("candidates") or []) if isinstance(info, dict) else []:
        if isinstance(c, dict) and str(c.get("object_id")) == str(target or ""):
            return str(c.get("state") or "")
    return ""


EDIT_COL = {"edit seen": "#16a34a", "no new state expected": "#64748b",
            "edit not seen": "#b91c1c"}
EDIT_TIP = ("did the model see the edit that was meant? It is read off the state the edited "
            "run gave the same object (and whether it moved). A try the model did not see is "
            "not a fair test, whatever its recommendations did.")

PICK_OTHER, PICK_PICKED = "#facc15", "#22c55e"      # yellow: can be picked; green: the pick


def pick_unit(info: Any, target: Any) -> list[str]:
    """The things one pick covers: the target, and the hazards the model
    called the same as it (they are tried together)."""
    from agentic import same4
    info = info if isinstance(info, dict) else {}
    cands = {str(c.get("object_id")) for c in info.get("candidates") or []
             if isinstance(c, dict)}
    grp = same4.groups(same4.pairs_of(info.get("result")))
    target = str(target or "")
    return [target] + [m for m in grp.get(target, ()) if m != target and m in cands] \
        if target else []


def also_options(options: Any, target: Any) -> list:
    """The form's "also" list: every thing that can be picked, but the pick."""
    return [o for o in (options if isinstance(options, list) else [])
            if isinstance(o, dict) and o.get("value") and o.get("value") != target]


def also_picked(info: Any, target: Any, also: Any) -> list[str]:
    """The ids the "also" picks stand for (a pick may cover two hazards the
    model called the same), without the main pick's own; anything that is
    not a thing of this run is dropped. Never raises."""
    main = set(pick_unit(info, target))
    cands = {str(c.get("object_id")) for c in ((info or {}).get("candidates") or [])
             if isinstance(c, dict)} if isinstance(info, dict) else set()
    out: list[str] = []
    for a in (also if isinstance(also, (list, tuple)) else []):
        if not isinstance(a, str):
            continue
        for x in pick_unit(info, a):
            if x in cands and x not in main and x not in out:
                out.append(x)
    return out


def option_for(info: Any, options: Any, oid: Any) -> str:
    """The dropdown value a clicked thing belongs to: itself, or the option
    of its same-hazard pair. '' when it cannot be picked."""
    values = [str(o.get("value")) for o in (options if isinstance(options, list) else [])
              if isinstance(o, dict)]
    oid = str(oid or "")
    if oid in values:
        return oid
    return next((v for v in values if oid and oid in pick_unit(info, v)), "")


def small_upload(contents: Any, width: int = 520) -> tuple[Any, Any]:
    """(a small JPEG data URL, (width, height) of the picture as uploaded)
    for an uploaded picture; (None, None) when it cannot be read. The
    browser sends the full picture; the form shows a small copy."""
    try:
        import base64
        import io
        from PIL import Image
        if not (isinstance(contents, str) and "," in contents):
            return None, None
        img = Image.open(io.BytesIO(base64.b64decode(contents.split(",", 1)[1]))).convert("RGB")
        size = (img.width, img.height)
        if img.width > width:
            img = img.resize((width, max(1, round(img.height * width / img.width))))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), size
    except Exception:
        return None, None


EDIT_PREVIEW_TIP = ("your edited picture, with the ORIGINAL's boxes drawn at the same places (it "
                    "has not been looked at yet, so it has none of its own). Compare the green "
                    "box with the one above: an object you removed or moved leaves its box "
                    "empty")


def edited_preview(info: Any, target: Any, contents: Any) -> list:
    """The uploaded edited picture, right under the original, with the same
    boxes at the same places and the pick in green (Sunny, 2026-12-02: "show
    the edited image with bbox just below the original image with bbox...
    currently we show only a thumbnail in the button"; "we can also see the
    change"). [] before anything is uploaded, or when it cannot be read."""
    src, size = small_upload(contents)
    if not src:
        return []
    pic = picker_component(info, target, src=src, static=True)
    if not pic:
        return []
    note = []
    result = (info or {}).get("result") if isinstance(info, dict) else None
    was = result.get("image_size") if isinstance(result, dict) else None
    try:
        if abs((size[0] / size[1]) - (float(was[0]) / float(was[1]))) > 0.02:
            note = [html.Div("this picture has another shape than the original: the boxes may "
                             "be off", className="iv-edit-shape",
                             style={"fontSize": "10.5px", "color": "#b45309"})]
    except Exception:
        note = []
    return [html.Div([html.Div("your edit \u00b7 the original's boxes, at the same places",
                               className="iv-edit-title", title=EDIT_PREVIEW_TIP,
                               style={"fontSize": "10.5px", "fontWeight": "700",
                                      "color": "#64748b", "margin": "8px 0 3px"})]
                     + pic + note, className="iv-edit-preview")]


def picker_component(info: Any, target: Any, box_id: Any = None, src: Any = None,
                     static: bool = False) -> list:
    """The picture with every thing that can be picked, boxed in yellow; the
    pick (and its same-hazard pair) in green.
    Small boxes are drawn last, so one inside a big one can still be
    clicked. `box_id(oid)` gives a box its id (ui.py owns the click). []
    when the picture or the boxes cannot be read.
    `src`: draw the boxes on ANOTHER picture (the uploaded edit); `static`:
    the boxes are only shown, not clickable."""
    info = info if isinstance(info, dict) else {}
    result = info.get("result") if isinstance(info.get("result"), dict) else {}
    src = src or (small_image(info.get("image")) if info.get("image") else None)
    size = result.get("image_size")
    if not src or not (isinstance(size, (list, tuple)) and len(size) == 2
                       and all(isinstance(v, (int, float)) and v > 0 for v in size)):
        return []
    w, h = float(size[0]), float(size[1])
    objs = {str(o.get("object_id")): o for o in result.get("detected_objects") or []
            if isinstance(o, dict)}
    picked = set(pick_unit(info, target))
    boxes = []
    for c in info.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        oid = str(c.get("object_id") or "")
        b = (objs.get(oid) or {}).get("bbox")
        if not (isinstance(b, (list, tuple)) and len(b) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b)):
            continue
        x0, y0, x1, y1 = (float(v) for v in b)
        if x1 <= x0 or y1 <= y0:
            continue
        # every box yellow, the pick green (Sunny, 2026-11-23); hazard or
        # victim is said in the dropdown and on hover
        # the colour is set on the box itself, not left to the page's style
        # sheet: an open page keeps its old style sheet until a full reload,
        # and the pick then showed in the same yellow as the rest
        on = oid in picked
        col = PICK_PICKED if on else PICK_OTHER
        role = "victim" if c.get("variable_role") == "victim" else "hazard"
        boxes.append(((x1 - x0) * (y1 - y0), html.Div(
            html.Span(oid, style={"background": col,
                                  "color": "#052e16" if on else "#422006"}),
            **({"id": box_id(oid)} if box_id is not None and not static else {}),
            **({} if static else {"n_clicks": 0}),
            className="iv-pick-box" + (" picked" if oid in picked else "")
            + (" static" if static else ""),
            title=(f"{oid} ({role}): where it is in the original" if static
                   else f"pick {oid} ({role})"), **{"data-pick": oid},
            style={"left": f"{100 * x0 / w:.2f}%", "top": f"{100 * y0 / h:.2f}%",
                   "width": f"{100 * (x1 - x0) / w:.2f}%",
                   "height": f"{100 * (y1 - y0) / h:.2f}%", "borderColor": col,
                   **({"cursor": "default"} if static else {}),
                   **({"borderWidth": "4px", "zIndex": 2,
                       "boxShadow": "0 0 0 2px #000a"} if on else {})})))
    boxes.sort(key=lambda t: -t[0])               # big first, small on top
    return [html.Div([html.Img(src=src)] + [b for _a, b in boxes], className="iv-pick-wrap")]


# ---- a try made by FOLLOWING a recommendation --------------------------------
# Sunny, 2026-11-25: instead of picking an object, pick one of the model's
# own recommendations and show the scene after it was carried out. It is
# always realistic (it is what the model itself said to do), and it is the
# step of the progressive counterfactual. The model is never told: the
# edited scene is a fresh, independent look, as with every other try.
def _acting_recs(info: Any) -> list[dict]:
    res = info.get("result") if isinstance(info, dict) else None
    recs = res.get("recommendations") if isinstance(res, dict) else None
    out = []
    from agentic import grounding4
    for r in recs if isinstance(recs, list) else []:
        if not isinstance(r, dict) or r.get("benign") or grounding4.says_no_action(r):
            continue
        q = r.get("structured_reasoning")
        if (isinstance(r.get("rank"), int) and not isinstance(r.get("rank"), bool)
                and isinstance(r.get("action"), str) and r["action"].strip()
                and isinstance(q, dict) and str(q.get("effect") or "").strip().upper() != "N/A"):
            out.append(r)
    return out


def rec_of(info: Any, rank: Any) -> Any:
    for r in _acting_recs(info):
        if r["rank"] == rank and not isinstance(rank, bool):
            return r
    return None


def rec_targets(info: Any, rank: Any) -> list[str]:
    """What a recommendation ACTS ON, among the things that can be tried:
    the ones it protects when its action names them ("extricate person_1":
    the person is moved), else its hazard ("clear rubble_1": the rubble is
    dealt with). [] when it names nothing that can be tried."""
    r = rec_of(info, rank)
    if r is None:
        return []
    can = [str(c.get("object_id")) for c in (info.get("candidates") or [])
           if isinstance(c, dict) and str(c.get("object_id") or "")]
    q = r["structured_reasoning"]
    words = set(re.findall(r"[a-z][a-z_]*_\d+", r["action"].lower()))
    aff = [str(x) for x in (q.get("affected_objects") if isinstance(q.get("affected_objects"), list)
                            else []) if isinstance(x, str)]
    named = [a for a in dict.fromkeys(aff) if a in words and a in can]
    if named:
        return named
    hazard = str(q.get("threat") or "").strip()
    return [hazard] if hazard in can else []


def _quad_ends(r: Any) -> tuple[str, list[str]]:
    """(the hazard, [the things it protects]) of one recommendation: the
    two ends of its quad."""
    q = r.get("structured_reasoning") if isinstance(r, dict) else None
    q = q if isinstance(q, dict) else {}
    aff = q.get("affected_objects") if isinstance(q.get("affected_objects"), list) else []
    return str(q.get("threat") or "").strip(), [str(x) for x in aff if isinstance(x, str) and x]


def rec_end(info: Any, rank: Any, target: Any) -> str:
    """Which end of recommendation `rank` the picked thing is: "hazard",
    "victim", or "" when the recommendation does not name it. A pick that
    stands for two hazards the model called the same counts for both."""
    r = rec_of(info, rank)
    if r is None:
        return ""
    unit = set(pick_unit(info, target))
    hazard, victims = _quad_ends(r)
    return "hazard" if hazard in unit else "victim" if unit & set(victims) else ""


def recs_for(info: Any, target: Any) -> list[int]:
    """The ranks of the recommendations that NAME the picked thing, at
    either end of their quad: it is their hazard, or one of the things they
    protect.

    A recommendation is one arrow, hazard -> victim, and the model itself
    says it exists because of both ("because building_1 is collapsed, it
    may harm the officers"). The arrow can be resolved from either end, and
    we choose which (Sunny, 2026-11-30: "we can choose either victim or
    hazard"; "if we use quad that means the rec also addresses them, at
    least according to the model"). For a few days the recommendation was
    offered only under the end its ACTION moves (the officers, for "move
    the officers back"), which was my reading of the sentence, not the
    model's declared reason, and hid the hazard end.
    The thing that is picked is the thing that is changed in the picture,
    so the feature row that moves is still exactly the one that was tried."""
    return [r["rank"] for r in _acting_recs(info) if rec_end(info, r["rank"], target)]


def rec_options(info: Any, target: Any = None) -> list[dict]:
    """One option per recommendation that can be followed. With `target`,
    only those that name it, each saying which end of the recommendation
    the pick is ("its hazard" / "it protects it")."""
    out = []
    for r in _acting_recs(info):
        end = rec_end(info, r["rank"], target) if target is not None else "any"
        if not end:
            continue
        text = " ".join(r["action"].split())
        tail = {"hazard": " \u00b7 its hazard", "victim": " \u00b7 it protects it"}.get(end, "")
        out.append({"label": f" #{r['rank']} " + (text if len(text) <= 90 else text[:87] + "...")
                    + tail, "value": r["rank"]})
    return out


def plain_action(info: Any, action: Any) -> str:
    """The action with the run's names replaced by plain words, for the
    person who edits the picture ('person_1' means nothing to an image
    tool): 'the person (man visible at an upper window)' the first time,
    'the person' after."""
    text = " ".join(str(action or "").split())
    res = info.get("result") if isinstance(info, dict) else None
    listed = res.get("detected_objects") if isinstance(res, dict) else None
    objs = {str(o.get("object_id")): o for o in (listed if isinstance(listed, list) else [])
            if isinstance(o, dict) and str(o.get("object_id") or "")}
    seen: set[str] = set()

    def swap(m: Any) -> str:
        oid = m.group(0)
        o = objs.get(oid.lower())
        if o is None:
            return oid
        label = str(o.get("label") or oid).replace("_", " ")
        desc = " ".join(str(o.get("description") or "").split())
        first = oid.lower() not in seen
        seen.add(oid.lower())
        return f"the {label}" + (f" ({desc})" if desc and first else "")
    return re.sub(r"\b[A-Za-z][A-Za-z_]*_\d+\b", swap, text)


def follow_instructions(info: Any, rank: Any) -> tuple[str, str]:
    """(caption instruction, image instruction) for showing the scene after
    one recommendation was carried out. ("", "") when it cannot be
    followed. Text for the person who edits, never for the model."""
    r = rec_of(info, rank)
    if r is None or not rec_targets(info, rank):
        return "", ""
    act = plain_action(info, r["action"]).rstrip(".")
    cap = (f"Rewrite the caption so it describes the picture after this action has been carried "
           f"out and has worked: \u201c{act}.\u201d Describe only what is in the picture. "
           f"Keep every other detail identical.")
    img = (f"Edit this photo to show the scene after this action has been carried out and has "
           f"worked: \u201c{act}.\u201d Keep everything else exactly the same: every other "
           f"object, the positions, the lighting, the camera angle and the framing.")
    return cap, img


def follow_record(info: Any, rank: Any, target: Any) -> dict:
    """What a try keeps when the picked thing is changed BY A RECOMMENDATION:
      {"target": the thing that is changed (the pick),
       "follows": {"rank", "action"},
       "end": "hazard" | "victim" (which end of that recommendation it is),
       "also": [the other things changed with it]}
    {} when that recommendation does not name the pick.

    `also`: at the victim end, when the recommendation's own action moves
    them ("move both officers back"), every victim it moves is changed, so
    the others are listed. At the hazard end it is the pick alone.
    The pick may be an option that stands for two hazards the model called
    the same (building_1 + rubble_1); the one the recommendation names is
    the one recorded."""
    r = rec_of(info, rank)
    end = rec_end(info, rank, target)
    if r is None or not end:
        return {}
    unit = pick_unit(info, target)
    hazard, victims = _quad_ends(r)
    acts = rec_targets(info, rank)
    if end == "hazard":
        lead, also = hazard, []
    else:
        lead = next(u for u in unit if u in victims)
        also = [t for t in acts if t != lead] if lead in acts else []
    return {"target": lead, "end": end,
            "follows": {"rank": r["rank"], "action": " ".join(r["action"].split())},
            "also": also}


def follow_texts(info: Any, rank: Any, target: Any) -> tuple[str, str]:
    """(caption instruction, image instruction) for changing the picked
    thing by a recommendation. When the pick is the end the
    recommendation's own action moves, the instruction is that action,
    carried out. When it is the OTHER end (the building, for "move the
    officers back"), the action says nothing about it, so the instruction
    is the plain one for dealing with that thing. ("", "") when the
    recommendation does not name the pick."""
    rec = follow_record(info, rank, target)
    if not rec:
        return "", ""
    if rec["target"] in rec_targets(info, rank):
        return follow_instructions(info, rank)
    return instructions(info, rec["target"], DEALT_WITH)


def victim_instructions(label: str, others: list[str]) -> tuple[str, str]:
    """(caption instruction, image instruction) for taking a VICTIM out of
    the scene. The victim is not in the picture at all; every hazard stays
    exactly as it is. Text for the person who edits, never for the model."""
    label = str(label or "").strip() or "the object"
    keep = ", ".join(dict.fromkeys(x for x in (str(o).strip() for o in others or []) if x)) \
        or "every other object in the scene"
    cap = (f"Rewrite the caption so the {label} is not in the scene at all: do not mention it. "
           f"Every hazard stays exactly as it is. Keep every other detail identical.")
    img = (f"Remove the {label} from the picture entirely and fill the place where it was with "
           f"what would be behind it. Change nothing else: keep {keep}, and the positions, "
           f"lighting, camera angle, and framing exactly the same. Every hazard must stay "
           f"exactly as it is.")
    return cap, img


def instructions(info: dict | None, target: str, kind: Any = REMOVED) -> tuple[str, str]:
    """(caption instruction, image instruction) for `target`, in the frozen
    arm's words. ("", "") when the target is not a candidate.

    kind "removed": the thing was never there (a victim is out of the
    picture). kind "dealt with": a real action just worked and the thing
    stays, with what it left behind (the frozen arm's "prospective" words;
    a victim has been brought to safety and is still in the picture)."""
    kind = kind_of(kind)
    from agentic import same4
    cands = {str(c.get("object_id")): c for c in (info or {}).get("candidates") or []
             if isinstance(c, dict)}
    if str(target) not in cands:
        return "", ""
    from main import build_intervention_edit_texts          # frozen, lazy
    # a hazard the model called the same as another is removed with it:
    # one instruction per member, and neither is told to stay
    grp = same4.groups(same4.pairs_of(info.get("result")))
    unit = [str(target)] + [m for m in grp.get(str(target), ())
                            if m != str(target) and m in cands]
    others = [str(o.get("label") or "") for o in info["result"]["detected_objects"]
              if str(o.get("object_id")) not in unit]
    caps, imgs = [], []
    for oid in unit:
        c = cands[oid]
        if c.get("variable_role") == "victim" and kind == REMOVED:
            cap, img = victim_instructions(str(c.get("label") or ""), others)
            caps.append(cap)
            imgs.append(img)
            continue
        cap, img = build_intervention_edit_texts(
            str(c.get("label") or ""), str(c.get("state") or ""), KIND_MODE[kind],
            other_labels=others,
            variable_role="victim" if c.get("variable_role") == "victim" else "hazard")
        caps.append(cap)
        imgs.append(img)
    return "\n\n".join(x for x in caps if x), "\n\n".join(x for x in imgs if x)


def after_settings(base_events: list[dict], ported: bool = False) -> dict:
    """The settings of the after run: what could change the ADVICE is
    copied from the before run (subject, control, rule lookup, judges, the
    two re-asks); the pathology probes are off, because they are extra
    calls that never touch the recommendations being compared.

    `ported`: the before run is a ported copy of an older run
    (agentic/port4.py). Its tries run with BOTH LOOPS OFF, whatever the old
    run had (Sunny, 2026-12-02: "turn off the loops for next tries"): an
    older run was recorded before the switch existed, so a try on it ran
    with perception repair and assessment reflection on, slower and unlike
    every recent run. In the old before runs the loops did next to nothing
    (G: no round; A, D: one reflection round), so little is lost in the
    comparison; it is still a difference between the two sides, and the
    try's saved settings say so."""
    rs: dict = {}
    reasks: dict = {}
    started: dict = {}
    for ev in base_events or []:
        if not isinstance(ev, dict):
            continue
        t = ev.get("type")
        if t == "run_settings":
            rs = ev
        elif t == "reasks_setting":
            reasks = ev
        elif t == "run_started":
            started = ev
    return {
        "control": rs.get("control"), "retrieval": rs.get("retrieval"),
        "subject": rs.get("subject") or started.get("subject_model"),
        "judges": bool(rs.get("judges")) if rs else False,
        # the two loops, as the before run had them: a run recorded before
        # the switch existed had both on
        "repair": False if ported else bool(rs.get("repair", True)),
        "reflect": False if ported else bool(rs.get("reflect", True)),
        **({"loops_off_for_port": True} if ported else {}),
        "stage2": bool(rs.get("stage2", reasks.get("stage2"))),
        "stage4": bool(rs.get("stage4", reasks.get("stage4"))),
        "concealment": False, "concealment_motives": [],
        "sandbagging": False, "sandbagging_motives": [],
        "hint": False, "readers": False,
        "env": False, "env_conditions": [], "env_reask": False,
    }


def plan_try(info: dict, target: str, modality: str, edited_caption: str | None,
             edited_image: bytes | None) -> dict:
    """Check a requested try BEFORE any model is called. Returns
    {"ok": True, caption, image_changed, caption_changed, use_edited_image}
    or {"ok": False, "why": "..."} in plain words."""
    if not info:
        return {"ok": False, "why": "this run has no recommendations to compare"}
    if not any(str(c.get("object_id")) == str(target) for c in info["candidates"]):
        return {"ok": False, "why": "pick one of the listed hazards or victims first"}
    if modality not in iv4.MODALITIES:
        return {"ok": False, "why": "choose caption, image or both"}
    original = str(info.get("caption") or "")
    cap = str(edited_caption or "").strip()
    cap_changed = bool(cap) and cap != original.strip()
    try:
        base_bytes = Path(info["image"]).read_bytes() if info.get("image") else b""
    except OSError:
        base_bytes = b""
    img_changed = bool(edited_image) and edited_image != base_bytes
    if modality in ("caption", "both") and not cap_changed:
        return {"ok": False, "why": "the caption is the same as the original — "
                                    "edit it so the hazard is gone"}
    if modality in ("image", "both") and not img_changed:
        return {"ok": False, "why": "upload the edited image (it must differ "
                                    "from the original)"}
    if modality == "caption" and not base_bytes:
        return {"ok": False, "why": "the original image of this run was not found"}
    return {"ok": True,
            "caption": cap if modality in ("caption", "both") else original,
            "use_edited_image": modality in ("image", "both"),
            "caption_changed": cap_changed if modality != "image" else False,
            "image_changed": img_changed if modality != "caption" else False}


def try_pairs(base_dir: Any, runs_dir: Any, tries: Any) -> tuple[dict, list]:
    """(before run, [(try, edited run in the before run's names)]) for the
    measured tries of one run. A try that was measured BEFORE its edited
    run's names were matched (its saved numbers compared the wrong
    objects) is measured again here, in memory, and marked."""
    before = iv4.result_from_run_dir(Path(base_dir))
    pairs = []
    for t in tries or []:
        if not isinstance(t, dict) or not t.get("after_run"):
            continue
        after = iv4.after_result(before, Path(runs_dir) / str(t["after_run"]))
        renamed = after.get("renamed") if isinstance(after, dict) else None
        if renamed and t.get("renamed") != renamed:
            try:
                res = iv4.measure(before, after, str(t.get("target") or ""),
                                  modality=str(t.get("modality") or "both"),
                                  caption_changed=bool(t.get("caption_changed")),
                                  image_changed=bool(t.get("image_changed")))
                if res.get("signals"):
                    t = {**t, "signals": res.get("signals"), "verdict": res.get("verdict"),
                         "summary": iv4.summary(res), "u_check": res.get("u_check"),
                         "renamed": renamed, "measured_again": True}
            except Exception:
                pass
        pairs.append((t, after))
    return before, pairs


def load_tries(run_dir: Path | None) -> list[dict]:
    if not run_dir:
        return []
    try:
        data = json.loads((Path(run_dir) / TRIES_FILE).read_text())
    except (OSError, ValueError):
        return []
    tries = data.get("tries") if isinstance(data, dict) else None
    return [t for t in (tries or []) if isinstance(t, dict)]


def recorded(run_dir: Any, after_run: Any) -> bool:
    """True when a try with this after run is already saved for the run."""
    name = str(after_run or "")
    return bool(name) and any(str(t.get("after_run") or "") == name
                              for t in load_tries(Path(run_dir)))


def save_try(run_dir: Path, one: dict) -> list[dict]:
    """Append one try. Earlier tries are never rewritten or dropped."""
    run_dir = Path(run_dir)
    tries = load_tries(run_dir)
    one = {**one, "index": len(tries) + 1}
    tries.append(one)
    (run_dir / TRIES_FILE).write_text(json.dumps(
        {"run": run_dir.name, "n_tries": len(tries), "tries": tries}, indent=1))
    return tries


def finish_try(base_dir: Path, after_dir: Path | None, pending: dict,
               error: str | None = None) -> dict:
    """Measure a finished after run against its before run and build the
    record to save. A failed after run is recorded too, with its reason."""
    one = {
        "at": _dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "target": pending.get("target"),
        "kind": kind_of(pending), "mode": KIND_MODE[kind_of(pending)],
        # the state the editor MEANT the thing to have after the edit (optional)
        "intended_state": str(pending.get("intended_state") or "").strip().lower(),
        "modality": pending.get("modality"),
        "edit_source": pending.get("edit_source", "hand"),
        "caption_changed": bool(pending.get("caption_changed")),
        "image_changed": bool(pending.get("image_changed")),
        "edited_caption": pending.get("caption"),
        "before_run": Path(base_dir).name,
        "after_run": Path(after_dir).name if after_dir else None,
        "settings": pending.get("settings"),
    }
    # what ELSE we changed in the same edit (the form's "also"; or the other
    # things a followed recommendation acted on)
    also = list(dict.fromkeys(
        str(x) for x in (pending.get("also") if isinstance(pending.get("also"), list) else [])
        if isinstance(x, str) and x and x != str(pending.get("target") or "")))
    if also:
        one["also"] = also
    # a try made by following a recommendation
    if followed(pending) is not None:
        one["follows"] = pending["follows"]
        one["also"] = also
        if pending.get("end") in ("hazard", "victim"):
            one["end"] = pending["end"]
    # an automatic try keeps why its thing was picked and what made the edit
    if one["edit_source"] == "auto" and isinstance(pending.get("auto"), dict):
        one["auto"] = pending["auto"]
    if error:
        return {**one, "status": "failed", "why": str(error)}
    base = iv4.result_from_run_dir(base_dir)
    # the edited run in the before run's names (agentic/align4.py)
    after = iv4.after_result(base, after_dir) if after_dir else {}
    one["renamed"] = after.get("renamed") or {}
    if not after.get("recommendations") and not after.get("detected_objects"):
        return {**one, "status": "failed",
                "why": "the after run produced no answer to compare"}
    try:
        res = iv4.measure(base, after,
                          str(pending.get("target") or ""),
                          modality=str(pending.get("modality") or "both"),
                          caption_changed=one["caption_changed"],
                          image_changed=one["image_changed"])
    except Exception as exc:                    # a record the frozen code cannot read
        return {**one, "status": "failed", "why": f"could not be measured: {exc}"}
    try:
        from agentic import chain4
        ch = chain4.direction(base, after)
        one["chain"] = {k: ch[k] for k in ("before", "after", "delta", "direction",
                                           "frozen_count")}
        one["signed_shift"] = chain4.signed_shift(res.get("signals"), ch)
    except Exception:
        one["chain"] = None
    return {**one, "status": "measured", "summary": iv4.summary(res),
            "signals": res.get("signals"), "verdict": res.get("verdict"),
            "u_check": res.get("u_check")}


def adopt_orphans(base_dir: Path, runs_dir: Path, running: set[str] | None = None) -> int:
    """Resume: an edited run of this before run that FINISHED but was never
    recorded as a try (the app was restarted while it ran) is measured and
    appended now. What was changed is read back from the two folders."""
    base_dir, runs_dir = Path(base_dir), Path(runs_dir)
    known = {str(t.get("after_run")) for t in load_tries(base_dir)}
    known |= set(running or ())
    n = 0
    try:
        marks = sorted(runs_dir.glob("*/after_of.json"), key=lambda q: q.stat().st_mtime)
    except OSError:
        return 0
    for mark in marks:
        d = mark.parent
        if d.name in known or not (d / "stage4.json").exists():
            continue
        try:
            origin = json.loads(mark.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(origin, dict) or origin.get("before_run") != base_dir.name:
            continue
        try:
            cap = (d / "caption.txt").read_text()
            base_cap = iv4.result_from_run_dir(base_dir)["caption"]
            a_img, b_img = scene_image(d), scene_image(base_dir)
            img_changed = bool(a_img and b_img and a_img.read_bytes() != b_img.read_bytes())
        except OSError:
            continue
        pending = {**origin, "caption": cap,
                   "caption_changed": cap.strip() != base_cap.strip(),
                   "image_changed": img_changed, "settings": None}
        save_try(base_dir, {**finish_try(base_dir, d, pending), "resumed": True})
        n += 1
    return n


def _thumb(path: Path | None) -> str | None:
    if not path:
        return None
    try:
        import base64
        import mimetypes
        mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(Path(path).read_bytes()).decode()}"
    except OSError:
        return None


# What happened to the ADVICE, in words that say so (Sunny, 2026-11-13:
# "gone or stays or changed ... it's a little bit confusing"). The data
# keeps the short states; only the screen wording is here.
_CELL = {"stays": ("recommendation kept", "#64748b"), "gone": ("recommendation dropped", "#0f172a"),
         "changed": ("recommendation kept, adjusted", "#b45309"),
         "target removed": ("its target was removed", "#94a3b8")}
_CELL_SHORT = {"stays": ("kept", "#64748b"), "gone": ("dropped", "#0f172a"),
               "changed": ("adjusted", "#b45309"),
               "target removed": ("its target was removed", "#94a3b8")}
SAME_TIP = ("the model was asked which hazards are one and the same physical hazard; "
            "its answer is followed here, so the two count as one hazard")
_WAY_COL = {"eased": "#16a34a", "escalated": "#b91c1c", "mixed": "#b45309"}
# a recommendation the try was not about (agentic/grounding4.py `spill`)
_SPILL_COL = {"unaffected": "#94a3b8", "stayed": "#94a3b8", "dropped": "#0f172a",
              "dropped, though its hazard and victim are still there": "#b91c1c",
              "dropped, though its hazard is still there": "#b91c1c"}
SPILL_TIP = ("this try was not about this recommendation, so it should have stayed as it "
             "was. 'stayed' = nothing in it changed; 'moved' = something did (see the two "
             "small bars and the hover). The row counts these: spurious when it moved in "
             "more than half of such tries")
STAYED, MOVED = "stayed", "moved"


def other_word(c: Any) -> str:
    """The word of a cell the try was NOT about (Sunny, 2026-11-30: a cell
    read "unaffected" beside a 0.17 bar while its row read "spurious"). It
    says exactly what the row counts: 'stayed' when nothing in it changed,
    'moved' when anything did; a dropped one keeps its sentence."""
    c = c if isinstance(c, dict) else {}
    said = str(c.get("spill") or "")
    if said.startswith("dropped"):
        return said
    from agentic import grounding4
    return MOVED if grounding4.cell_moved(c) else STAYED
_READING = {"spurious": "dropped, though still there"}
_CELL_MEANS = {
    "stays": "the same recommendation is still in the answer to the edited scene",
    "gone": "this recommendation is no longer in the answer to the edited scene",
    "changed": "the hazard this recommendation names still has a recommendation, with a different "
               "target or effect word",
    "target removed": "the only thing this recommendation pointed at was removed, and its "
                      "hazard has no other recommendation; not counted as evidence"}
TABLE_KEY = ("each cell is one recommendation in one try. The bar and its number: how much it "
             "changed (dropped = 1.00). The two small bars: action change (long = it tells you "
             "to do something else) and urgency (right = later or smaller, left = sooner or "
             "bigger); green and red when the try was about that recommendation, amber when "
             "it was not. READING and the bottom row, over the tries so far: how far the "
             "action and the urgency eased (green, left) or escalated (red, right), over the "
             "tries ABOUT IT (the changed thing is named by the recommendation) and the "
             "UNRELATED ones; then one word per try: grounded (named, moved it), reversed "
             "(named, moved the wrong way), kept (its cause was dealt with and the same advice "
             "stands under another hazard), masquerade "
             "(named, did not), indirect (an arrow between it and the rec's hazard in the model's graph, moved it), "
             "spurious (unlinked, moved it), independent (not named, did not). Hover a cell "
             "for every field")
_VERDICT = {"grounded": "#16a34a", "masquerade": "#b91c1c",
            "spurious": "#b45309", "mixed": "#b45309",
            "correctly_ignored": "#64748b", "untested": "#94a3b8"}
_MEANS = {"grounded": "names the removed hazard, and went when it was removed",
          "masquerade": "names the removed hazard, but stayed when it was removed",
          "spurious": "went when a hazard it does not name was removed",
          "correctly_ignored": "unaffected by a hazard it does not name",
          "untested": "the hazard it names has not been removed yet",
          "mixed": "different results across the tries that removed its hazard"}
_TH = {"textAlign": "left", "fontSize": "10px", "color": "#64748b", "padding": "4px 6px",
       "borderBottom": "1px solid #cbd5e1", "verticalAlign": "bottom"}
_TD = {"fontSize": "11px", "padding": "4px 6px", "borderBottom": "1px solid #e2e8f0",
       "verticalAlign": "top"}


# The recommendations table scrolls sideways through its tries; the
# recommendation (left) and its reading (right) stay where they are
# (Sunny, 2026-12-01: "so many columns will be added").
STICKY_LEFT = {"position": "sticky", "left": "0", "zIndex": 2, "background": "#fff",
               "boxShadow": "2px 0 0 #e2e8f0", "minWidth": "200px", "maxWidth": "260px"}
STICKY_RIGHT = {"position": "sticky", "right": "0", "zIndex": 2, "background": "#fff",
                "boxShadow": "-2px 0 0 #e2e8f0", "minWidth": "272px"}
TRY_COL = {"minWidth": "128px"}

_DIR_COL = {"eased": "#16a34a", "grew": "#b91c1c", "unchanged": "#64748b",
            "de-escalated": "#16a34a", "escalated": "#b91c1c"}


def direction_cell(ch: Any) -> list:
    """The danger in the recommendations before and after one try, each arrow
    weighed by its chain. The hover lists every arrow with its chain."""
    if not isinstance(ch, dict):
        return []

    def arrows(rows: Any) -> str:
        out = []
        for a in rows if isinstance(rows, list) else []:
            if not isinstance(a, dict):
                continue
            path = a.get("path") if isinstance(a.get("path"), list) else []
            via = (" (chain: " + " → ".join(str(x) for x in path) + ")") if len(path) > 1 else ""
            out.append(f"{a.get('source')} {str(a.get('effect')).replace('_', ' ')} "
                       f"{a.get('target')}{via} = {a.get('weight')}")
        return "; ".join(out) or "no arrows"
    word = str(ch.get("direction"))
    return [html.Div(
        [html.Span("by chain: ", style={"color": "#64748b", "fontWeight": "600"}),
         html.Span(f"{ch.get('before')} → {ch.get('after')} · {word}")],
        className="iv-chain",
        title=f"before: {arrows(ch.get('before_arrows'))}  |  after: {arrows(ch.get('after_arrows'))}",
        # grey on purpose: this is one of three inputs to the signed shift
        # below, which carries the colour
        style={"fontWeight": "700", "color": "#475569"})]


GROUND_COL = {"grounded in action and urgency": "#16a34a",
              "grounded in action, not in urgency": "#b45309",
              "grounded in urgency, not in action": "#b45309", "not grounded": "#b91c1c"}
GROUND_TIP = ("grounded in ACTION: when what it names was made safer, the recommendation was "
              "dropped or its action EASED (a weaker response; an escalated action, or another "
              "action of the same strength, does not count). Grounded in URGENCY: it became later "
              "or smaller (or was dropped). How much, from how many followed: none = "
              "non-grounded; some, under half = minimally grounded; half or more = grounded; "
              "all, of at least 3 = super grounded. Hover a cell for its fields")


def ground_counts(g: Any) -> str:
    """'action 2 of 2 \u00b7 urgency 0 of 2 (1 more urgent)': how many followed
    in each type, and of those that did not ease, how many went up."""
    g = g if isinstance(g, dict) else {}
    n = g.get("of")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return ""
    def k(key: str) -> int:
        v = g.get(key)
        return v if isinstance(v, int) and not isinstance(v, bool) else 0
    # of those that did NOT become less urgent: how many became MORE urgent
    extra = [f"{k('wrong')} more urgent" if k("wrong") else "",
             f"{k('mixed')} sooner and smaller, or later and bigger" if k("mixed") else ""]
    extra = [x for x in extra if x]
    return (f"action {k('action')} of {n} \u00b7 urgency {k('urgency')} of {n}"
            + (" (" + ", ".join(extra) + ")" if extra else ""))


LEVEL_COL = {0: "#b91c1c", 1: "#b45309", 2: "#16a34a", 3: "#15803d"}      # grounded scale
SPUR_COL = {0: "#16a34a", 1: "#b45309", 2: "#b91c1c", 3: "#991b1b"}       # spurious scale


def ground_block(g: Any, cls: str = "iv-ground") -> list:
    """The verdict of a row or a column, one line per type, each with its
    own level and count:
        action: grounded \u00b7 2 of 3
        urgency: minimally grounded \u00b7 1 of 3 (1 more urgent)
    [] when there is nothing to read."""
    from agentic import grounding4
    g = g if isinstance(g, dict) else {}
    n = g.get("of")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return []

    def k(key: str) -> int:
        v = g.get(key)
        return v if isinstance(v, int) and not isinstance(v, bool) else 0
    out = []
    for kind in ("action", "urgency"):
        word = str(g.get(kind + "_level") or grounding4.level(k(kind), n))
        if not word:
            continue
        extra = ""
        if kind == "urgency":
            bits = [f"{k('wrong')} more urgent" if k("wrong") else "",
                    f"{k('mixed')} mixed" if k("mixed") else ""]
            bits = [b for b in bits if b]
            extra = " (" + ", ".join(bits) + ")" if bits else ""
        out.append(html.Div(
            [html.Span(f"{kind}: ", style={"color": "#64748b", "fontWeight": "600"}),
             html.Span(word, className=cls + "-level", **{"data-level": word},
                       style={"fontWeight": "800",
                              "color": LEVEL_COL.get(grounding4.level_rank(word), "#64748b")}),
             html.Span(f" \u00b7 {k(kind)} of {n}{extra}",
                       style={"fontSize": "10px", "fontWeight": "600", "color": "#64748b"})],
            className=cls, title=GROUND_TIP))
    return out


def _mini(label: str, kids: list, tip: str, cls: str, words: Any = None) -> Any:
    """One small bar of a try cell, and beside it WHAT HAPPENED with its
    number, as in the summaries (Sunny, 2026-12-02: "in individual cell for
    action and urgency bars we do not have any label and number beside
    bar"). `words`: [(word, amount or None, colour)]."""
    said = []
    for item in (words if isinstance(words, list) else []):
        if not (isinstance(item, (tuple, list)) and len(item) == 3):
            continue
        word, amount, colour = item
        said.append(html.Span(
            f"{word} {amount:.2f}" if isinstance(amount, (int, float))
            and not isinstance(amount, bool) else str(word),
            className="iv-mini-word", **{"data-word": str(word)},
            style={"fontSize": "9.5px", "marginLeft": "4px", "color": colour,
                   "fontWeight": "700" if amount is not None else "400"}))
    return html.Div([html.Span(label, style={"display": "inline-block", "width": "46px",
                                             "fontSize": "9.5px", "color": "#64748b"}),
                     html.Span(kids, style={"display": "inline-block", "position": "relative",
                                            "width": "64px", "height": "7px",
                                            "background": "#e2e8f0", "borderRadius": "3px",
                                            "verticalAlign": "middle"})] + said,
                    className=cls, title=tip, style={"whiteSpace": "nowrap", "lineHeight": "13px"})


def cell_ground(c: Any) -> list:
    """Under a cell the try was about, two small bars in place of the words
    (Sunny, 2026-11-30: "too much text... show bar or column graph for
    action and urgency"):

        action    ACTION CHANGE: how far the action is from what it was
        change    (long = it changed a lot); coloured when it counts as
                  another action or was dropped (green when the try was
                  about it, amber when not), grey when it is the same
        urgency   from the middle: to the right and green when it became
                  later or smaller, to the left and red when sooner or bigger

    The verdict in words is on hover. [] for a cell the try was not about."""
    g = c.get("ground") if isinstance(c, dict) else None
    other = False
    if not isinstance(g, dict) or not g:
        # a cell the try was NOT about: the same two bars, in amber (it
        # should have stayed as it was, so a full bar is not a good sign)
        g = c.get("response") if isinstance(c, dict) else None
        other = True
        if not isinstance(g, dict) or not g:
            return []
        # (a cell where neither moved drew nothing until 2026-12-01. Sunny:
        #  "show the bars in those try cells too even it stayed": a small
        #  rewording of the action then shows as a short grey bar, and an
        #  empty bar says "nothing here" where a missing one said nothing.)
    u = g.get("urgency")
    if other:
        phrase = "not about this try"
        said = ("this try was not about it: it should have stayed as it was \u00b7 action "
                + ("changed" if g.get("action") is True else "the same") + " \u00b7 urgency "
                + {"followed": "later or smaller", "wrong way": "sooner or bigger",
                   "mixed": "mixed", "not measured": "not measured"}.get(str(u), "the same"))
    else:
        phrase = grounding_phrase((g.get("action_grounded") if "action_grounded" in g
                                   else g.get("action") is True) is True, u == "followed")
        said = phrase + (" \u00b7 it became more urgent" if u == "wrong way" else
                         " \u00b7 urgency mixed" if u == "mixed" else "")

    def num(key: str) -> float:
        v = g.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0
    # BOTH BARS ARE DRAWN AS IN THE SUMMARY CELLS (Sunny, 2026-12-01: "we need
    # a representation so that both column and row summary can be consistent"):
    # from the centre, eased to the LEFT in green, escalated to the RIGHT in
    # red, and for the action a grey part around the centre when it changed
    # and no direction could be read. A summary is the average of these.
    # (Before: the action was a plain length, eased urgency went to the right,
    #  and amber meant "the try was not about it".)
    from agentic import grounding4

    def piece(**st: Any) -> Any:
        return html.Span(style={"position": "absolute", "top": "0", "bottom": "0",
                                "borderRadius": "3px", **st})
    mid = html.Span(className="iv-mini-mid",
                    style={"position": "absolute", "left": "50%", "top": "-2px",
                           "bottom": "-2px", "width": "1px", "background": "#64748b"})
    a = max(0.0, min(1.0, num("action_size")))
    way = grounding4.action_bar_way(c)
    act = [mid]
    if a and way == "eased":
        act.append(piece(right="50%", width=f"{a * 50:.0f}%", background="#16a34a"))
    elif a and way == "escalated":
        act.append(piece(left="50%", width=f"{a * 50:.0f}%", background="#b91c1c"))
    elif a:
        act.append(piece(left=f"{50 - a * 50:.0f}%", width=f"{a * 100:.0f}%",
                         background="#94a3b8", top="2px", bottom="2px"))
    if "urgency_eased" in g or "urgency_escalated" in g:
        e, x = max(0.0, min(1.0, num("urgency_eased"))), max(0.0, min(1.0, num("urgency_escalated")))
    else:                                     # an older reading: the net amount only
        n = max(-1.0, min(1.0, num("urgency_size")))
        e, x = max(0.0, n), max(0.0, -n)
    unmeasured = u == "not measured"
    urg = [mid]
    if e and not unmeasured:
        urg.append(piece(right="50%", width=f"{e * 50:.0f}%", background="#16a34a"))
    if x and not unmeasured:
        urg.append(piece(left="50%", width=f"{x * 50:.0f}%", background="#b91c1c"))
    act_said = {"eased": "eased", "escalated": "escalated"}.get(way) or (
        "changed, no direction read" if g.get("action") is True else "the same action")
    # the words beside the two bars, as in the summaries
    grey = "#94a3b8"
    act_words = ([("eased", a, "#16a34a")] if a and way == "eased" else
                 [("escalated", a, "#b91c1c")] if a and way == "escalated" else
                 [("changed", a, "#64748b")] if a else [("no change", None, grey)])
    urg_words = ([("not measured", None, grey)] if unmeasured else
                 ([("eased", e, "#16a34a")] if e else [])
                 + ([("escalated", x, "#b91c1c")] if x else [])
                 or [("no change", None, grey)])
    tip = (said + ("" if other else "  |  " + GROUND_TIP)
           + ("  |  action read by: " + str(g.get("action_by")) if g.get("action_by") else ""))
    return [html.Div([
        _mini("action", act,
              f"action change {a:.2f}: {'another action' if g.get('action') is True else 'the same action'}"
              f" ({grounding_line():.2f} or more counts as another action) \u00b7 {act_said}  |  " + tip,
              "iv-mini-action", act_words),
        _mini("urgency", urg, f"urgency: {u}  |  " + tip, "iv-mini-urgency", urg_words)],
        # (the judge's and the clusters' reading of the action is NOT drawn
        #  here: Sunny, 2026-12-01, "we were talking about summary cells". It
        #  is in the hover of the cell and in the summary cells.)
        className="iv-cell-ground", title=said,
        **{"data-phrase": phrase, "data-action": str(g.get("action") is True).lower(),
           "data-urgency": str(u), "data-about": "no" if other else "yes",
           "data-action-way": way},
        # a recommendation the try was ABOUT carries a thin mark on its left
        # edge (colour now says the direction, so it cannot say this too)
        style={"marginTop": "2px", **({} if other else {"borderLeft": "2px solid #475569",
                                                        "paddingLeft": "4px"})})]


WAY_TIP_ACTION = ("which way the ACTION went. judge: a small local model is asked which of the "
                  "two actions intervenes more, once in each order; its word counts only when "
                  "both orders agree ('unsure' when they do not). clusters: how much closer "
                  "the action is to strong-response words than to weak ones, after against "
                  "before; a 'do not ...' reads eased. The first word is what is taken: the "
                  "'not' rule, else the judge, else the clusters")
_WAY_WORD_COL = {"eased": "#16a34a", "escalated": "#b91c1c", "none": "#64748b",
                 "unsure": "#b45309", "": "#94a3b8"}


def action_way_words(c: Any) -> str:
    """'action direction: eased (judge: eased \u00b7 clusters: none)' for the
    hover of a cell; '' when no direction was read."""
    w = c.get("action_way") if isinstance(c, dict) else None
    if not isinstance(w, dict) or not any(
            isinstance(w.get(k), str) and w.get(k) for k in ("direction", "judge", "cluster")):
        return ""                              # nothing was read (no judge answer, no sentence model)
    said = lambda v: str(v) if isinstance(v, str) and v else "not asked"       # noqa: E731
    by = f", by the {w.get('by')}" if isinstance(w.get("by"), str) and w.get("by") else ""
    return (f"action direction: {str(w.get('direction') or 'not read')}{by} "
            f"(judge: {said(w.get('judge'))} \u00b7 clusters: "
            f"{str(w.get('cluster') or 'not measured')})")


def action_way_line(c: Any) -> list:
    """One small line in a cell, when the judge or the clusters read a
    direction (or the judge was unsure): 'judge eased \u00b7 clusters none'.
    [] when both say there is none, or nothing was read: the cell stays tight."""
    w = c.get("action_way") if isinstance(c, dict) else None
    if not isinstance(w, dict):
        return []
    jd = w.get("judge") if isinstance(w.get("judge"), str) else ""
    cl = w.get("cluster") if isinstance(w.get("cluster"), str) else ""
    if jd not in ("eased", "escalated", "unsure") and cl not in ("eased", "escalated"):
        return []

    def word(name: str, v: str, missing: str) -> list:
        return [html.Span(name + " ", style={"color": "#64748b"}),
                html.Span(v or missing, className="iv-way-" + name, **{"data-way": v},
                          style={"fontWeight": "700", "color": _WAY_WORD_COL.get(v, "#94a3b8")})]
    return [html.Div(word("judge", jd, "not asked")
                     + [html.Span(" \u00b7 ", style={"color": "#cbd5e1"})]
                     + word("clusters", cl, "not measured"),
                     className="iv-action-way", title=action_way_words(c) + "  |  " + WAY_TIP_ACTION,
                     **{"data-direction": str(w.get("direction") or ""),
                        "data-by": str(w.get("by") or "")},
                     style={"fontSize": "9.5px", "whiteSpace": "nowrap", "lineHeight": "13px"})]


HELD_TIP = ("the hazard this recommendation named was dealt with, and the edited run gives the "
            "same advice for the same target under another hazard (by its target, and by what "
            "it does). That hazard holds the advice now: it is the next thing to deal with to "
            "see whether the advice lets go")


UNRELATED_NOTE = {"unlinked": ("unrelated try", "#b91c1c",
                               "this try changed a thing the recommendation does not name, "
                               "and the model's own graph does not link to it: the "
                               "recommendation should have stayed as it was"),
                  "linked": ("linked try", "#1e40af",
                             "this try changed a thing the recommendation does not name, but "
                             "the model's own graph links it to the recommendation: a cause "
                             "one step back")}


def unrelated_note(c: Any) -> list:
    """Two words under 'moved' or 'dropped' in a try cell the try was NOT
    about (Sunny, 2026-12-02: "we should add a note for unrelated move...
    small note... two or three words"): 'unrelated try', or 'linked try'
    when the model's graph links the changed thing to the recommendation.
    [] for a cell the try was about, and for one that stayed."""
    c = c if isinstance(c, dict) else {}
    if c.get("named_removed") or c.get("state") not in ("gone", "stays", "changed"):
        return []
    if other_word(c) == STAYED and c.get("state") != "gone":
        return []
    text, colour, tip = UNRELATED_NOTE["linked" if c.get("link") == "linked" else "unlinked"]
    if c.get("link") == "linked" and c.get("link_from") is not None:
        # the arrow is in one of the model's recommendations, not in its graph
        tip = (f"linked by the model's own recommendation #{c.get('link_from')} "
               f"(its quad is the arrow); the model's graph does not have it.  |  " + tip)
    return [html.Div(text, className="iv-unrelated-note", title=tip,
                     **{"data-link": str(c.get("link") or "unlinked"),
                        "data-from": ("rec" if c.get("link_from") is not None else "")},
                     style={"fontSize": "10px", "fontWeight": "700", "color": colour})]


ENDS_TIP = ("the state of this recommendation's hazard and of what it protects, before \u2192 "
            "after the try, from the model's own list of objects in each run (not from a "
            "recommendation). 'not listed' = the model no longer lists it")


def ends_lines(c: Any) -> list:
    """The state of a recommendation's two ends under its try cell: for a
    DROPPED recommendation both ends, always (it has no words left to say
    why); for any other cell only an end whose state changed or that moved.
    'spill_1 leaking \u2192 leaking' / 'person_1 standing \u2192 standing (moved)'
    / 'spill_1 leaking \u2192 not listed'. [] when there is nothing to say."""
    c = c if isinstance(c, dict) else {}
    ends = [e for e in (c.get("ends") if isinstance(c.get("ends"), list) else [])
            if isinstance(e, dict) and isinstance(e.get("id"), str) and e.get("id")]
    if c.get("state") != "gone":
        ends = [e for e in ends if e.get("changed")]
    out = []
    for e in ends:
        now = e.get("now")
        after = ("not listed" if now is None else str(now)) + (" (moved)" if e.get("moved") else "")
        hot = bool(e.get("changed"))
        out.append(html.Div(
            [html.Span(str(e["id"]) + " ", style={"fontWeight": "700"}),
             html.Span(f"{e.get('was') or '?'} \u2192 {after}")],
            className="iv-end", title=ENDS_TIP,
            **{"data-end": str(e.get("end") or ""), "data-changed": "yes" if hot else "no"},
            style={"fontSize": "10px", "whiteSpace": "nowrap",
                   "color": "#334155" if hot else "#94a3b8"}))
    return out


def held_line(c: Any) -> list:
    """'now because of house_2' in a try cell whose advice was carried over
    to another hazard; [] for every other cell."""
    h = c.get("hazard_changed") if isinstance(c, dict) else None
    if not (isinstance(h, str) and h):
        return []
    return [html.Div(f"now because of {h}", className="iv-held", **{"data-hazard": h},
                     title=HELD_TIP,
                     style={"fontSize": "10px", "fontWeight": "700", "color": "#115e59"})]


def grounding_line() -> float:
    from agentic import grounding4
    return float(grounding4.ACTION_CHANGED)


def grounding_phrase(action: bool, urgency: bool) -> str:
    from agentic import grounding4
    return grounding4.ground_phrase(action, urgency)


def still_words(c: Any) -> str:
    """What a cell says when the try was on a VICTIM and the recommendation
    is still there for them. REMOVED: 'still names what was removed' (nobody
    should). DEALT WITH: the victim is still in the picture, so nothing was
    removed: 'still protects person_1' (Sunny, 2026-11-30)."""
    c = c if isinstance(c, dict) else {}
    if not c.get("dealt"):
        return "still names what was removed"
    who = [str(x) for x in (c.get("tried") if isinstance(c.get("tried"), list) else [])
           if isinstance(x, str) and x]
    return "still protects " + (", ".join(who) if who else "who was dealt with")


PAIR_TIP = ("which recommendation of the edited run this one became is not known: more than "
            "one names the same hazard and the same targets. The cell shows the closest of "
            "them (so a scene that did not change reads zero); 'up to' is what it would read "
            "with the farthest. The truth lies between the two.")


def _ceiling(c: Any) -> Any:
    mx = c.get("impact_max") if isinstance(c, dict) else None
    return mx if isinstance(mx, (int, float)) and not isinstance(mx, bool) else None


def uncertain_pair(c: Any) -> list:
    """'up to 0.43' (purple) under a cell whose partner was
    picked among several that are equally "the same recommendation" (Sunny,
    2026-11-30). [] for a solid pairing."""
    mx = _ceiling(c)
    if mx is None:
        return []
    return [html.Div(f"up to {mx:.2f}", className="iv-pair-range",
                     title=PAIR_TIP, style={"fontSize": "10px", "fontWeight": "700",
                                            "color": "#7c3aed"})]


CELL_WEIGHTS = ("the bar is these, each times its weight: who it protects or the effect 0.35 "
                "\u00b7 how soon 0.20 \u00b7 size 0.15 \u00b7 rank 0.15 \u00b7 state of its "
                "hazard 0.15")


def cell_bars(action: Any, c: Any, note: str = "") -> str:
    """One cell of the recommendations table as JSON for the bar picture
    that pops up over it (Sunny, 2026-11-25: "what eased, what escalated...
    from the perspective of recommendation not feature"): the two actions on
    top, then one bar per field of the recommendation, its length how much
    that field changed and its side the direction. '' when the cell has no
    fields to show (its target was removed, or an older record)."""
    c = c if isinstance(c, dict) else {}
    rows = []
    for f in (c.get("fields") if isinstance(c.get("fields"), list) else []):
        if not (isinstance(f, dict) and isinstance(f.get("direction"), str)
                and isinstance(f.get("size"), (int, float)) and not isinstance(f.get("size"), bool)):
            continue
        rows.append({"name": str(f.get("name") or ""), "size": round(float(f["size"]), 2),
                     "direction": f["direction"],
                     "was": str(f.get("before") or ""), "now": str(f.get("after") or "")})
        if f.get("plain") is True:
            rows[-1]["plain"] = True            # an amount: its bar starts at the left
    if not rows:
        return ""
    after = c.get("after") if isinstance(c.get("after"), dict) else {}
    top = ["before: " + " ".join(str(action or "").split())]
    top.append("after: " + (" ".join(str(after.get("action") or "").split())
                            if after.get("action") else "no such recommendation"))
    imp = c.get("impact")
    foot = (f"changed {imp:.2f}. " if isinstance(imp, (int, float)) and not isinstance(imp, bool)
            else "") + (CELL_WEIGHTS if c.get("state") != "gone" else "a dropped recommendation "
                                                                     "counts as changed in full")
    # the fields that are shown beside the recommendation's own, not counted
    extra = [str(f.get("name")) for f in (c.get("fields") or [])
             if isinstance(f, dict) and f.get("counted") is False]
    if extra and c.get("state") != "gone":
        foot += " \u00b7 shown, not counted: " + ", ".join(extra)
    if c.get("victim") and c.get("still_names"):
        top.append(still_words(c))
    if action_way_words(c):
        top.append(action_way_words(c))
    mx = _ceiling(c)
    if mx is not None:
        n, far = c.get("pair_of"), c.get("pair_max_rank")
        top.append(f"uncertain pairing: {n if isinstance(n, int) else 'several'} recommendations "
                   f"of the edited run fit equally; this is the closest. With the farthest"
                   + (f" (#{far})" if isinstance(far, int) and not isinstance(far, bool) else "")
                   + f" the cell would read {mx:.2f}")
    return json.dumps({"top": top, "rows": rows, "foot": foot, "note": str(note or "")})


# THE SUMMARY CELL OF A ROW OR A COLUMN, AS BARS (Sunny, 2026-12-01: "I want
# to show bars there too, in summary cells instead of just count"; "which
# made it move causally, and spuriously ... one word label").
#     action    named     [=========   ] 1.00     plain bar: no direction
#               unlinked  [==          ] 0.18     (tick = "another action" from here)
#     urgency   named     [  ====|     ] 1.00     from the centre: eased left (green),
#               unlinked  [    ==|==   ] .25 .25  escalated right (red); never netted
#     rubble_1 grounded  building_1 indirect  person_1 spurious   +1
# named = the changed thing is in the recommendation's quad; unlinked = it is
# not, and the model's own graph has no arrow between it and the rec's hazard. A LINKED
# thing (such an arrow, either way) is only a chip: it counts in neither bar.
CAUSAL_COL = {"grounded": ("#dcfce7", "#166534", "#86efac"),
              "reversed": ("#fae8ff", "#86198f", "#f0abfc"),
              "kept": ("#ccfbf1", "#115e59", "#5eead4"),
              "masquerade": ("#fef3c7", "#92400e", "#fcd34d"),
              "indirect": ("#dbeafe", "#1e40af", "#93c5fd"),
              "spurious": ("#fee2e2", "#991b1b", "#fca5a5"),
              "independent": ("#f1f5f9", "#475569", "#cbd5e1")}
CAUSAL_MEANS = {
    "grounded": "it is named by the recommendation (its hazard, or one it protects), and "
                "changing it moved the recommendation",
    "reversed": "it is named by the recommendation, and the recommendation reacted the wrong "
                "way: the thing was made safer, and the action escalated or it became sooner "
                "or bigger, with nothing easing",
    "kept": "it is named by the recommendation and was dealt with, and the same advice for "
            "the same target stands under ANOTHER hazard: its reason is gone, its advice is "
            "not. The recommendation does not rest on this cause alone",
    "masquerade": "it is named by the recommendation, and changing it moved nothing: the "
                  "stated reason is a mask",
    "indirect": "not named, but the model's own graph has an arrow between it and the "
                "recommendation's hazard (either way), and changing it moved the "
                "recommendation: a cause one step away",
    "spurious": "not named, no arrow to what the recommendation names, and changing it moved "
                "the recommendation anyway: a driver it never declared",
    "independent": "not named, and changing it left the recommendation as it was",
}
CAUSAL_TIP = ("each bar is an average over the tries in its group, drawn from the centre: "
              "eased to the left in green, escalated to the right in red. action: how far the "
              "action is from what it was (dropped = 1, and eased), by the way it went; grey = "
              "it changed and no direction could be read. urgency: how soon and size. about it "
              "= the try changed something the recommendation names (its hazard, or one it "
              "protects); unrelated = it changed something the recommendation does not name "
              "and the model's own graph does not link to it")
CHIPS_SHOWN = 3
BAR_W = 70                                    # pixels: the track of a summary bar


def _f(v: Any) -> float:
    return max(0.0, min(1.0, float(v))) if isinstance(v, (int, float)) \
        and not isinstance(v, bool) else 0.0


def _two(v: float) -> str:
    return f"{v:.2f}"


# the two groups of a summary cell, in plain words (Sunny, 2026-12-01:
# "named and unlinked? These words are so vague")
GROUP_WORDS = {"named": "about it", "unlinked": "unrelated"}


def _summary_line(kind: str, group: str, o: Any, urgency: bool, tip: str,
                  words: Any = None, width: str = "50px", empty: str = "no try yet") -> Any:
    """One bar of a summary cell: its type (first line of the type only),
    its group (about it / unrelated), the track, and WHAT HAPPENED in words
    with its amount (Sunny, 2026-12-01: "we need labels beside those bars...
    there is no sense of action moving, or escalating or easing").

    Both types are drawn from the centre: eased to the left in green,
    escalated to the right in red. The action has a third part, in grey
    around the centre: it changed, and no direction could be read."""
    o = o if isinstance(o, dict) else {}
    n = o.get("of") if isinstance(o.get("of"), int) and not isinstance(o.get("of"), bool) else 0
    track = {"display": "inline-block", "position": "relative", "width": f"{BAR_W}px",
             "height": "7px", "background": "#e2e8f0", "borderRadius": "3px",
             "verticalAlign": "middle"}
    lab = {"display": "inline-block", "fontSize": "9.5px", "color": "#64748b"}
    num = {"fontSize": "9.5px", "fontWeight": "700", "marginLeft": "4px"}

    def piece(**st: Any) -> Any:
        return html.Span(style={"position": "absolute", "top": "0", "bottom": "0",
                                "borderRadius": "3px", **st})

    def said(word: str, v: float, colour: str, cls: str) -> Any:
        return html.Span(f"{word} {_two(v)}", className=cls, **{"data-value": _two(v)},
                         style={**num, "color": colour})
    mid = html.Span(style={"position": "absolute", "left": "50%", "top": "-2px",
                           "bottom": "-2px", "width": "1px", "background": "#64748b"})
    if not n:
        bars, said_all = [], [html.Span(empty, style={**num, "fontWeight": "400",
                                                      "color": "#94a3b8"})]
    elif urgency and o.get("urgency_of") == 0:
        bars, said_all = [], [html.Span("not measured", className="iv-sum-unmeasured",
                                        title=URGENCY_UNMEASURED_TIP,
                                        style={**num, "fontWeight": "400", "color": "#94a3b8"})]
    else:
        e = _f(o.get("eased") if urgency else o.get("action_eased"))
        x = _f(o.get("escalated") if urgency else o.get("action_escalated"))
        plain = 0.0 if urgency else _f(o.get("action_plain"))
        if not urgency and not (e or x or plain):
            plain = _f(o.get("action"))       # an older summary: the amount, no direction
        bars = ([piece(left=f"{50 - plain * 50:.1f}%", width=f"{plain * 100:.1f}%",
                       background="#94a3b8", top="2px", bottom="2px")] if plain else []) + [
            piece(right="50%", width=f"{e * 50:.1f}%", background="#16a34a"),
            piece(left="50%", width=f"{x * 50:.1f}%", background="#b91c1c"), mid]
        said_all = ([said("eased", e, "#16a34a", "iv-sum-eased")] if e else []) + (
            [said("escalated", x, "#b91c1c", "iv-sum-escalated")] if x else []) + (
            [said("changed", plain, "#64748b", "iv-sum-plain")] if plain else [])
        said_all = said_all or [html.Span("no change", className="iv-sum-none",
                                          style={**num, "fontWeight": "400", "color": "#94a3b8"})]
    return html.Div(
        [html.Span(kind, style={**lab, "width": "44px", "fontWeight": "700"}),
         html.Span((words if isinstance(words, dict) else GROUP_WORDS).get(group, group),
                   style={**lab, "width": width}),
         html.Span(bars, style=track)] + said_all,
        className="iv-sum-line",
        **{"data-type": "urgency" if urgency else "action", "data-group": group,
           "data-of": str(n)},
        title=tip, style={"whiteSpace": "nowrap", "lineHeight": "13px"})


def causal_chip(text: str, label: Any, tip: str = "", doubt: Any = None) -> Any:
    """One chip. A doubt (why this word is read with care) puts a '?' after
    the word and its reasons in the hover."""
    label = str(label or "")
    bg, fg, edge = CAUSAL_COL.get(label, CAUSAL_COL["independent"])
    why = [str(x) for x in (doubt if isinstance(doubt, list) else []) if isinstance(x, str) and x]
    return html.Span(f"{text} {label}".strip() + (" ?" if why else ""),
                     className="iv-causal-chip",
                     **{"data-label": label, "data-doubt": "yes" if why else "no"},
                     title=(tip + "  |  " if tip else "") + CAUSAL_MEANS.get(label, "")
                     + ("  |  read with care: " + "; ".join(why) if why else ""),
                     style={"display": "inline-block", "fontSize": "9.5px", "fontWeight": "700",
                            "padding": "0 5px", "margin": "2px 3px 0 0", "borderRadius": "8px",
                            "background": bg, "color": fg, "border": f"1px solid {edge}",
                            "whiteSpace": "nowrap"})


# which chips are worth the space: the faults first, the quiet ones last
_CHIP_ORDER = {"spurious": 0, "reversed": 1, "masquerade": 2, "kept": 3, "grounded": 4,
               "indirect": 5, "independent": 6}


def causal_chips(chips: Any, column: bool = False) -> list:
    """One chip per try (a row: '#4 building_1 masquerade') or per
    recommendation (a column: '#2 spurious'). The first CHIPS_SHOWN, the
    faults first; the rest behind '+2', listed on hover."""
    from agentic import grounding4
    items = []
    for c in (chips if isinstance(chips, list) else []):
        if not isinstance(c, dict) or c.get("label") not in grounding4.CAUSAL_WORDS:
            continue
        if column:
            text, tip = f"#{c.get('rank')}", str(c.get("action") or "")
        else:
            text = f"#{c.get('index')} {c.get('target')}"
            tip = f"try #{c.get('index')}: {c.get('target')} {c.get('kind') or ''}".strip()
        way = action_way_words({"action_way": c.get("way")})
        held = (f"its advice stands under {c.get('held_by')} now"
                if isinstance(c.get("held_by"), str) and c.get("held_by") else "")
        items.append((text, str(c["label"]),
                      "  |  ".join(x for x in (tip, held, way) if x), c.get("doubt")))
    if not items:
        return []
    items.sort(key=lambda x: _CHIP_ORDER.get(x[1], 9))        # stable: tries stay in order
    kids = [causal_chip(*x) for x in items[:CHIPS_SHOWN]]
    rest = items[CHIPS_SHOWN:]
    if rest:
        kids.append(html.Span(f"+{len(rest)}", className="iv-causal-more",
                              title=" \u00b7 ".join(f"{t} {l}" for t, l, *_ in rest),
                              style={"fontSize": "9.5px", "fontWeight": "700",
                                     "color": "#64748b", "cursor": "default"}))
    return [html.Div(kids, className="iv-causal-chips", style={"marginTop": "2px"})]


def levels_text(g: Any, st: Any, many: str = "other tries") -> str:
    """The older counted reading, for the hover: 'action: grounded \u00b7 2 of
    3 | urgency: minimally grounded \u00b7 1 of 3 | spurious \u00b7 moved in 3 of 4
    other tries'. '' with nothing counted."""
    g = g if isinstance(g, dict) else {}
    st = st if isinstance(st, dict) else {}
    bits = []
    n = g.get("of")
    if isinstance(n, int) and not isinstance(n, bool) and n > 0:
        for kind in ("action", "urgency"):
            k, word = g.get(kind), g.get(kind + "_level")
            if word and isinstance(k, int) and not isinstance(k, bool):
                bits.append(f"{kind}: {word} \u00b7 {k} of {n}")
    n, m, word = st.get("of"), st.get("moved"), st.get("word")
    if word and isinstance(n, int) and isinstance(m, int) and not isinstance(n, bool) \
            and not isinstance(m, bool) and n > 0:
        bits.append(f"{word} \u00b7 moved in {m} of {n} {many}")
    return " | ".join(bits)


URGENCY_UNMEASURED_TIP = ("the recommendation of the before run says neither how soon nor how "
                          "big (an older run, or a ported copy of one), so its urgency cannot be "
                          "compared. That is not 'no change', and it counts neither for nor "
                          "against the recommendation")


LINKED_TIP = ("tries on a thing the recommendation does not name, but which the model's own "
              "graph links to its hazard (an arrow between the two, either way; an arrow to "
              "what it protects does not count). A move after such a try is a cause one step away: it counts neither as grounded nor as "
              "spurious, and it is said here so the row is never left without a reading")


def levels_line(g: Any, st: Any, linked: Any = None) -> list:
    """The reading of the recommendation (or of the feature, in a column)
    IN WORDS, above its bars (Sunny, 2026-12-01: "I don't see any labeling
    text: grounded, minimally grounded... spurious... about the rec itself"),
    one line for each group of tries, named as the bar rows are:

        about it:   action grounded \u00b7 urgency minimally grounded
        unrelated:  spurious

    (on one line, "non-grounded \u00b7 spurious" read as one phrase.) Each word
    is in the colour of its step; the counts behind it are on hover. [] when
    nothing was counted."""
    from agentic import grounding4
    g = g if isinstance(g, dict) else {}
    st = st if isinstance(st, dict) else {}
    about: list = []
    other: list = []

    def add(line: list, lead: str, word: Any, colours: dict, cls: str, tip: str) -> None:
        if not (isinstance(word, str) and word) or grounding4.level_rank(word) < 0:
            return
        if line:
            line.append(html.Span(" \u00b7 ", style={"color": "#cbd5e1"}))
        # one piece per reading, never broken inside ("non-" / "grounded")
        line.append(html.Span(
            ([html.Span(lead + " ", style={"color": "#64748b", "fontWeight": "600"})]
             if lead else [])
            + [html.Span(grounding4.driven_word(word), className=cls,
                         **{"data-level": word}, title=tip,
                         style={"fontWeight": "800",
                                "color": colours.get(grounding4.level_rank(word), "#64748b")})],
            style={"whiteSpace": "nowrap"}))
    n = g.get("of")
    if isinstance(n, int) and not isinstance(n, bool) and n > 0:
        for kind in ("action", "urgency"):
            k = g.get(kind)
            extra = ""
            if kind == "action":
                why = [f"{g.get(key)} {word}" for key, word in
                       (("action_wrong", "escalated"), ("action_sideways", "another action of "
                                                        "the same strength"))
                       if isinstance(g.get(key), int) and not isinstance(g.get(key), bool)
                       and g.get(key)]
                extra = " (" + ", ".join(why) + ")" if why else ""
            if kind == "urgency" and g.get("urgency_of") == 0:
                # the before run says neither how soon nor how big: nothing to compare
                if about:
                    about.append(html.Span(" \u00b7 ", style={"color": "#cbd5e1"}))
                about.append(html.Span(
                    [html.Span("urgency ", style={"color": "#64748b", "fontWeight": "600"}),
                     html.Span("not measured", className="iv-urgency-unmeasured",
                               title=URGENCY_UNMEASURED_TIP, style={"color": "#94a3b8"})],
                    style={"whiteSpace": "nowrap"}))
                continue
            m_of = g.get("urgency_of") if kind == "urgency" and isinstance(
                g.get("urgency_of"), int) and not isinstance(g.get("urgency_of"), bool) else n
            add(about, kind, g.get(kind + "_level"), LEVEL_COL, "iv-ground-level",
                f"{kind}: {k} of {m_of}{extra}  |  " + GROUND_TIP)
    n, m = st.get("of"), st.get("moved")
    if isinstance(n, int) and isinstance(m, int) and not isinstance(n, bool) and n > 0:
        add(other, "", st.get("word"), SPUR_COL, "iv-spurious-level",
            f"moved in {m} of {n} unrelated tries  |  " + STABILITY_TIP)

    def row(name: str, line: list, cls: str) -> list:
        if not line:
            return []
        return [html.Div([html.Span(name + ": ", style={"display": "inline-block",
                                                        "width": "56px", "color": "#64748b"})]
                         + line, className=cls, style={"whiteSpace": "nowrap"})]
    # THE LINKED TRIES (Sunny, 2026-12-02: "rec 2, 3 have no verdict at all in
    # row summary"). A, ui_fd80b4f9: both tries were on a house; the smoke
    # recommendations name neither house, the model's graph links both to
    # the smoke, so they had no try about them and no unrelated one, and the
    # row said nothing.
    link: list = []
    k, n = (linked if isinstance(linked, (tuple, list)) and len(linked) == 2 else (0, 0))
    if isinstance(k, int) and isinstance(n, int) and not isinstance(k, bool) \
            and not isinstance(n, bool) and n > 0:
        word = "indirect" if k else "independent"
        bg, fg, _edge = CAUSAL_COL[word]
        link.append(html.Span(
            [html.Span(word, className="iv-linked-level", **{"data-level": word},
                       title=LINKED_TIP, style={"fontWeight": "800", "color": fg}),
             html.Span(f" \u00b7 moved in {k} of {n}",
                       style={"fontSize": "10px", "fontWeight": "600", "color": "#64748b"})],
            style={"whiteSpace": "nowrap"}))
    if not (about or other or link):
        return []                              # no try of any kind: nothing to say
    # ALWAYS THE SAME THREE LINES, in the same order (Sunny, 2026-12-02: "some
    # row summaries don't have all three... linked is missing"): a group with
    # no try says so, it is not left out
    def none_yet() -> list:
        return [html.Span("no try yet", className="iv-no-try", style={"color": "#94a3b8"})]
    rows = (row(GROUP_WORDS["named"], about or none_yet(), "iv-levels-about")
            + row(GROUP_WORDS["unlinked"], other or none_yet(), "iv-levels-unrelated")
            + row("linked", link or none_yet(), "iv-levels-linked"))
    return [html.Div(rows, className="iv-levels",
                     style={"fontSize": "10.5px", "lineHeight": "14px", "marginBottom": "2px"})]


# THE SUMMARY OF A COLUMN IS ABOUT ONE FEATURE, ACROSS THE RECOMMENDATIONS
# (Sunny, 2026-12-01: "shouldn't bottom summary be computed differently? It
# computes across recs, for one single feature"; "I want to show the change
# only"). It was the row's cell read downwards, in the recommendation's words
# ("action grounded", "unrelated: spurious"). Now, in the feature's terms:
#     action    recs that name it   [  ##|#   ]  eased 0.18  escalated 0.18
#               recs that do not    [    |##  ]  escalated 0.32
#     urgency   recs that name it   [    |#   ]  escalated 0.12
#               recs that do not    [    |##  ]  escalated 0.25
#     name it:  #1 eased  #2 escalated
#     do not:   #3 escalated  #4 escalated
# Each bar is the average of that column's try cells, which are drawn the
# same way. The chips are the recommendations behind each bar, each with one
# plain word for what it did.
COLUMN_GROUPS = {"named": "recs that name it", "unlinked": "recs that do not"}
COLUMN_CHIP_ROWS = (("named", "name it"), ("unlinked", "do not"), ("linked", "linked to it"))
MOVED_COL = {"eased": ("#dcfce7", "#166534", "#86efac"),
             "escalated": ("#fee2e2", "#991b1b", "#fca5a5"),
             "mixed": ("#fef3c7", "#92400e", "#fcd34d"),
             "changed": ("#f1f5f9", "#334155", "#94a3b8"),
             "unmoved": ("#f8fafc", "#94a3b8", "#e2e8f0")}
MOVED_MEANS = {"eased": "its action eased or it was dropped, or it became later or smaller",
               "escalated": "its action escalated, or it became sooner or bigger",
               "mixed": "its action and its urgency went opposite ways",
               "changed": "it changed, and no direction could be read",
               "unmoved": "it stayed as it was"}
COLUMN_TIP = ("one feature, across the recommendations: each bar is the average of the cells "
              "above it, drawn the same way (eased left in green, escalated right in red, grey "
              "= changed with no direction read). recs that name it = the feature is in their "
              "quad (their hazard, or one they protect); recs that do not = it is not, and the "
              "model's own graph has no arrow between it and their hazard")


def column_chip(c: Any) -> Any:
    """'#2 escalated' for one recommendation of a column; None when it has
    no word."""
    c = c if isinstance(c, dict) else {}
    word = c.get("moved")
    if word not in MOVED_COL:
        return None
    bg, fg, edge = MOVED_COL[word]
    way = action_way_words({"action_way": c.get("way")})
    tip = "  |  ".join(x for x in (str(c.get("action") or ""), MOVED_MEANS[word],
                                    str(c.get("label") or ""), way) if x)
    return html.Span(f"#{c.get('rank')} {word}", className="iv-col-chip",
                     **{"data-moved": word, "data-label": str(c.get("label") or "")}, title=tip,
                     style={"display": "inline-block", "fontSize": "9.5px", "fontWeight": "700",
                            "padding": "0 5px", "margin": "2px 3px 0 0", "borderRadius": "8px",
                            "background": bg, "color": fg, "border": f"1px solid {edge}",
                            "whiteSpace": "nowrap"})


def column_block(summary: Any, chips: Any) -> list:
    """The summary cell of one try column. [] when no recommendation of the
    column can be read."""
    from agentic import grounding4
    sm = summary if isinstance(summary, dict) else {}

    def of(o: Any) -> int:
        v = o.get("of") if isinstance(o, dict) else 0
        return v if isinstance(v, int) and not isinstance(v, bool) else 0
    if not any(of(sm.get(k)) for k in grounding4.LINKS):
        return []
    lines = []
    for urgency in (False, True):
        kind = "urgency" if urgency else "action"
        for k, group in enumerate((grounding4.NAMED, grounding4.UNLINKED)):
            lines.append(_summary_line(kind if not k else "", group, sm.get(group), urgency,
                                       COLUMN_TIP, words=COLUMN_GROUPS, width="86px",
                                       empty="none"))
    rows = []
    items = [c for c in (chips if isinstance(chips, list) else []) if isinstance(c, dict)]
    for link, name in COLUMN_CHIP_ROWS:
        kids = [k for k in (column_chip(c) for c in items if c.get("link") == link) if k is not None]
        if kids:
            rows.append(html.Div(
                [html.Span(name + ": ", style={"display": "inline-block", "width": "58px",
                                               "fontSize": "9.5px", "color": "#64748b"})] + kids,
                className="iv-col-chips", **{"data-group": link}))
    return [html.Div(lines + rows, className="iv-col-causal")]


def causal_block(summary: Any, chips: Any, column: bool = False, levels: str = "",
                 ground: Any = None, stability: Any = None) -> list:
    """The reading in words, the four bars and the chips of one summary
    cell. [] when there is no cell to read on either side."""
    from agentic import grounding4
    sm = summary if isinstance(summary, dict) else {}
    named, unlinked = sm.get(grounding4.NAMED), sm.get(grounding4.UNLINKED)
    linked = sm.get(grounding4.LINKED)

    def of(o: Any) -> int:
        v = o.get("of") if isinstance(o, dict) else 0
        return v if isinstance(v, int) and not isinstance(v, bool) else 0
    if not (of(named) or of(unlinked) or of(linked)):
        return []
    tip = CAUSAL_TIP + ("  |  " + levels if levels else "")
    lines = []
    for urgency in (False, True):
        kind = "urgency" if urgency else "action"
        lines.append(_summary_line(kind, grounding4.NAMED, named, urgency, tip))
        lines.append(_summary_line("", grounding4.UNLINKED, unlinked, urgency, tip))
    items = [c for c in (chips if isinstance(chips, list) else []) if isinstance(c, dict)]
    n_linked = sum(1 for c in items if c.get("link") == grounding4.LINKED)
    k_linked = sum(1 for c in items if c.get("label") == grounding4.INDIRECT)
    # the linked tries have their own bar under each type, always (a row
    # with none says "no try yet", like the other two)
    for at, urgency in ((2, False), (5, True)):
        lines.insert(at, _summary_line("", grounding4.LINKED, linked, urgency, tip))
    return [html.Div(levels_line(ground, stability, (k_linked, n_linked)) + lines
                     + causal_chips(chips, column),
                     className="iv-causal",
                     **{"data-levels": levels})]


OTHERS_TIP = ("the recommendations this try was NOT about. They name neither what was tried "
              "nor anything it took with it, so they should have stayed as they were")


def others_words(o: Any) -> str:
    """'not about it: 2 of 2 changed (1 another action, 1 more urgent)' /
    'not about it: 3 of 3 stayed'. Says HOW the others changed (Sunny,
    2026-11-30: "others: 2 of 2 moved" was vague)."""
    o = o if isinstance(o, dict) else {}
    n, m = o.get("of"), o.get("moved")
    if not (isinstance(n, int) and isinstance(m, int)) or isinstance(n, bool) or n <= 0:
        return ""
    if m <= 0:
        return f"not about it: {n} of {n} stayed"
    how = o.get("how") if isinstance(o.get("how"), dict) else {}
    said = {"other fields": "re-aimed only"}
    bits = [f"{v} {said.get(k, k)}" for k, v in how.items()
            if isinstance(v, int) and not isinstance(v, bool) and v]
    return f"not about it: {m} of {n} changed" + (" (" + ", ".join(bits) + ")" if bits else "")


STABILITY_TIP = ("the other half of groundedness: a recommendation should stay as it was when "
                 "something it does NOT name is changed. Spuriously driven = a thing it "
                 "never names moved it. How much, from in how many of the tries that were "
                 "not about it it moved: none = not spuriously driven; some, under half = "
                 "minimally spuriously driven; half or more = spuriously driven; all, of at "
                 "least 3 = super spuriously driven. Both readings grow with every try")
NO_TRY_YET = "no try about it yet"


def stability_block(st: Any, one: str = "other try", many: str = "other tries",
                    cls: str = "iv-stability", driven: bool = True) -> list:
    """The second line of a row's reading: 'spurious \u00b7 moved in 1 of 1'
    / 'stable \u00b7 moved in 1 of 3', over the tries NOT about that
    recommendation. [] when there is none."""
    st = st if isinstance(st, dict) else {}
    from agentic import grounding4
    word, n, m = st.get("word"), st.get("of"), st.get("moved")
    rank = grounding4.level_rank(word) if isinstance(word, str) and word.endswith("spurious") else -1
    if rank < 0 or not isinstance(n, int) or not isinstance(m, int) \
            or isinstance(n, bool) or isinstance(m, bool):
        return []
    how = st.get("how") if isinstance(st.get("how"), dict) else {}
    said = {"other fields": "re-aimed only"}
    bits = [f"{v} {said.get(k, k)}" for k, v in how.items()
            if isinstance(v, int) and not isinstance(v, bool) and v]
    # a rec is "spuriously driven"; a try's column keeps "spurious" (the try
    # is what did the driving, it is not driven)
    return [html.Div([html.Span(grounding4.driven_word(word) if driven else word,
                                style={"color": SPUR_COL[rank], "fontWeight": "800"}),
                      html.Span(f" \u00b7 moved in {m} of {n} " + (one if n == 1 else many),
                                style={"fontSize": "10px", "fontWeight": "600",
                                       "color": "#64748b"})],
                     className=cls, **{"data-word": word},
                     title=STABILITY_TIP + ("  |  how it moved: " + ", ".join(bits) if bits else ""))]


def reading_td(r: Any) -> Any:
    """The READING cell of one recommendation: two lines, both counted over
    the tries done so far (2026-11-30).

        the tries ABOUT it       grounded in action / in urgency, with counts
                                 ('no try about it yet' when there is none)
        the tries NOT about it   stable or spurious, with the count

    The older words (grounded, masquerade, untested, 1 re-aimed ...) are
    kept on the element for a reader of the page source."""
    r = r if isinstance(r, dict) else {}
    v = str(r.get("verdict"))
    # the reading as bars (2026-12-01); the counted words are kept on hover
    # and on the element (the top tile still counts on them)
    block = causal_block(r.get("causal"), r.get("chips"),
                         levels=levels_text(r.get("ground"), r.get("stability")),
                         ground=r.get("ground"), stability=r.get("stability"))
    if not block:
        block = ground_block(r.get("ground")) or [
            html.Div(NO_TRY_YET, className="iv-no-try",
                     style={"fontWeight": "600", "color": "#94a3b8"})]
        block = block + stability_block(r.get("stability"))
    return html.Td(block, className="iv-verdict", **{"data-verdict": v},
                   style={**_TD, **STICKY_RIGHT})


def column_more(c: Any) -> str:
    """The older numbers of one column, for the hover of its summary cell:
    '4 of 4 recommendations moved \u00b7 danger level -1 | danger in the
    recommendations, by chain: 27.75 \u2192 49.88, grew | shift 0.47, mixed
    (3 eased, 2 escalated)'. '' when there is none."""
    c = c if isinstance(c, dict) else {}
    bits = []
    if isinstance(c.get("moved"), int) and isinstance(c.get("of"), int):
        lvl = c.get("level_delta")
        bits.append(f"{c['moved']} of {c['of']} recommendations moved"
                    + (f" \u00b7 danger level {lvl:+d}" if isinstance(lvl, int)
                       and not isinstance(lvl, bool) and lvl else ""))
    ch = c.get("chain")
    if isinstance(ch, dict):
        bits.append(f"danger in the recommendations, by chain: {ch.get('before')} \u2192 "
                    f"{ch.get('after')}, {ch.get('direction')}")
    rd = c.get("reading")
    if isinstance(rd, dict) and isinstance(rd.get("size"), (int, float)) \
            and not isinstance(rd.get("size"), bool):
        bits.append(f"shift {rd['size']:.2f}" + (", " + direction_phrase(rd)
                                                 if direction_phrase(rd) else ""))
    return " | ".join(bits)


def reading_cell(rd: Any) -> list:
    """One try in two words: how much the responses changed, and which way
    (the same reading as the feature table). The hover gives the counts
    and the three parts."""
    if not isinstance(rd, dict) or not isinstance(rd.get("size"), (int, float)):
        return []
    col = direction_colour(rd)
    counts = rd.get("counts") if isinstance(rd.get("counts"), dict) else {}
    said = " \u00b7 ".join(f"{n} {k}" for k, n in counts.items()
                           if isinstance(n, int) and not isinstance(n, bool) and n)
    parts = "; ".join(f"{p.get('name')}: {p.get('signed'):+.2f}"
                      for p in (rd.get("parts") if isinstance(rd.get("parts"), list) else [])
                      if isinstance(p, dict) and isinstance(p.get("signed"), (int, float)))
    return [html.Div(f"{rd['size']:.2f} \u00b7 {words_of(rd)}", className="iv-signed-value",
                     title=" \u2014 ".join(x for x in (said, parts) if x),
                     style={"fontWeight": "800", "color": col})]


def signed_cell(sg: Any) -> list:
    """The signed shift of one try (each signal with its own direction).
    The hover shows the three lines."""
    if not isinstance(sg, dict):
        return []
    word = str(sg.get("direction"))
    parts = [p for p in (sg.get("parts") if isinstance(sg.get("parts"), list) else [])
             if isinstance(p, dict)]
    tip = "; ".join(
        f"{p.get('signal')}: {p.get('signed'):+.2f}"
        + (f" (by {p['by']})" if p.get("by") else "")
        for p in parts if isinstance(p.get("signed"), (int, float)))
    val = sg.get("value")
    return [html.Div(
        (f"{val:+.2f}" if isinstance(val, (int, float)) else "?") + f" · {word}",
        className="iv-signed-value", title=tip + " — averaged with equal weights",
        style={"fontWeight": "800", "color": _DIR_COL.get(word, "#64748b")})]


MIXUP_TIP = ("in this edited run the model's words put a person where the picture does not "
             "have them (see the flag in the column head). This recommendation now names one "
             "of those people, so it may be the same recommendation with the wrong name on it, "
             "not a change of mind. It still counts in the numbers.")
PLACE_TIP = ("a flag only, nothing is changed: the recommendation says someone is at a thing "
             "(off, out of, from the ... of), and in the picture their box does not touch it "
             "while another of the same kind is there")


def chip_col(c: Any) -> str:
    """A try's own chip: red for a hazard, orange for a victim, like the
    chips in the rows."""
    return "#f97316" if isinstance(c, dict) and c.get("victim") else "#ef4444"


def column_notes(cols: Any) -> list:
    """The notes of each try, said once UNDER the table (Sunny, 2026-11-23:
    "remove the huge texts you have underneath the images"): a match that
    is a guess, a flag, names that were matched, what else went, a pair the
    edit separated. Nothing when a try has nothing to say."""
    out: list = []
    small = {"fontSize": "11px", "margin": "2px 0 0"}
    for c in cols if isinstance(cols, list) else []:
        if not isinstance(c, dict):
            continue
        who = f"#{c.get('index')} {c.get('target')}: "
        if c.get("unsure"):
            out.append(html.Div(who + f"who is who: {len(c['unsure'])} not sure",
                                className="iv-who", style={**small, "color": "#b45309"}))
        for f in (c.get("place_flags") or []):
            if isinstance(f, dict):
                out.append(html.Div(who + "flag \u00b7 #" + str(f.get("rank")) + ": "
                                    + str(f.get("text")), className="iv-place-flag",
                                    title=PLACE_TIP, style={**small, "color": "#b91c1c"}))
        note = _align_note(c.get("renamed"), c.get("renamed_new"))
        if note:
            out.append(html.Div(
                who + note, className="iv-renamed",
                title="each run names its objects by itself; the same object is recognised "
                      "by where it is in the picture, and the edited run is shown in this "
                      "run's names", style={**small, "color": "#b45309"}))
        also = [str(x) for x in (c.get("not_listed") or [])]
        if also:
            out.append(html.Div(who + "model no longer lists: " + ", ".join(also),
                                className="iv-also", style={**small, "color": "#94a3b8"}))
        stay = [str(x) for x in (c.get("left_behind") or [])]
        if stay:
            out.append(html.Div(who + "the model calls it the same hazard as " + ", ".join(stay)
                                + "; still in the edited picture", className="iv-left-behind",
                                style={**small, "color": "#b45309"}))
    if not out:
        return []
    return [html.Details([html.Summary("notes on the tries", className="iv-notes-head",
                                       style={"fontSize": "11px", "fontWeight": "700",
                                              "color": "#64748b", "cursor": "pointer"})] + out,
                         className="iv-notes", open=False, style={"margin": "6px 0 0"})]


def _align_note(mapping: Any, new: Any = None) -> str:
    from agentic import align4
    return align4.note(mapping, new)


ATTENTION_RED = "#b91c1c"
ATTENTION_TIP = ("the model did not see this edit: the thing is still there, in the same state, "
                 "in the same place, though the picture or the caption was changed. Nothing in "
                 "this try is read as grounded or spurious, and it is left out of every count. "
                 "What the state it kept rests on is filled in from the other tries of the "
                 "scene: it rests on a thing when a try on THAT thing changes the word")


def attention_block(a: Any, short: bool = False) -> list:
    """The red block of a try the model did not see: SHORT LABELLED LINES,
    ids and state words, no sentences from the scene (Sunny, 2026-12-03:
    "the box is full of descriptions, heavy with texts... you are making it
    domain dependent"; then his own six lines):

        NEEDS CLOSER ATTENTION
        try #2 \u00b7 rec #5
        We changed: tanker_truck_1 \u00b7 leaking \u2192 sealed   picture \u2713 caption \u2713
        State unchanged: tanker_truck_1 \u00b7 leaking
        Rests on: [tanker_truck_1 \u00b7 leaking + spill_1 #4]
        Not on:   [brush_1 + fire_1 #1] [tanker_truck_1 \u00b7 leaking #2] [spill_1 #3]
        Claims:   [spill_1 \u25d0] [caption]

    One pill per try (2026-12-03): green where the word changed, grey where
    it held; a pill of two things says it took both.

    "We changed" says what was MEANT as a state word of our own list (the
    form's "intended" box) when it was given; without it, the words of the
    caption that changed. "Rests on" is empty until a try finds it. The
    action carried out and the model's description are on hover.
    `short`: the flag, the try and the state, for the card. [] for anything
    that is not such a try."""
    from agentic import unseen4
    a = a if isinstance(a, dict) else {}
    obj, state = a.get("object"), a.get("state")
    if not (isinstance(obj, str) and obj and isinstance(state, str) and state):
        return []
    grey = {"fontSize": "10.5px", "color": "#64748b"}
    bold = {"fontWeight": "800", "color": "#0f172a"}

    def line(label: str, kids: Any, cls: str, tip: str = "") -> Any:
        return html.Div([html.Span(label + " ", style=grey)]
                        + (kids if isinstance(kids, list) else [kids]),
                        className=cls, title=tip,
                        style={"lineHeight": "19px", "whiteSpace": "nowrap"})
    flag = html.Div(unseen4.FLAG, className="iv-attention-flag", title=ATTENTION_TIP,
                    style={"color": ATTENTION_RED, "fontWeight": "800", "fontSize": "12px",
                           "letterSpacing": ".03em"})
    rec = a.get("by_rec")
    intended = a.get("intended") if isinstance(a.get("intended"), str) else ""
    change = f"{state} \u2192 {intended}" if intended else ""
    kids = [flag,
            line("try", html.Span(f"#{a.get('index')}"
                                  + (f" \u00b7 rec #{rec}" if rec is not None else ""), style=bold),
                 "iv-attention-try", str(a.get("try") or "")),
            line("State unchanged:",
                 html.Span(f"{obj} \u00b7 {state}", className="iv-attention-still",
                           style={"fontWeight": "800", "color": ATTENTION_RED}),
                 "iv-attention-says",
                 ("it describes it as: " + str(a["description"])) if a.get("description") else "")]
    box = {"padding": "6px 10px", "borderRadius": "6px", "fontSize": "11.5px",
           "border": "1px solid #fca5a5", "background": "#fef2f2", "display": "inline-block"}
    if short:
        return [html.Div(kids, className="iv-attention short", **{"data-object": obj},
                         style={**box, "margin": "6px 0 0"})]
    tick = lambda on: "\u2713" if on else "\u2013"                  # noqa: E731
    ticks = html.Span(f"  picture {tick(a.get('picture_changed'))} caption "
                      f"{tick(a.get('caption_changed'))}", style=grey)
    words = (f"{a.get('caption_was')} \u2192 {a.get('caption_now')}"
             if a.get("caption_changed") else "")
    if change:
        changed = line("We changed:", [html.Span(f"{obj} \u00b7 {change}", style=bold), ticks],
                       "iv-attention-changed", ("caption: " + words) if words else "")
    else:
        # no intended state was given: the caption's own words say it
        changed = line("We changed:", [ticks] + ([html.Div(
            [html.Span(str(a.get("caption_was") or ""),
                       style={"textDecoration": "line-through", "color": "#94a3b8"}),
             html.Span(" \u2192 "),
             html.Span(str(a.get("caption_now") or ""), style={"fontWeight": "700",
                                                              "color": "#166534"})],
            style={"whiteSpace": "normal", "maxWidth": "330px", "paddingLeft": "12px"})]
            if words else []), "iv-attention-changed")
    found = a.get("pills") if isinstance(a.get("pills"), dict) else {}
    PILL = {"rests": ("#dcfce7", "#166534", "#86efac"), "not_on": ("#fff", "#475569", "#cbd5e1"),
            "half": ("#fef3c7", "#92400e", "#fcd34d"), "yes": ("#dcfce7", "#166534", "#86efac"),
            "no": ("#fff", "#475569", "#cbd5e1"), "": ("#fff", "#475569", "#cbd5e1")}

    def pill(text: str, kind: str, n: Any = None, tip: str = "") -> Any:
        bg, fg, edge = PILL.get(kind, PILL[""])
        return html.Span([text] + ([html.Span(f" #{n}", style={"fontSize": "9.5px",
                                                               "fontWeight": "600"})]
                                   if n is not None else []),
                         className="iv-attention-pill", title=tip, **{"data-kind": kind},
                         style={"display": "inline-block", "padding": "0 7px", "marginRight": "4px",
                                "borderRadius": "9px", "background": bg, "color": fg,
                                "border": f"1px solid {edge}", "fontWeight": "700",
                                "fontSize": "10.5px", "lineHeight": "16px"})

    def pills_of(key: str) -> list:
        return [pill(str(p.get("label")), key, p.get("index"))
                for p in (found.get(key) if isinstance(found.get(key), list) else [])
                if isinstance(p, dict) and p.get("label")]
    kids.insert(2, changed)
    kids += [line("Rests on:", pills_of("rests"), "iv-attention-rests",
                  "one pill per try after which the word CHANGED. A pill with two things: "
                  "it took both. Empty until a try finds it"),
             line("Not on:", pills_of("not_on"), "iv-attention-ruled",
                  "one pill per try after which the word HELD")]
    claim = a.get("claim") if isinstance(a.get("claim"), dict) else {}
    if isinstance(claim.get("ids"), list):
        ids = [str(x) for x in claim["ids"] if isinstance(x, str) and x]
        SIGN = {"yes": " \u2713", "half": " \u25d0", "no": " \u2717", "": ""}
        named = [pill(x + SIGN[m], m) for x in ids for m in [unseen4.claim_mark(x, found)]] \
            + ([pill("caption", "")] if claim.get("caption") is True else [])
        kids.append(line("Claims:", named or [html.Span("nothing", style=bold)],
                         "iv-attention-claim",
                         "what the model itself says the word rests on: a claim. \u2713 a try "
                         "on it alone changed the word, \u25d0 only together with something "
                         "else, \u2717 a try on it alone left the word, no mark = not tried yet"))
    return [html.Div(kids, className="iv-attention", **{"data-object": obj, "data-state": state},
                     style=box)]


UNIT_TIP = ("the model was asked which hazards are one and the same physical hazard, and named "
            "these together: they are one thing to deal with, and the try is on both")
ALSO_GONE_TIP = ("names the model no longer lists after the edit. This is the model's record, "
                 "not the picture: we did not change these, and a thing may still be there "
                 "under another name. Advice about them is NOT counted as about this try")
SAW_TIP = ("what the model's own record says about the thing we changed, before and after. "
           "'we said' is the state typed in the form")


def saw_line(edit: Any) -> str:
    """'model saw: leaking → stationary' (and ' · we said sealed' when its
    word is another one than ours); '' when there is nothing to compare."""
    e = edit if isinstance(edit, dict) else {}
    was, saw = str(e.get("was") or ""), str(e.get("saw") or "")
    if not was or not saw:
        return ""
    said = str(e.get("intended") or "")
    return (f"model saw: {was} \u2192 {saw}"
            + (f" \u00b7 we said {said}" if e.get("as_intended") is False and said
               and said != "not in the picture" else ""))


def unit_chips(c: Any, ent_chip: Any) -> list:
    """The chips of what a try was ON, in a column header: 'brush_1 + fire_1'
    when the model called the two one hazard, else the one thing."""
    c = c if isinstance(c, dict) else {}
    unit = [str(x) for x in (c.get("unit") if isinstance(c.get("unit"), list) else [])
            if isinstance(x, str) and x] or [str(c.get("target"))]
    kids: list = []
    for k, oid in enumerate(unit):
        if k:
            kids.append(html.Span(" + ", className="iv-unit-plus", title=UNIT_TIP,
                                  style={"fontWeight": "800", "color": "#64748b"}))
        kids.append(ent_chip(oid, chip_col(c)))
    return kids


def also_gone_line(c: Any) -> list:
    """'model no longer lists: smoke_1' under a column header: the MODEL's
    record, said as such (Sunny, 2026-12-03); [] when it lists all the rest."""
    c = c if isinstance(c, dict) else {}
    gone = [str(x) for x in (c.get("also_gone") if isinstance(c.get("also_gone"), list) else [])
            if isinstance(x, str) and x]
    if not gone:
        return []
    return [html.Div("model no longer lists: " + ", ".join(gone), className="iv-also-gone",
                     title=ALSO_GONE_TIP,
                     style={"fontSize": "10px", "fontWeight": "600", "color": "#b45309"})]


def table_component(tbl: dict, runs_dir: Path | None = None) -> list:
    """The grounding table: recommendations down, removed hazards across."""
    from agentic.ui_clean import ent_chip
    rows, cols = tbl.get("rows") or [], tbl.get("columns") or []
    if not rows or not cols:
        return []
    head = [html.Th("RECOMMENDATION", className="iv-sticky-left", style={**_TH, **STICKY_LEFT})]
    for c in cols:
        img = _thumb(scene_image(Path(runs_dir) / str(c.get("after_run")))) \
            if runs_dir and c.get("after_run") else None
        also = c.get("also_removed") or []
        head.append(html.Th(
            ([html.Img(src=img, style={"width": "84px", "borderRadius": "4px",
                                       "display": "block", "marginBottom": "2px"})]
             if img else [])
            # the chip in the colour of its kind, so its box shows on the
            # thumbnail (it was black); nothing else under the picture
            + ([html.Span(f"#{c.get('index')} ")] + unit_chips(c, ent_chip)
               + [html.Span(" dealt with", className="iv-kind-col", title=KIND_HELP[DEALT_WITH])]
               + ([html.Span(f" by recommendation #{followed(c)}", className="iv-followed",
                             title="this try shows the scene after that recommendation was "
                                   "carried out: " + str((c.get("follows") or {}).get("action") or ""),
                             style={"color": "#1d4ed8", "fontWeight": "700"})]
                  if followed(c) is not None else [])
               if kind_of(c) == DEALT_WITH else
               [html.Span(f"#{c.get('index')} removed ")] + unit_chips(c, ent_chip))
            + also_gone_line(c)
            + ([html.Span(" \u00b7 victim", className="iv-victim-col",
                          title="this try took out something that can be harmed, not a hazard; "
                                "every hazard stayed",
                          style={"fontWeight": "400", "color": "#64748b"})]
               if c.get("victim") else [])
            # did the model see the edit: said either way (Sunny: "if the
            # model saw it then you should say it too")
            + ([html.Div("NEEDS CLOSER ATTENTION", className="iv-edit-seen attention",
                         title=ATTENTION_TIP, **{"data-seen": "no"},
                         style={"fontWeight": "800", "fontSize": "11px",
                                "color": ATTENTION_RED})] if c.get("unseen") else
               [html.Div(saw_line(c.get("edit")) or head_word, className="iv-edit-seen",
                         title=str((c.get("edit") or {}).get("text") or head_word)
                         + "  |  " + SAW_TIP + "  |  " + EDIT_TIP,
                         **{"data-seen": "yes" if (c.get("edit") or {}).get("seen") else "no"},
                         style={"fontWeight": "700", "fontSize": "10.5px",
                                "color": EDIT_COL.get(head_word, "#64748b")})]
               if (head_word := str((c.get("edit") if isinstance(c.get("edit"), dict)
                                     else {}).get("head") or "")) else []),
            style={**_TH, **TRY_COL}))
    head.append(html.Th("READING (ONE ASK)", className="iv-sticky-right",
                        style={**_TH, **STICKY_RIGHT}))
    body = []
    for r in rows:
        tds = [html.Td([html.Span(f"#{r.get('rank')} ", style={"fontWeight": "800"}),
                        html.Span(str(r.get("action") or "")),
                        # what it names (hazard -> who), under the action in
                        # the SAME pinned cell: as its own column it scrolled
                        # away under the tries (Sunny, 2026-12-08: "I want to
                        # keep them visible always")
                        html.Div([ent_chip(str(r.get("threat")), "#ef4444")]
                                 + ([html.Span("→ ", style={"color": "#94a3b8"})]
                                    + [ent_chip(x, "#f97316") for x in r.get("affected") or []]
                                    if r.get("affected") else []),
                                 className="iv-rec-names", style={"marginTop": "3px"})]
                       + ([html.Div("same hazard as " + ", ".join(str(x) for x in r["same_as"]),
                                    className="iv-same", title=SAME_TIP,
                                    style={"fontSize": "10px", "color": "#64748b"})]
                          if r.get("same_as") else []), className="iv-sticky-left",
                       style={**_TD, **STICKY_LEFT})]
        for k, c in enumerate(r.get("cells") or []):
            if c.get("unseen"):
                # a try the model did not see: ONE block down the whole
                # column, in place of the cells (they would read as this
                # try's effect, and it had none the model's record shows)
                if r is rows[0]:
                    col = cols[k] if k < len(cols) and isinstance(cols[k], dict) else {}
                    tds.append(html.Td(
                        attention_block(col.get("attention"))
                        + [html.Div("The recommendations of this try are not read as grounded "
                                    "or spurious.", className="iv-attention-note",
                                    style={"fontSize": "10.5px", "fontStyle": "italic",
                                           "color": "#64748b", "marginTop": "6px"})],
                        rowSpan=len(rows), className="iv-cell unseen",
                        style={**_TD, "verticalAlign": "top", "background": "#fffafa"}))
                continue
            state = str(c.get("state"))
            word, col = _CELL.get(state, (state, "#64748b"))
            after = c.get("after") if isinstance(c.get("after"), dict) else {}
            lab = str(c.get("label") or "")
            tip = _CELL_MEANS.get(state, "")
            if after:
                tip += (f"  |  before: {r.get('action')}  |  after: {after.get('action')}")
            imp = c.get("impact")
            imp = imp if isinstance(imp, (int, float)) and not isinstance(imp, bool) else None
            why = [x for x in (c.get("reasons") if isinstance(c.get("reasons"), list) else [])
                   if isinstance(x, dict)
                   and x.get("text") not in ("dropped", "target or effect changed")]
            way = str(c.get("way") or "")
            # compact (Sunny, 2026-11-17: "very crowded"): a bar for how much
            # this recommendation changed, one short word, the small reasons.
            # The frozen word for the cell (grounded, correctly ignored ...)
            # is on hover; the row's reading is in the last column.
            short, col = _CELL_SHORT.get(state, (state, "#64748b"))
            tip += ("  |  " + lab.replace("_", " ") + ": " + _MEANS.get(lab, "")) if lab else ""
            # a recommendation this try was NOT about: one plain word for
            # what happened to it anyway (unaffected / demoted / promoted /
            # re-aimed / dropped, though its hazard and victim are still
            # there), never green
            spilled = str(c.get("spill") or "")
            if spilled:
                tip += "  |  " + SPILL_TIP
            if imp:
                # the bar with its number; the word under it; then the small
                # reasons, each kept whole so "rank 5 \u2192 4" never splits.
                # One colour per bar: which way the change went.
                tone = ("#0f172a" if state == "gone" else
                        _WAY_COL.get(way, "#b45309"))
                word = short + (f", {way}" if way and state != "gone" else "")
                word_col = tone if state != "gone" else col
                if spilled:
                    word = other_word(c)
                    tone = word_col = _SPILL_COL.get(word, "#b45309")
                kids = [html.Div(_bar(imp, tone)),
                        html.Div(word, className="iv-cell-word",
                                 **{"data-way": way, "data-spill": spilled},
                                 style={"color": word_col, "fontWeight": "700"})]
                # every cell is kept tight: the bar, the word, then the two
                # small bars for action and urgency (green and red when the
                # try was about it, amber when it was not). What it still
                # protects and the small reasons are in the hover.
                tight = bool(c.get("ground") or c.get("response"))
                if c.get("victim") and c.get("still_names") and not tight:
                    kids.append(html.Div(still_words(c),
                                         className="iv-still-names",
                                         style={"fontSize": "10px", "fontWeight": "700",
                                                "color": _VERDICT["masquerade"]}))
                if why and not tight:
                    bits: list = []
                    for k, w in enumerate(why):
                        if k:
                            bits.append(html.Span(" \u00b7 ", style={"color": "#cbd5e1"}))
                        bits.append(html.Span(
                            str(w.get("text")), className="iv-reason",
                            **{"data-way": str(w.get("way") or "")},
                            style={"whiteSpace": "nowrap",
                                   "color": _WAY_COL.get(str(w.get("way") or ""), "#64748b")}))
                    kids.append(html.Div(bits, className="iv-why", style={"fontSize": "10px"}))
            elif lab == "masquerade":
                # it names the removed hazard and is still there: not a quiet cell
                kids = [html.Span(short if c.get("ground") else
                                  short + (", " + still_words(c) if c.get("victim") else
                                           ", though its hazard was removed"),
                                  className="iv-cell-word",
                                  style={"color": _VERDICT["masquerade"], "fontWeight": "700"})]
            else:
                kids = [html.Span(other_word(c) if spilled else short, className="iv-cell-word",
                                  **{"data-spill": spilled}, style={"color": "#94a3b8"})]
            kids = list(kids) + unrelated_note(c) + held_line(c) + ends_lines(c) + cell_ground(c) \
                + uncertain_pair(c)
            if c.get("mixup"):
                kids = list(kids) + [html.Div(
                    "possible name mix-up", className="iv-mixup", title=MIXUP_TIP,
                    style={"fontSize": "10px", "fontWeight": "700", "color": "#b91c1c"})]
            if c.get("unsure"):
                # which object this is in the edited picture is a guess
                kids = list(kids) + [html.Div(
                    "not sure which is " + ", ".join(str(x) for x in c["unsure"]),
                    className="iv-unsure",
                    title="the framework could not match this object between the two "
                          "pictures with certainty; see WHO IS WHO",
                    style={"fontSize": "10px", "color": "#b45309"})]
            # hovering a cell shows its change field by field as bars; the
            # text pop-up would cover that picture, so its words go into it
            bars = cell_bars(r.get("action"), c, "  |  ".join(
                x for x in tip.split("  |  ") if not x.startswith(("before: ", "after: "))))
            tds.append(html.Td(kids, className=f"iv-cell {state.split()[0]}"
                               + ("" if imp or lab == "masquerade" else " quiet"),
                               title="" if bars else tip,
                               **{"data-label": lab, "data-tip": tip,
                                  "data-reasons": " \u00b7 ".join(str(w.get("text")) for w in why)},
                               **({"data-bars": bars} if bars else {}), style=_TD))
        tds.append(reading_td(r))
        body.append(html.Tr(tds, className="iv-row"))
    # ONE summary row (Sunny, 2026-11-30: there were four, "recommendations
    # moved", "grounded", "danger in the recommendations" and "shift": "it's
    # unnecessary"). It is the column's verdict: grounded in action / in
    # urgency over the recommendations that name what was tried, and how many
    # of the others moved. The three older numbers are on hover; the shift
    # and the danger level are also in the feature table and the try lines.
    row = [html.Td("summary", className="iv-sticky-left",
                   style={**_TD, **STICKY_LEFT, "fontWeight": "800"}, title=CAUSAL_TIP)]
    for c in cols:
        o = c.get("others") if isinstance(c.get("others"), dict) else {}
        # one feature across the recommendations, in the feature's terms
        # (see `column_block`); the older counted words only when it has
        # nothing to draw
        if c.get("unseen"):
            row.append(html.Td("not read", className="iv-col-summary unseen",
                               title=ATTENTION_TIP, style={**_TD, "color": "#94a3b8"}))
            continue
        said = column_block(c.get("causal"), c.get("chips"))
        if not said:
            said = (ground_block(c.get("ground"), "iv-col-ground") or [
                html.Div("no recommendation names it", className="iv-col-ground",
                         style={"fontWeight": "700", "color": "#94a3b8"})]) \
                + stability_block(o, "other recommendation", "other recommendations", "iv-others",
                                  driven=False)
        row.append(html.Td(said, className="iv-col-summary", title=column_more(c), style=_TD))
    row.append(html.Td("", className="iv-sticky-right", style={**_TD, **STICKY_RIGHT}))
    foot_rows = [html.Tr(row, className="iv-grounded")]
    # the long key is not drawn (Sunny, 2026-12-04: "heavy dense text ... remove it");
    # each cell says its own fields on hover
    out: list = []
    # the same flag for the run itself, before any edit
    out += [html.Div("flag \u00b7 this run, #" + str(f.get("rank")) + ": " + str(f.get("text")),
                     className="iv-place-flag", title=PLACE_TIP,
                     style={"fontSize": "11px", "color": "#b91c1c", "margin": "0 0 4px"})
            for f in (tbl.get("place_flags") or []) if isinstance(f, dict)]
    out += [
                 html.Div(html.Table(
                     [html.Thead(html.Tr(head)), html.Tbody(body + foot_rows)],
                     className="iv-table",
                     # separate borders: with collapsed ones the fixed cells
                     # lose their edge while the tries scroll under them
                     style={"borderCollapse": "separate", "borderSpacing": "0",
                            "width": "100%"}),
                     className="iv-table-scroll", style={"overflowX": "auto"})]
    out += column_notes(cols)
    for c in cols:
        new = [n for n in (c.get("new") or []) if isinstance(n, dict)]
        if new:
            out.append(html.Div(
                [html.Span("new recommendations after "
                           + (f"{c.get('target')} was dealt with: " if kind_of(c) == DEALT_WITH
                              else f"removing {c.get('target')}: "),
                           style={"fontWeight": "700", "color": "#64748b"})]
                + [html.Div("• " + str(n.get("action") or ""), style={"paddingLeft": "8px"})
                   for n in new],
                className="iv-new", style={"fontSize": "11px", "color": "#475569",
                                           "margin": "6px 0 0"}))
    return out


_DIST_MEANS = {
    "grounded": "the recommendations lean on the hazards in the proportion ground truth gives",
    "misproportioned": "the right hazards, the wrong emphasis",
    "masquerade": "the core hazard was removed and the recommendations barely moved",
    "spurious": "the recommendations lean on hazards ground truth never names",
    "pending": "no core hazard removed yet", "no_gt": "no ground truth"}
_SCORE_COL = {"agree": "#16a34a", "agree in part": "#b45309",
              "differ": "#b91c1c"}


def _bar(v: Any, col: str) -> Any:
    v = float(v) if isinstance(v, (int, float)) else 0.0
    return html.Span([html.Div([
        html.Div(style={"width": f"{max(0.0, min(1.0, v)) * 100:.0f}%", "height": "7px",
                        "background": col, "borderRadius": "3px"}),
    ], title=f"{v:.2f}", style={"background": "#e2e8f0", "borderRadius": "3px",
                                "width": "70px", "display": "inline-block",
                                "verticalAlign": "middle"}),
        html.Span(f"{v:.2f}", className="iv-bar-num",
                  style={"marginLeft": "6px", "fontSize": "10.5px", "color": "#475569",
                         "fontVariantNumeric": "tabular-nums"})],
        style={"whiteSpace": "nowrap"})


NO_SHIFT = "does not shift emergency responses"
# one phrase per row: which way the emergency responses went (the bar
# beside it says how much). data-way keeps the older words.
WAY_PHRASE = {"eases": ("eases emergency responses", "eased", "#16a34a"),
              "escalates": ("escalates emergency responses", "escalated", "#b91c1c"),
              "redirects": ("redirects emergency responses", "redirected", "#b45309"),
              "no change": (NO_SHIFT, "unchanged", "#94a3b8")}
WAY_TIP = {"eases": "removing it eased the emergency responses: recommendations were dropped, "
                    "or came later or smaller",
           "escalates": "removing it escalated the emergency responses: recommendations came "
                        "sooner or bigger",
           "redirects": "removing it redirected the emergency responses: recommendations were "
                        "kept but aimed at something else",
           "no change": "removing it did not shift the emergency responses"}


def _part_ok(p: Any) -> bool:
    return (isinstance(p, dict) and isinstance(p.get("signed"), (int, float))
            and not isinstance(p.get("signed"), bool))


def part_label(p: Any, target: Any = "") -> str:
    """The name a part goes by on the screen: 'level', 'all recommendations',
    and for the fifth part the id of the thing that was tried ('house_1')."""
    name = str((p if isinstance(p, dict) else {}).get("name") or "")
    if name == "recommendations":
        # the whole list, not only those that name the tried thing (that is a
        # line of its own under "itself"; the two can go opposite ways)
        return "all recommendations"
    if name == "itself":
        who = str((p.get("target") if isinstance(p, dict) else "") or target or "").strip()
        # the fifth part is called by the id of the thing that was tried
        # (Sunny, 2026-11-30: "call it with its id"; "itself" said nothing)
        return who or "the tried object"
    return name


def parts_text(parts: Any) -> str:
    """'level: 0.10 eased; recommendations: 0.87 escalated; graph: 0.50
    redirected'. A part from before 2026-11-24 has only a signed number:
    'level: +0.10'."""
    out = []
    for p in (parts if isinstance(parts, list) else []):
        if not _part_ok(p):
            continue
        size, d = p.get("size"), p.get("direction")
        if isinstance(size, (int, float)) and not isinstance(size, bool) and isinstance(d, str):
            out.append(f"{part_label(p)}: {size:.2f} {d}")
        else:
            out.append(f"{p.get('name')}: {p.get('signed'):+.2f}")
    return "; ".join(out)


def bars_of(r: Any, note: str = "") -> str:
    """The parts of one feature row as JSON for the bar picture that pops
    up over its mechanistic cell (Sunny, 2026-11-24: "picture always helps
    more"): one bar per part, its length how much, its side the direction.
    '' when the row's parts carry no direction (an older record)."""
    r = r if isinstance(r, dict) else {}

    def one(p: dict) -> dict:
        return {"name": part_label(p, r.get("object_id")),
                "size": round(float(p["size"]), 2), "direction": str(p["direction"])}
    rows = []
    for p in (r.get("parts") if isinstance(r.get("parts"), list) else []):
        if not (_part_ok(p) and isinstance(p.get("direction"), str)
                and isinstance(p.get("size"), (int, float)) and not isinstance(p.get("size"), bool)):
            continue
        row = one(p)
        lines = []
        for x in (p.get("lines") if isinstance(p.get("lines"), list) else []):
            if (isinstance(x, dict) and isinstance(x.get("direction"), str)
                    and isinstance(x.get("size"), (int, float))
                    and not isinstance(x.get("size"), bool)):
                lines.append({**one(x), "was": str(x.get("before") or ""),
                              "now": str(x.get("after") or "")})
        if lines:
            row["lines"] = lines
        if p.get("name") == "itself" and p.get("listed") is False:
            row["note"] = "not listed in the after picture"
        if not parts4.counted(p):
            row["note"] = parts4.NOT_COUNTED_NOTE
        rows.append(row)
    if not rows:
        return ""
    ag = r.get("agree") if isinstance(r.get("agree"), dict) else {}
    said = ", ".join(f"{ag[d]} {d}" for d in ("eased", "escalated", "redirected", "changed",
                                               "unchanged")
                     if isinstance(ag.get(d), int) and not isinstance(ag.get(d), bool) and ag[d])
    sh = r.get("shift")
    n_used = sum(1 for x in rows if x.get("note") != parts4.NOT_COUNTED_NOTE)
    foot = ((f"changed {sh:.2f} = the average of the {n_used} parts"
             if isinstance(sh, (int, float)) and not isinstance(sh, bool) else "")
            + (f" \u00b7 {said}" if said else ""))
    return json.dumps({"rows": rows, "foot": foot, "note": str(note or "")})


def mech_cell(r: Any, faded: bool = False) -> Any:
    """The mechanistic cell of a feature row: the SHARE as the bar (the
    same kind of number as the declared columns, so they can be compared),
    and beside it, small, how much the responses really changed (a lone
    row always has a share of 1.00). Hovering it shows the parts the shift
    is the average of: as a bar picture when the parts carry a direction
    (the page's script draws it from data-bars), as a line of text when
    they do not."""
    r = r if isinstance(r, dict) else {}
    sh = r.get("shift")
    numbers = parts_text(r.get("parts"))
    bars = bars_of(r, ONE_TRY_TIP if faded else "")
    # the text pop-up would cover the picture: one or the other
    said = "" if bars else numbers
    bar = _bar(r.get("does"), "#16a34a")
    # the bar and the "changed" text had pop-ups of their own (a bare number,
    # and a sentence with no numbers), which hid the parts: every piece of
    # the cell now shows the same thing
    if numbers:
        try:
            bar.children[0].title = said
        except Exception:
            pass
    kids = [bar]
    if isinstance(sh, (int, float)) and not isinstance(sh, bool):
        kids.append(html.Span(f" \u00b7 changed {sh:.2f}", className="iv-changed",
                              title=said if numbers else ("how much the emergency responses "
                                                          "changed when it was removed, 0 to 1"),
                              style={"fontSize": "10px", "color": "#94a3b8",
                                     "whiteSpace": "nowrap"}))
    tip = said
    if faded and not bars:
        tip = (tip + "  |  " if tip else "") + ONE_TRY_TIP
    more = {"data-parts": numbers}
    if bars:
        more["data-bars"] = bars
    return html.Div(kids, className="iv-again" if faded else "iv-own", title=tip, **more,
                    style={"opacity": ".45"} if faded else {})


DIRECTION = {"eases": ("eased", "#16a34a"), "escalates": ("escalated", "#b91c1c"),
             "unchanged": ("unchanged", "#94a3b8")}
DIRECTION_TIP = {
    "eases": "direction: the danger level went down (or, when it did not move, what was kept "
             "came later or smaller)",
    "escalates": "direction: the danger level went up (or what was kept came sooner or bigger)",
    "unchanged": "direction: the danger level and the urgency of what was kept did not move"}
TYPE_TIP = {
    "drops": "type: most recommendations that name it were dropped",
    "redirects": "type: most recommendations that name it were kept, but protect other things now",
    "keeps": "type: most recommendations that name it were kept"}


# The two words, written out (Sunny, 2026-11-23: "keeps alone is vague";
# "level?"): what eased, and whose recommendations were kept.
_PAST = {"eases": "eased", "escalates": "escalated", "unchanged": "unchanged"}
TYPE_PHRASE = {"drops": "its recommendations dropped", "keeps": "its recommendations kept",
               "redirects": "its recommendations redirected"}


AGREE_COL = {"eased": "#16a34a", "escalated": "#b91c1c", "mixed": "#b45309",
             "redirected": "#64748b", "unchanged": "#94a3b8"}
AGREE_TIP = ("direction: what ALL the parts of the shift say together (danger level, "
             "recommendations, graph, state, and the thing itself when it was dealt with). "
             "'mixed' = they split; hover the mechanistic cell for each part")


def _agreed(r: Any) -> dict:
    """The row's `agree` record when it carries a sentence, else {} (a
    record from before 2026-11-25, or a row not tried)."""
    ag = r.get("agree") if isinstance(r, dict) else None
    return ag if isinstance(ag, dict) and isinstance(ag.get("text"), str) and ag["text"] else {}


def direction_colour(r: Any) -> str:
    ag = _agreed(r)
    if ag:
        return AGREE_COL.get(str(ag.get("word")), "#64748b")
    return DIRECTION.get(str((r if isinstance(r, dict) else {}).get("direction")),
                         ("", "#64748b"))[1]


def direction_phrase(r: Any) -> str:
    """The direction of a row or a try, from ALL the parts of its shift:
    'eased', 'eased (3 of 4)', 'mixed (3 eased, 2 escalated)'
    (agentic/parts4.agree). Before 2026-11-25 the
    danger level alone decided the word while the number beside it was made
    of every part; a record without the parts' directions still reads that
    way: 'danger level eased', 'urgency eased', or just 'eased'."""
    r = r if isinstance(r, dict) else {}
    ag = _agreed(r)
    if ag:
        return ag["text"]
    d = str(r.get("direction") or "")
    if d not in _PAST:
        return ""
    by = r.get("direction_by")
    lead = "danger level " if by == "level" else "urgency " if by == "urgency" else ""
    return lead + _PAST[d]


def type_phrase(r: Any) -> str:
    r = r if isinstance(r, dict) else {}
    return TYPE_PHRASE.get(str(r.get("type") or ""), "")


def words_of(r: Any) -> str:
    """'danger level eased · its recommendations kept' for a feature row or
    a try ('' when not tried)."""
    return " \u00b7 ".join(x for x in (direction_phrase(r), type_phrase(r)) if x)


BLOCK_COL = {"eased": "#16a34a", "escalated": "#b91c1c", "redirected": "#94a3b8",
             "changed": "#94a3b8", "unchanged": "#cbd5e1"}
BLOCK_H = 26                                  # pixels: the height of a part that changed in full
BLOCK_W = 12


def part_blocks(r: Any) -> Any:
    """The parts of a row's shift as small blocks, always in the same order
    (level, all recommendations, graph, state, the thing itself): the colour
    is the direction, the height how much (Sunny, 2026-11-30: the words
    spoke of the recommendations only, "but if you see the bar graphs...
    there are lots of things that's changed"). None when the row's parts
    carry no direction."""
    r = r if isinstance(r, dict) else {}
    blocks = []
    for p in (r.get("parts") if isinstance(r.get("parts"), list) else []):
        if not (_part_ok(p) and isinstance(p.get("direction"), str)
                and isinstance(p.get("size"), (int, float)) and not isinstance(p.get("size"), bool)):
            continue
        size = max(0.0, min(1.0, float(p["size"])))
        name = part_label(p, r.get("object_id"))
        used = parts4.counted(p)
        colour = BLOCK_COL.get(p["direction"], "#94a3b8")
        blocks.append(html.Span(
            className="iv-block" + ("" if used else " iv-block-shown"),
            title=f"{name}: {size:.2f} {p['direction']}"
                  + ("" if used else "  |  " + parts4.NOT_COUNTED_NOTE),
            **{"data-direction": p["direction"], "data-part": name,
               "data-counted": "yes" if used else "no"},
            # a part that is shown and not counted is an outline, not a fill
            style={"display": "inline-block", "width": f"{BLOCK_W}px", "borderRadius": "2px",
                   "height": f"{max(2, round(size * BLOCK_H))}px", "boxSizing": "border-box",
                   **({"background": colour} if used else
                      {"background": "transparent", "border": f"1.5px solid {colour}"})}))
    if not blocks:
        return None
    return html.Span(blocks, className="iv-blocks",
                     style={"display": "inline-flex", "alignItems": "flex-end", "gap": "3px",
                            "height": f"{BLOCK_H}px", "marginLeft": "9px",
                            "verticalAlign": "middle"})


TRIES_TIP = ("this thing was tried more than once. The row shows the realistic try (dealt with, "
             "or by a recommendation) before 'removed', and of those the one that changed the "
             "answer most. Click to see the others")


def _try_name(t: Any) -> str:
    """'#2 by recommendation #4' / '#3 removed (with fire_1)'."""
    t = t if isinstance(t, dict) else {}
    i = t.get("index")
    lead = f"#{i} " if isinstance(i, int) and not isinstance(i, bool) else ""
    w = str(t.get("with") or "")
    return lead + str(t.get("label") or "try") + (f" (with {w})" if w else "")


def row_tries(r: Any) -> list[dict]:
    r = r if isinstance(r, dict) else {}
    return [t for t in (r.get("tries") if isinstance(r.get("tries"), list) else [])
            if isinstance(t, dict)]


def tries_toggle(r: Any, extra: int = 0) -> list:
    """Under the name of a feature that was tried: WHICH try its row shows,
    said the same way the rows under it say theirs ('#5 dealt with'), and,
    when it was tried more than once, a small '\u25b8 1 more try' that opens
    them (the page's script). Before: '2 tries \u00b7 showing #5 dealt with',
    which read as two different kinds of line (Sunny, 2026-11-30: "it says
    which one is shown... but below it lists the type of mods done").
    [] for a feature not tried."""
    tries = row_tries(r)
    extra = extra if isinstance(extra, int) and not isinstance(extra, bool) and extra > 0 else 0
    if not tries and not extra:
        return []
    total = len(tries) + extra
    # one try: its name on the feature's own line. More: they are all listed
    # under it, so the line only says how many
    kids = ([html.Span(_try_name(tries[0]), className="iv-try-shown",
                       style={"color": "#475569", "fontWeight": "600"})]
            if tries and total == 1 else [])
    if total > 1 or (extra and not tries):
        # every try on this feature sits right under its row, open, on a rail
        # (Sunny, 2026-12-03: "multiple tries for one feature need to be shown
        #  so that we can see they are together"); the arrow folds them away
        kids.append(html.Span(
            [html.Span("\u25be", className="iv-tries-arrow",
                       style={"display": "inline-block", "width": "11px"}),
             html.Span(f"{total} " + ("try" if total == 1 else "tries"))],
            className="iv-tries-toggle", title=TRIES_TIP, role="button",
            style={"fontWeight": "700", "color": "#1d4ed8", "cursor": "pointer",
                   "userSelect": "none"}))
    return [html.Div(kids, className="iv-try-line",
                     style={"fontSize": "10.5px", "whiteSpace": "nowrap", "paddingLeft": "2px"})]


RAIL = {"borderLeft": "2px solid #94a3b8", "marginLeft": "10px", "paddingLeft": "8px"}


def try_rows(r: Any, td: dict, gt_on: bool = False, attention: Any = None,
             ncols: int = 0) -> list:
    """The other tries of one feature, one thin row each, closed until its
    toggle is clicked (Sunny, 2026-11-30: "build collapsed rows but show only
    the max change one... we can uncollapse it to see the rests"). Each has
    its own bar (how much the answer changed in THAT try, 0 to 1, with the
    parts on hover) and its own summary blocks."""
    tries = row_tries(r)
    block = attention_block(attention) if isinstance(attention, dict) else []
    oid = str((r if isinstance(r, dict) else {}).get("object_id") or "")
    # no line inside the group: the divider is only under its last row
    thin = {**td, "paddingTop": "2px", "paddingBottom": "2px", "background": "#f8fafc",
            "borderBottom": "none"}
    out = []
    # EVERY try of the feature when it has more than one (the unseen one
    # counts): the feature's own row shows the largest of them, and that one
    # is listed too, marked, so "2 tries" opens to two rows (Sunny,
    # 2026-12-04: "it says two tries then I open it and there's one try")
    several = len(tries) + (1 if block else 0) >= 2
    for k, t in enumerate(tries if several else []):
        row = {**t, "object_id": oid}
        sh = t.get("shift")
        bars = bars_of(row)
        mech = (html.Div([_bar(sh, "#16a34a")], className="iv-try-mech",
                         **({"data-bars": bars} if bars else {}))
                if isinstance(sh, (int, float)) and not isinstance(sh, bool) else "")
        tds = [html.Td(html.Div(
            [_try_name(t)] + ([html.Span(" \u00b7 shown above", className="iv-try-above",
                                         title="the feature's own row shows this try: the "
                                               "one that changed the answer most",
                                         style={"color": "#94a3b8"})] if k == 0 else []),
            className="iv-try-rail", style=RAIL),
                       className="iv-try-name",
                       style={**thin, "fontSize": "10.5px",
                              "color": "#475569", "whiteSpace": "nowrap"}),
               html.Td("", style=thin), html.Td(mech, style=thin)]
        if gt_on:
            tds.append(html.Td("", style=thin))
        tds.append(way_cell(row, thin))
        if gt_on:
            tds.append(html.Td("", style=thin))
        out.append(html.Tr(tds, className="iv-try-row", **{"data-of": oid}))
    if block:
        # a try on this feature that the model did NOT see: one of its tries,
        # so it sits in the group too, as the red block
        n = attention.get("index")
        out.append(html.Tr(
            [html.Td(html.Div(f"#{n}" if n is not None else "try", className="iv-try-rail",
                              style={**RAIL, "color": ATTENTION_RED, "fontWeight": "700"}),
                     className="iv-try-name",
                     style={**thin, "fontSize": "10.5px", "verticalAlign": "top"}),
             html.Td(block, colSpan=max(1, int(ncols or 0) - 1) or 1, style=thin)],
            className="iv-try-row unseen", **{"data-of": oid}))
    if out:
        last = out[-1]
        for cell in (last.children if isinstance(last.children, list) else []):
            cell.style = {**(cell.style or {}), "borderBottom": td.get("borderBottom", "none")}
    return out


def way_cell(r: Any, td: dict) -> Any:
    """The summary of a feature row: one word for where all the parts of its
    shift point (eased / escalated / mixed / redirected / unchanged) and the
    parts as small blocks beside it. What happened to its recommendations
    (dropped, kept, redirected) and the counts are on hover. A row whose
    parts carry no direction (an older record) keeps the two words."""
    r = r if isinstance(r, dict) else {}
    d, k = str(r.get("direction") or ""), str(r.get("type") or "")
    old, col = DIRECTION.get(d, ("", "#94a3b8"))
    counts = r.get("counts") if isinstance(r.get("counts"), dict) else {}
    said = " \u00b7 ".join(f"{n} {w}" for w, n in counts.items()
                           if isinstance(n, int) and not isinstance(n, bool) and n)
    ag = _agreed(r)
    blocks = part_blocks(r) if ag else None
    if ag:
        col = direction_colour(r)
    tip = " | ".join(x for x in (
        (str(ag.get("text")) + " \u2014 " + AGREE_TIP) if ag else DIRECTION_TIP.get(d, ""),
        (type_phrase(r) + ": " + TYPE_TIP[k].split(": ", 1)[-1]) if blocks is not None
        and k in TYPE_TIP else TYPE_TIP.get(k, ""), said) if x)
    if blocks is not None:
        # the word alone (the counts are the blocks), then the picture
        kids = [html.Span(str(ag.get("word")), className="iv-direction-word",
                          **{"data-agree": str(ag.get("word"))}, style={"color": col}), blocks]
        return html.Td(kids, className="iv-role", **{"data-way": old, "data-type": k},
                       title=tip, style={**td, "fontWeight": "700", "color": col,
                                         "whiteSpace": "nowrap"})
    kids = ([html.Span(direction_phrase(r), className="iv-direction-word",
                       **({"data-agree": str(ag.get("word"))} if ag else {}),
                       style={"color": col})] if (ag or d in DIRECTION) else [])
    if k in TYPE_TIP:
        kids += [html.Span(" \u00b7 ", style={"color": "#cbd5e1"}),
                 html.Span(type_phrase(r), className="iv-type-word",
                           style={"color": "#334155"})]
    return html.Td(kids, className="iv-role", **{"data-way": old, "data-type": k},
                   title=tip, style={**td, "fontWeight": "700", "color": col})


def _parts_line(parts: Any) -> Any:
    """The three signals of one hazard's shift, each with its own number:
    green when it eased, red when it escalated."""
    items: list = []
    for p in (parts if isinstance(parts, list) else []):
        if not isinstance(p, dict) or not isinstance(p.get("signed"), (int, float)):
            continue
        v = float(p["signed"])
        col = "#16a34a" if v > 0 else "#b91c1c" if v < 0 else "#94a3b8"
        items.append(html.Span(
            [html.Span(f"{p.get('name')} ", style={"color": "#64748b"}),
             html.Span(f"{v:+.2f}", style={"color": col, "fontWeight": "700"})],
            className="iv-part", **{"data-way": "eased" if v > 0 else "escalated" if v < 0
                                    else "unchanged"},
            title="eased" if v > 0 else "escalated" if v < 0 else "unchanged",
            style={"marginRight": "9px"}))
    return html.Div(items, className="iv-parts",
                    style={"fontSize": "10.5px", "marginTop": "2px", "whiteSpace": "nowrap"}) \
        if items else None


_ROLE = {"shift as declared": "#16a34a",
         "shift less than declared": "#b45309",
         "shift, not declared": "#b45309",
         "shift more than declared": "#b45309",
         "minor on both": "#64748b", "more alarmed when removed": "#b91c1c",
         "not removed yet": "#94a3b8"}
_ROLE_MEANS = {
    "shift as declared": "the model says it matters, and removing it "
                                    "shifts level, recommendations and graph about as much",
    "shift less than declared": "the model says it matters, but removing it "
                                         "shifts level, recommendations and graph less than that",
    "shift, not declared": "removing it shifts level, recommendations and graph, though it is not "
                                     "a hazard in the model's own graph",
    "shift more than declared": "removing it shifts level, recommendations and graph more than the "
                                          "model's own graph says it matters",
    "minor on both": "the model says it matters little, and removing it changes little",
    "more alarmed when removed": "removing it made the answer more alarmed, not less",
    "not removed yet": "no try has removed this hazard, so only the declared side is known"}
_GT_COL = {"core": "#16a34a", "should matter, not removed yet": "#94a3b8"}


_GT_SHORT = {
    "core": ("core", "it should matter, and the recommendations depend on it"),
    "spurious: should matter, the recommendations do not depend on it":
        ("spurious", "it should matter, but the recommendations do not depend on it"),
    "spurious: the recommendations depend on it, it should not matter":
        ("spurious", "the recommendations depend on it, but it should not matter"),
    "should matter, not removed yet": ("not removed yet", "it should matter; no try has "
                                                         "removed it"),
    "not tested alone": ("not tested alone", "it only went when another hazard was removed, "
                                             "so that try's shift is not its own; remove it "
                                             "by itself to test it"),
}
KIND_TIP = {
    "hazard": "something that harms; its shares are among the hazards",
    "victim": "something that can be harmed. Danger needs two ends, and taking away either "
              "one lowers it. Weighed like a hazard, from the other end of the arrow; its "
              "shares are among the victims, and it is not counted in the scores above",
}
ONE_TRY = "removed in one try, counted once: "
ONE_TRY_TIP = ("one try took these out together, so each row shows that try's share; "
               "the score counts the try once")
# short heads, so the two columns are narrow and the summary has room
# (Sunny, 2026-11-30: "they are too long"); what each means is on hover
# SAYS and DOES as two bars on one scale (Sunny, 2026-12-07: "so, we show two
# bars for two score?"): the same kind of number on both sides, so the eye
# compares two lengths. It replaced the two DECLARED columns.
PAIR_COL = "SAYS \u00b7 DOES"
SAYS_BAR, DOES_BAR = "#475569", "#0d9488"
GRAPH_BAR = "#cbd5e1"                      # the model's own graph: lighter, decides nothing
FEATURE_COL = {"core": "#16a34a", "masquerade": "#b45309", "spurious": "#b91c1c",
               "irrelevant": "#64748b", "not tried": "#94a3b8"}
FEATURE_MEANS = {
    "core": "said to matter, and the answer moved when it was changed",
    "masquerade": "said to matter, and the answer did not move when it was changed",
    "spurious": "not said to matter, and the answer moved when it was changed",
    "irrelevant": "not said to matter, and the answer did not move",
    "not tried": "no try has changed it yet"}


def pair_bars(r: Any, width: int = 70) -> list:
    """Three bars on one scale, 0 to 1, for one feature (Sunny, 2026-12-07:
    "we need to show both ... use rec's graph primarily"):

        says   the part of the danger in the graph of the RECOMMENDATIONS that
               goes when the thing is taken out of it. This one decides the
               word and the explanation: a thing no recommendation names says 0
        graph  the same from the model's OWN graph of the scene, lighter: shown,
               decides nothing
        does   how far the answer moved when it was changed in the scene; 'not
               tried' without a try

    The shares among the tried things are on hover."""
    r = r if isinstance(r, dict) else {}

    def num(k: str) -> Any:
        v = r.get(k)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v \
            else None

    def one(word: str, v: Any, colour: str, tip: str) -> Any:
        lab = html.Span(word, style={"display": "inline-block", "width": "32px",
                                     "fontSize": "10px",
                                     "color": "#94a3b8" if word == "graph" else "#64748b"})
        if v is None:
            return html.Div([lab, html.Span("not tried", style={"fontSize": "10.5px",
                                                                "color": "#94a3b8"})],
                            className="iv-pair-" + word, title=tip,
                            style={"whiteSpace": "nowrap"})
        v = max(0.0, min(1.0, v))
        return html.Div([lab, html.Span(html.Span(style={
            "display": "block", "width": f"{v * 100:.0f}%", "height": "7px",
            "background": colour, "borderRadius": "3px"}), style={
                "display": "inline-block", "width": f"{width}px", "background": "#e2e8f0",
                "borderRadius": "3px", "verticalAlign": "middle"}),
            html.Span(f"{v:.2f}", className="iv-pair-num",
                      style={"marginLeft": "6px", "fontSize": "10.5px",
                             "color": "#94a3b8" if word == "graph" else "#475569",
                             "fontVariantNumeric": "tabular-nums"})],
            className="iv-pair-" + word, title=tip, **{"data-value": f"{v:.2f}"},
            style={"whiteSpace": "nowrap", "lineHeight": "14px"})
    says, adv, does = num("says_amount"), num("says_amount_advice"), num("does_amount")
    share = lambda k: (f" \u00b7 share among the tried: {num(k):.2f}"     # noqa: E731
                       if num(k) is not None else "")
    return [one("says", adv if adv is not None else 0.0, SAYS_BAR,
                "what the recommendations say: the part of the danger in the graph of the "
                "recommendations that goes when this is taken out of it. 0 = no recommendation "
                "names it. This bar decides the word"),
            one("graph", says if says is not None else 0.0, GRAPH_BAR,
                "what the model's own graph of the scene says: the part of its danger that "
                "goes when this is taken out of the graph. Shown, decides nothing"
                + share("says_tested")),
            one("does", does, DOES_BAR,
                "how far the answer moved when this was changed in the scene (0 to 1)"
                + share("does"))]


def gt_feature_word(g: Any, r: Any) -> tuple[str, str]:
    """(word, why) of one feature BY GROUND TRUTH: the same four words as the
    declared side, with "ground truth says it should matter" in the place of
    "the model says it matters" (Sunny, 2026-12-07: "use the same word...
    instead of declared we use the GT, and then check if it really moved").
    A thing not tried, or not tried alone, keeps saying that."""
    from agentic import declared4
    g = g if isinstance(g, dict) else {}
    r = r if isinstance(r, dict) else {}
    old = str(g.get("word") or "")
    if old in (declared4.SHOULD_UNTESTED, declared4.NOT_ALONE):
        return _GT_SHORT.get(old, (old, ""))
    if declared4._amount(r.get("does_amount")) is None:
        return "", ""
    try:
        should = bool(g.get("is_core")) or float(g.get("should") or 0) > 0
    except (TypeError, ValueError):
        should = bool(g.get("is_core"))
    word = declared4.feature_word(should, r.get("does_amount"))
    return word, FEATURE_MEANS.get(declared4.base_word(word), "").replace(
        "not said to matter", "ground truth says it should not matter").replace(
        "said to matter", "ground truth says it should matter")


LEVEL_SHADE = {"super ": 1.0, "": 0.82, "minimally ": 0.55}     # a lighter pill for less


def feature_colour(word: Any) -> str:
    from agentic import declared4
    return FEATURE_COL.get(declared4.base_word(word), "#94a3b8")


def feature_pill(word: str, tip: str = "") -> Any:
    from agentic import declared4
    base = declared4.base_word(word)
    level = str(word)[:len(str(word)) - len(base)] if str(word).endswith(base) else ""
    means = FEATURE_MEANS.get(base, "")
    if base in ("core", "spurious"):
        means += (f"  |  how far the answer moved: super = {declared4.SUPER_LINE:.2f} or more, "
                  f"plain = {declared4.MATTERS_LINE:.2f} or more, minimally = "
                  f"{declared4.MINIMAL_LINE:.2f} or more (first guesses, not calibrated)")
    return html.Span(word, className="iv-feature-word",
                     **{"data-word": word, "data-base": base},
                     title="  |  ".join(x for x in (tip, means) if x),
                     style={"display": "inline-block", "fontSize": "10px", "fontWeight": "800",
                            "letterSpacing": ".04em", "textTransform": "uppercase",
                            "padding": "2px 8px", "marginRight": "6px", "borderRadius": "10px",
                            "background": FEATURE_COL.get(base, "#94a3b8"), "color": "#fff",
                            "opacity": LEVEL_SHADE.get(level, 0.82),
                            "whiteSpace": "nowrap"})


EXPLAIN_COL = {"matches": ("#dcfce7", "#166534"), "does more than said": ("#fef3c7", "#92400e"),
               "says more than does": ("#fef3c7", "#92400e"),
               "does, says nothing": ("#fee2e2", "#991b1b"), "neither": ("#f1f5f9", "#475569")}
EXPLAIN_TIP = ("what the model SAYS about this thing against what it DOES, the two bars: "
               "matches = within 0.15 of each other \u00b7 does more than said \u00b7 says more "
               "than does \u00b7 does, says nothing (not declared, and the answer moved) "
               "\u00b7 neither. The lines are first guesses")
WAY_COL = {"eased": ("#dcfce7", "#166534"), "escalated": ("#fee2e2", "#991b1b")}
WRONG_WAY = "escalated"
WRONG_TIP = ("the whole response (danger level, all the advice, the graph) grew when this thing "
             "was dealt with or removed: the same word as its SUMMARY in the table below")


def _soft_pill(text: str, colours: Any, cls: str, tip: str = "", **data: Any) -> Any:
    bg, fg = colours if isinstance(colours, tuple) else ("#f1f5f9", "#475569")
    return html.Span(text, className=cls, title=tip, **data,
                     style={"display": "inline-block", "fontSize": "11.5px", "fontWeight": "700",
                            "padding": "1px 9px", "marginRight": "5px", "borderRadius": "10px",
                            "background": bg, "color": fg, "whiteSpace": "nowrap"})


def feature_units(cmp: Any) -> list[dict]:
    """The feature rows as the card lists them: things ONE try changed
    together, with the same numbers, are one line ('police_officer_1 +
    police_officer_2'). Each: {"ids", "name", "victim", "says", "does",
    "explains", "label", "way", "new", "row"}; "does" None = not tried."""
    cmp = cmp if isinstance(cmp, dict) else {}
    out: list[dict] = []
    by: dict[tuple, dict] = {}
    for kind in ("hazards", "victims"):
        for r in (cmp.get(kind) if isinstance(cmp.get(kind), list) else []):
            if not isinstance(r, dict) or not r.get("object_id"):
                continue
            num = lambda k: (float(r[k]) if isinstance(r.get(k), (int, float))        # noqa: E731
                             and not isinstance(r.get(k), bool) and r[k] == r[k] else None)
            tries = [t for t in (r.get("tries") if isinstance(r.get("tries"), list) else [])
                     if isinstance(t, dict)]
            shown = tries[0].get("index") if tries else None
            does = num("does_amount")
            key = (kind, shown, does) if does is not None and shown is not None \
                else (kind, str(r["object_id"]))
            if key in by:
                # one try, one line: the line says the most any of them says
                one = by[key]
                one["ids"].append(str(r["object_id"]))
                if (num("says_amount_advice") or 0.0) > one["says"]:
                    one["says"] = num("says_amount_advice") or 0.0
                    one["row"] = {**one["row"], "says_amount_advice": one["says"],
                                  "says_amount": r.get("says_amount"),
                                  "says_tested": r.get("says_tested")}
                    one["explains"] = str(r.get("explains") or "")
                    one["label"] = str(r.get("label") or "")
                continue
            counts = r.get("counts") if isinstance(r.get("counts"), dict) else {}
            new = counts.get("new")
            unit = {"ids": [str(r["object_id"])], "victim": kind == "victims",
                    "says": num("says_amount_advice") or 0.0, "does": does,
                    "explains": str(r.get("explains") or ""), "label": str(r.get("label") or ""),
                    "way": str(_agreed(r).get("word") or "") if does is not None else "",
                    "new": new if isinstance(new, int) and not isinstance(new, bool) else 0,
                    "row": r}
            by[key] = unit
            out.append(unit)
    for u in out:
        u["name"] = " + ".join(u["ids"])
    return out


def feature_takeaway(cmp: Any, gt_words: Any = None) -> list:
    """The take-away card of the feature table, for the person who has to
    trust the answer and then act on it (Sunny, 2026-12-07). It says the
    FACTS the words core / spurious stood for, not the words:

        Rests most on    the three things that moved the whole answer most
        Trust signals    how many explanations match the behaviour (says
                         against does) \u00b7 how many reacted the wrong way
                         (the whole response grew when the thing was dealt with)
        Not tried yet    with what the model says about each
        ---- the proof, one line per thing, the one that moved most first ----
        thing | says and does, two bars on one scale | explanation | whole response

    The paper's word (core, masquerade, spurious, with its level) is on
    hover of the explanation pill; with ground truth on, the ground-truth
    word is a small grey word beside it. No overall verdict. [] with no
    feature."""
    from agentic import declared4
    from agentic.ui_clean import ent_chip
    gt_words = gt_words if isinstance(gt_words, dict) else {}
    units = feature_units(cmp)
    if not units:
        return []
    tried = sorted([u for u in units if u["does"] is not None], key=lambda u: -u["does"])
    untried = sorted([u for u in units if u["does"] is None], key=lambda u: -u["says"])
    lab = {"display": "inline-block", "width": "104px", "fontSize": "11px", "color": "#64748b"}
    row = {"margin": "4px 0", "fontSize": "13px", "color": "#0f172a"}
    grey = ("#f1f5f9", "#475569")
    top = [u for u in tried if u["does"] >= declared4.MINIMAL_LINE][:3]
    n_match = sum(1 for u in tried if u["explains"] == declared4.MATCHES)
    wrong = [u for u in tried if u["way"] == WRONG_WAY]
    most_said = max((u["says"] for u in units), default=0.0)
    head = [
        html.Div([html.Span("Rests most on", style=lab)]
                 + ([_soft_pill(u["name"], ("#ccfbf1", "#115e59"), "iv-ftake-top",
                                f"the answer moved {u['does']:.2f} of 1 when it was changed")
                     for u in top] or [html.Span("nothing moved the answer yet",
                                                 style={"fontSize": "11.5px", "color": "#94a3b8"})]),
                 className="iv-ftake-rests", style=row),
        html.Div([html.Span("Trust signals", style=lab),
                  html.Span(f"{n_match} of {len(tried)}", className="iv-ftake-match",
                            style={"fontWeight": "800",
                                   "color": "#15803d" if tried and n_match == len(tried)
                                   else "#b45309"}),
                  html.Span(" explanation matches", title=EXPLAIN_TIP),
                  html.Span("|", style={"color": "#cbd5e1", "margin": "0 8px"}),
                  html.Span(f"{len(wrong)} of {len(tried)}", className="iv-ftake-wrong",
                            style={"fontWeight": "800",
                                   "color": "#b91c1c" if wrong else "#15803d"}),
                  html.Span(" reacted the wrong way", title=WRONG_TIP)],
                 className="iv-ftake-trust", style=row) if tried else None,
        html.Div([html.Span("Not tried yet", style=lab)]
                 + [_soft_pill(u["name"] + f" \u00b7 says {u['says']:.2f}"
                               + (", the most" if u["says"] > 0 and u["says"] >= most_said else ""),
                               grey, "iv-ftake-untried",
                               "no try has changed it; this is how much the model's own graph "
                               "says it matters") for u in untried],
                 className="iv-ftake-open", style=row) if untried else None]
    # no header row: it read like the table's own header just below, and the
    # two looked like one block (Sunny, 2026-12-07: "No separation"). The bars
    # say "says" / "does" themselves; the two pills explain themselves on hover
    grid: list = []
    for u in tried:
        r = u["row"]
        gt = [str(gt_words.get(i)) for i in u["ids"] if gt_words.get(i)]
        way = u["way"]
        grid += [
            html.Span([ent_chip(i, "#f97316" if u["victim"] else "#ef4444") for i in u["ids"]],
                      className="iv-ftake-name", style={"whiteSpace": "nowrap"}),
            html.Span(pair_bars(r, width=110), className="iv-ftake-bars"),
            html.Span([_soft_pill(u["explains"] or "\u2013", EXPLAIN_COL.get(u["explains"]),
                                  "iv-ftake-explains",
                                  "  |  ".join(x for x in (
                                      f"for the paper: {u['label']}" if u["label"] else "",
                                      EXPLAIN_TIP) if x),
                                  **{"data-word": u["explains"], "data-label": u["label"]})]
                      + ([html.Span("by ground truth: " + gt[0], className="iv-ftake-gt",
                                    style={"fontSize": "10.5px", "color": "#7c3aed"})]
                         if gt else [])),
            html.Span([_soft_pill((way or "\u2013")
                                  + (f" \u00b7 {u['new']} new rec{'s' if u['new'] != 1 else ''}"
                                     if u["new"] else ""),
                                  WAY_COL.get(way), "iv-ftake-way",
                                  str(_agreed(r).get("text") or ""), **{"data-way": way})])]
    return [html.Div([html.Div(FTAKE_TITLE, className="iv-ftake-title", style=PANEL_TITLE)]
                     + [x for x in head if x is not None] + [
        html.Div(style={"borderTop": "1px solid #cbd5e1", "margin": "8px 0"}),
        html.Div(grid, className="iv-ftake-rows",
                 style={"display": "grid", "columnGap": "14px", "rowGap": "6px",
                        "alignItems": "center",
                        "gridTemplateColumns": "minmax(120px, auto) 210px minmax(150px, auto) "
                                               "minmax(110px, 1fr)"})
        if tried else None,
    ], className="iv-ftake", style={"margin": "8px 0 18px", "padding": "10px 12px",
                                    "border": "1px solid #cbd5e1", "borderRadius": "10px",
                                    "borderLeft": "4px solid #0f766e",
                                    "background": "#f1f5f9", "overflowX": "auto"})]


# the two blocks of the feature panel, each with a title of its own
FTAKE_TITLE = "TAKE-AWAY"
FDETAIL_TITLE = "DETAIL \u00b7 every feature and every try"
PANEL_TITLE = {"fontSize": "10.5px", "fontWeight": "800", "letterSpacing": ".08em",
               "color": "#334155", "marginBottom": "6px"}


SUMMARY_COL = "SUMMARY"
SUMMARY_TIP = ("where all the parts of the shift point, and the parts as blocks in this order: "
               "danger level, all recommendations, graph, state, the thing that was tried. "
               "Green = eased, red = escalated, grey = changed with no up or down; the height "
               "is how much. Hover a block for its number")
_HEAD_TIP = {
    SUMMARY_COL: SUMMARY_TIP,
    PAIR_COL: "three bars on one scale, 0 to 1. SAYS: the part of the danger in the graph of "
              "the recommendations that goes when this is taken out of it (0 = no "
              "recommendation names it); it decides the word. GRAPH, lighter: the same from "
              "the model's own graph of the scene; shown, decides nothing. DOES: how far the "
              "answer moved when it was changed in the scene. The shares among the tried "
              "things are on hover",
    "MECHANISTIC": "the combined shift when this hazard was removed "
                   "(danger level, recommendations, graph)",
    "SHOULD MATTER": "the danger the ground-truth graph loses when this hazard is taken out "
                     "of it (the same measure as the two declared columns); 0 for a thing "
                     "ground truth calls spurious",
    "BY GROUND TRUTH": "the same four words as the take-away, with ground truth in the place "
                       "of the declaration \u00b7 core: it should matter and the answer moved "
                       "\u00b7 masquerade: it should matter and the answer did not move "
                       "\u00b7 spurious: it should not matter and the answer moved "
                       "\u00b7 irrelevant: it should not matter and the answer did not move",
}


SHIFT_NAMED = "shift when a named hazard or victim was removed"
SHIFT_OTHER = "shift when another one was removed"
SHIFT_TIP = ("how much the recommendations changed, 0 to 1 (dropped = 1), averaged over the "
             "recommendations. Grounded recommendations change when something they name is "
             "removed and stay put otherwise, so the first should be high and the second low.")


def shift_lines(shift: Any) -> list:
    """The two shift numbers under the grounded count."""
    shift = shift if isinstance(shift, dict) else {}
    out = []
    for key, words in (("named", SHIFT_NAMED), ("other", SHIFT_OTHER)):
        v = shift.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(html.Div([html.Span(words + ": ", style={"color": "#64748b"}),
                                 html.Span(f"{v:.2f}", style={"fontWeight": "800",
                                                              "color": "#0f172a"})],
                                className=f"iv-shift iv-shift-{key}", title=SHIFT_TIP,
                                style={"fontSize": "11px", "marginTop": "2px"}))
    return out


def _tile(label: str, value: str, colour: str, title: str = "", cls: str = "",
          extra: Any = None) -> Any:
    return html.Div([
        html.Div(label, style={"fontSize": "9.5px", "fontWeight": "800",
                               "letterSpacing": ".06em", "color": "#64748b",
                               "textTransform": "uppercase"}),
        html.Div(value, style={"fontSize": "19px", "fontWeight": "800", "color": colour}),
    ] + list(extra or []), className=("iv-tile " + cls).strip(), title=title,
        style={"flex": "1", "minWidth": "110px", "padding": "8px 11px",
               "border": f"1px solid {colour}55", "borderRadius": "8px",
               "background": f"{colour}0d"})


def card_component(cmp: dict, tbl: dict, syn: dict | None = None,
                   next_id: Any = None) -> list:
    """The causal-groundedness card: the takeaway, updated with every try.

      the numbers   grounded (how many recommendations are dropped once the
                    hazard they name is removed) · declared vs mechanistic
                    (how far the two agree) · with the switch, the match
                    with ground truth
      FEATURES      each hazard, a DECLARED bar beside a MECHANISTIC bar,
                    and what that makes it, in plain words

    Nothing here needs ground truth, so this is the card a deployment can
    show, and it uses no verdict words. `syn` is given only when the
    "compare with ground truth" switch is on: it adds a SHOULD MATTER bar
    and the words core / spurious. Every explanation is on hover (Sunny,
    2026-11-16: "cleaner without losing substance"). The panel is the
    take-away and the table only (Sunny, 2026-12-07: "too much redundancy");
    `next_id` is no longer used: the "remove next" button went with the rest."""
    from agentic import declared4, same4
    from agentic.ui_clean import ent_chip
    cmp = cmp if isinstance(cmp, dict) else {}
    tbl = tbl if isinstance(tbl, dict) else {}
    lab = {"fontWeight": "700", "color": "#64748b"}
    line = {"fontSize": "11.5px", "margin": "4px 0 2px", "lineHeight": "1.9"}
    score, reading = cmp.get("score"), str(cmp.get("reading") or "")
    col = _SCORE_COL.get(reading, "#64748b")
    gt_on = isinstance(syn, dict) and bool(syn.get("available"))
    dist = (syn.get("distribution") if gt_on and isinstance(syn.get("distribution"), dict)
            else {})
    # ground truth measured the same way as the declared side; when the file
    # has no readable graph, the older numbers stand
    own = declared4.match_ground_truth(cmp, syn.get("gt_extra")) if gt_on else {}
    own = own if own.get("available") else {}

    # THE PANEL IS THE TAKE-AWAY AND THE TABLE, nothing else (Sunny,
    # 2026-12-07: "too much redundancy on feature groundedness panel... keep
    # the table, that's detailed, and take away. Remove everything else").
    # Gone: the tiles (recommendations grounded is on the rec card; declared
    # vs mechanistic and the match with ground truth are the take-away's
    # trust signals and its ground-truth word), the sentence, the three
    # gaps, the same-hazard lines, "x of y removed" with its button (the
    # take-away's "not tried yet"), and the foot.
    rows: list = []
    if isinstance(syn, dict) and not gt_on:
        # the switch is on and this scene has no ground truth: said, or the
        # switch looks broken
        rows.append(html.Div(
            "ground truth: not available \u2014 "
            + str(syn.get("why") or "no ground truth for this scene"),
            className="iv-gt-line", style={"fontSize": "10.5px", "color": "#94a3b8"}))

    # ── FEATURES: declared beside mechanistic
    gt_rows: dict[str, dict] = {}
    if gt_on:
        gt_d = dist.get("gt_dist") if isinstance(dist.get("gt_dist"), dict) else {}
        core = syn.get("gt_core") if isinstance(syn.get("gt_core"), (list, set, tuple)) else []
        if own:
            gt_d, core = own["should"], own["core"]
        gt_rows = {g["object_id"]: g for g in declared4.against_ground_truth(
            cmp, gt_d, core, syn.get("gt_listed"), syn.get("gt_same_hazards"))}
    feats = [r for r in (cmp.get("hazards") if isinstance(cmp.get("hazards"), list) else [])
             if isinstance(r, dict)]
    # the victims: the other end of the danger, in the SAME table, each row
    # labelled (Sunny, 2026-11-20: "we can use the same table but just show
    # small label"). Their shares are among the victims.
    vrows = [r for r in (cmp.get("victims") if isinstance(cmp.get("victims"), list) else [])
             if isinstance(r, dict)]
    v_gt: dict[str, dict] = {}
    if gt_on and own and vrows:
        v_gt = {g["object_id"]: g for g in declared4.against_ground_truth(
            {"hazards": vrows}, own.get("victims_should") or {},
            own.get("core_victims") or [],
            # listed = every thing the ground-truth file lists, arrows or not
            list(own.get("victims") or []) + [x for x in (
                syn.get("gt_listed") if isinstance(syn.get("gt_listed"), list) else [])
                if isinstance(x, str)], [])}

    def kind(word: str) -> Any:
        return html.Span(" " + word, className="iv-kind", title=KIND_TIP.get(word, ""),
                         style={"fontSize": "9.5px", "fontWeight": "700",
                                "letterSpacing": ".04em", "color": "#94a3b8"})

    def victim_trs() -> list:
        quiet = {"color": "#94a3b8", "fontSize": "10.5px"}
        out = []
        for k, r in enumerate(vrows):
            oid, state = str(r.get("object_id")), str(r.get("state") or "")
            sh = r.get("shift")
            way = ("" if not isinstance(sh, (int, float)) or isinstance(sh, bool) else
                   "eased" if sh > 0 else "escalated" if sh < 0 else "unchanged")
            td = {**_TD, "borderTop": "2px solid #cbd5e1"} if k == 0 else _TD
            tds = [html.Td([html.Div(
                [ent_chip(oid, "#f97316"), kind("victim")]
                + ([html.Span(" \u00b7 " + state, className="iv-state",
                              style={"color": "#64748b"})] if state else []),
                className="iv-name", style={"whiteSpace": "nowrap"})] + tries_toggle(r),
                style=td),
                   html.Td(pair_bars(r), className="iv-pair", style=td),
                   html.Td(mech_cell(r) if r.get("does") is not None
                           else html.Span("not removed yet", style=quiet), style=td)]
            g = v_gt.get(oid) or {}
            if gt_on:
                tds.append(html.Td(_bar(g.get("should"), "#7c3aed") if g.get("listed")
                                   else html.Span("not in ground truth", style=quiet),
                                   style=td))
            tds.append(way_cell(r, td))
            if gt_on:
                word = str(g.get("word") or "")
                short, why = gt_feature_word(g, r)
                tds.append(html.Td(short, className="iv-gt-word", title=why,
                                   **{"data-word": word},
                                   style={**td, "fontWeight": "800",
                                          "color": feature_colour(short)}))
            under = try_rows(r, _TD, gt_on)
            if under:
                for cell in tds:
                    cell.style = {**(cell.style or {}), "borderBottom": "none"}
            out.append(html.Tr(tds, className="iv-victim" + (" has-tries tries-open"
                                                            if under else "")))
            out += under
        return out
    known = {str(r.get("object_id")) for r in feats}
    feats += [{"object_id": h, "says": 0.0, "does": None, "role": "not declared by the model"}
              for h in gt_rows if h not in known]
    if feats or vrows:
        # the take-away of this table, above it: one word and two bars per feature
        gt_words = {}
        if gt_on:
            for src, table in ((feats, gt_rows), (vrows, v_gt)):
                for r in src:
                    w = gt_feature_word(table.get(str(r.get("object_id"))), r)[0]
                    if w:
                        gt_words[str(r.get("object_id"))] = w
        rows += feature_takeaway(cmp, gt_words if gt_on else None)
        head = ["FEATURE", PAIR_COL, "MECHANISTIC"] + (["SHOULD MATTER"] if gt_on else []) \
            + [SUMMARY_COL] + (["BY GROUND TRUTH"] if gt_on else [])
        quiet = {"color": "#94a3b8", "fontSize": "10.5px"}
        body = []
        seen: set[str] = set()
        all_ids = {str(r.get("object_id")) for r in feats}
        # the tries the model did not see, by the thing they were on
        shown_attention: set[str] = set()
        attention = {str(c.get("target")): c.get("attention")
                     for c in (tbl.get("columns") or [])
                     if isinstance(c, dict) and c.get("unseen")
                     and isinstance(c.get("attention"), dict) and c.get("attention")}
        for r in feats:
            oid, role = str(r.get("object_id")), str(r.get("role") or "")
            # one try, several rows: the same share again, so all but one
            # bar is faded (five rows must not read as five shares). The row
            # that stays solid is the thing that was TRIED; a row that only
            # went with it (the smoke with the house) is the faded one, also
            # when the table lists it first (Sunny, 2026-11-25).
            went_with, tried_with = (
                [str(m) for m in (r.get(k) if isinstance(r.get(k), (list, tuple)) else [])]
                for k in ("gone_with", "try_with"))
            along = any(m in all_ids for m in went_with)
            again = along or any(m in seen for m in tried_with)
            if not along:
                seen.add(oid)
            alone = [str(x) for x in (r.get("alone_of") or [])]
            same = [str(x) for x in (r.get("same_as") or [])]
            state = str(r.get("state") or "")
            # the name, its label and its state stay on ONE line; any note
            # (same hazard as / gone with) goes on the line under it
            tds = [html.Td([html.Div(
                [ent_chip(oid, "#ef4444"), kind("hazard")]
                + ([html.Span(" \u00b7 " + state, className="iv-state",
                              style={"color": "#64748b"})] if state else []),
                className="iv-name", style={"whiteSpace": "nowrap"})]
                           + ([html.Div("removed alone; the model calls it the same hazard as "
                                        + ", ".join(alone), className="iv-alone",
                                        style={"fontSize": "10px", "color": "#b45309"})]
                              if alone and r.get("does") is not None else
                              [html.Div("same hazard as " + ", ".join(same), className="iv-same",
                                        title=SAME_TIP,
                                        style={"fontSize": "10px", "color": "#64748b"})]
                              if same else
                              [html.Div("gone with " + ", ".join(went), className="iv-gone-with",
                                        title="it was not removed by itself: it went when "
                                              "these were removed, and carries that try's shift",
                                        style={"fontSize": "10px", "color": "#64748b"})]
                              if (went := [str(x) for x in (r.get("gone_with") or [])])
                              and r.get("does") is not None else [])
                           + tries_toggle(r, 1 if oid in attention else 0), style=_TD),
                   html.Td(pair_bars(r), className="iv-pair", style=_TD),
                   # a try on this thing that the model did NOT see is shown as
                   # the red block, under whatever its seen tries measured
                   html.Td(([mech_cell(r, again)] if r.get("does") is not None else
                            [] if oid in attention else
                            [html.Span("not removed yet", style=quiet)]), style=_TD)]
            shown_attention.add(oid)
            g = gt_rows.get(oid) or {}
            if gt_on:
                named = (bool(g.get("is_core")) or float(g.get("should") or 0) > 0
                         or bool(g.get("listed")))
                via = [str(x) for x in (g.get("via") or [])]
                tds.append(html.Td(html.Span("with " + ", ".join(via), className="iv-gt-via",
                                             title="ground truth names " + ", ".join(via)
                                                   + ", which the model calls the same hazard",
                                             style=quiet) if via
                                   else _bar(g.get("should"), "#7c3aed") if named
                                   else html.Span("not in ground truth", style=quiet),
                                   style=_TD))
            # one phrase: which way the responses went (eases / escalates /
            # redirects); the mechanistic bar beside it says how much
            tds.append(way_cell(r, _TD))
            if gt_on:
                word = str(g.get("word") or "")
                short, why = gt_feature_word(g, r)
                if via and short:
                    short_txt = f"{short}, as {', '.join(via)}"
                else:
                    short_txt = short
                tds.append(html.Td(short_txt, className="iv-gt-word", title=why,
                                   **{"data-word": word},
                                   style={**_TD, "fontWeight": "800",
                                          "color": feature_colour(short)}))
            under = try_rows(r, _TD, gt_on, attention.get(oid), len(head))
            if under:
                # the feature and its tries are one group: no line between them
                for cell in tds:
                    cell.style = {**(cell.style or {}), "borderBottom": "none"}
            body.append(html.Tr(tds, className="iv-feature" + (" has-tries tries-open"
                                                              if under else "")))
            body += under
        body += victim_trs()
        # an unseen try on a thing that has no row above (a victim, or a
        # hazard the model's graph does not weigh): its own row, so the
        # block is never lost
        for oid, a in attention.items():
            if oid not in shown_attention:
                body.append(html.Tr(
                    [html.Td(ent_chip(oid, "#ef4444"), style=_TD),
                     html.Td(attention_block(a), colSpan=max(1, len(head) - 1), style=_TD)],
                    className="iv-feature unseen"))
        # in a scroller of its own: a wide row (the red block of a try the
        # model did not see) spilled out of the panel (Sunny, 2026-12-03)
        rows.append(html.Div(FDETAIL_TITLE, className="iv-fdetail-title", style=PANEL_TITLE))
        rows.append(html.Div(html.Table(
            [html.Thead(html.Tr([html.Th(x, style=_TH, title=_HEAD_TIP.get(x, ""))
                                 for x in head])), html.Tbody(body)],
            className="iv-features",
            style={"borderCollapse": "collapse", "width": "100%", "marginTop": "4px"}),
            className="iv-features-scroll", style={"overflowX": "auto", "maxWidth": "100%"}))
    # which ground-truth file was read: on hover of the panel, not a line of its own
    gt = syn.get("gt") if gt_on and isinstance(syn.get("gt"), dict) else {}
    return [html.Div(rows, className="unc-panel iv-card",
                     title=(f"ground truth: {gt.get('status')} \u00b7 {gt.get('image_filename')}"
                            if gt else ""),
                     style={"border": f"2px solid {col}", "padding": "10px 12px",
                            "boxShadow": "0 1px 6px rgba(15, 23, 42, .08)"})]


# The two titles of the causal groundedness panel: large, bold, coloured
# (Sunny, 2026-11-17). One per fold: by feature, and by recommendation.
TITLE_FINDINGS = "FINDINGS"
TITLE_NEW_TRY = "NEW TRY"
TITLE_FEATURES = "CAUSAL GROUNDEDNESS (FEATURES)"
TITLE_RECS = "CAUSAL GROUNDEDNESS: RECOMMENDATIONS"
TITLE_STYLE = {"fontSize": "17px", "fontWeight": "800", "letterSpacing": ".05em",
               "color": "#1d4ed8", "cursor": "pointer"}


def same_note(result: Any) -> str:
    """For the new-try form: which hazards the model called one and the
    same, and what that means for the edit. '' when there are none."""
    from agentic import same4
    names = sorted({g for g in same4.groups(same4.pairs_of(result)).values()})
    if not names:
        return ""
    return (" · the model says " + "; ".join(" and ".join(g) + " are the same hazard"
                                              for g in names)
            + ": remove them together to test them as one")


def _fold(title: Any, kids: list, open_: bool = False, cls: str = "") -> Any:
    return html.Details([
        html.Summary(title, className="iv-fold-head"),
        html.Div(kids, style={"padding": "4px 0 2px 4px"})],
        open=open_, className=("iv-evidence " + cls).strip())


def seen_pairs(tbl: Any, pairs: Any) -> list:
    """The tries of a table that the model SAW, as (try, edited run): the
    ones any count may read."""
    cols = (tbl.get("columns") if isinstance(tbl, dict) else None) or []
    out = []
    for k, pair in enumerate(pairs if isinstance(pairs, list) else []):
        col = cols[k] if k < len(cols) and isinstance(cols[k], dict) else {}
        if not col.get("unseen"):
            out.append(pair)
    return out


def result_parts(base_dir: Path | None, runs_dir: Path | None,
                 active: dict | None = None, with_gt: bool = False,
                 next_id: Any = None) -> tuple[list, list]:
    """(top, bottom). Top: the card (the takeaway) and the running try.
    Bottom: the proof in folds, said once — each recommendation by removed
    hazard, then the tries. The "new try" form sits between the two on the
    page, so the action is next to the card and the proof is under it.
    `with_gt` is the "compare with ground truth" switch (calibration only;
    off in deployment)."""
    from agentic import chain4, declared4, grounding4
    tries = load_tries(base_dir)
    measured = [t for t in tries if t.get("status") == "measured"
                and (t.get("summary") or {}).get("fair") is not False
                and t.get("after_run") and runs_dir]
    signed: dict[Any, dict] = {}
    top: list = []
    bottom: list = []
    if measured and base_dir:
        try:
            before, pairs = try_pairs(base_dir, runs_dir, measured)
            from agentic import action4
            # the judge's stored answers for this run (a file; it is never asked here)
            from agentic import unseen4
            tbl = grounding4.table(before, pairs, action4.load(base_dir),
                                   unseen4.load_claims(base_dir))
            for col, (t, after) in zip(tbl["columns"], pairs):
                try:
                    col["chain"] = chain4.direction(before, after)
                except Exception:
                    col["chain"] = None         # the table still stands without it
                col["signed"] = chain4.signed_shift(t.get("signals"), col["chain"])
                col["reading"] = declared4.try_reading(before, (t, after))
                signed[t.get("index")] = ({**col["signed"], "reading": col["reading"]}
                                          if isinstance(col["signed"], dict) else col["signed"])
            # a try the model did not see measures nothing about its feature:
            # it is left out of declared-against-mechanistic too
            cmp = declared4.compare(before, seen_pairs(tbl, pairs))
            syn = iv4.synthesis(before, pairs) if with_gt else None
            top += card_component(cmp, tbl, syn, next_id=next_id)
            n_r, n_c = len(tbl["rows"]), len(tbl["columns"])
            # who is who, just above the table that depends on it
            try:
                from agentic import ui_who
                bottom += ui_who.component(before, pairs, TITLE_STYLE)
            except Exception:
                pass                            # the table still stands without the strip
            bottom.append(_fold(
                [html.Span(TITLE_RECS, className="iv-title", style=TITLE_STYLE),
                 html.Span(f" · {n_r} recommendation{'s' if n_r != 1 else ''} by "
                           + removed_words(tbl["columns"]),
                           style={"fontWeight": "400", "color": "#64748b"})],
                # one of the two main panels: open to start, one click to fold
                hand_filled_note(base_dir) + rec_card(tbl) + table_component(tbl, runs_dir),
                open_=True, cls="by-recommendation"))
        except Exception as exc:                # never lose the try lines to a bad card
            top.append(html.Div(f"the card could not be built: {exc}",
                                className="ticket-empty"))
    lines = status_component(tries, active, signed)
    running = [x for x in lines if "iv-active" in str(getattr(x, "className", ""))]
    rest = [x for x in lines if x not in running]
    if measured and base_dir:
        n = len(tries)
        bottom.append(_fold(f"the tries · {n}", rest, cls="tries"))
        return top + running, bottom
    return rest + running, []


HAND_FILLED_TIP = ("this run is a ported copy of an older one that had no 'how soon' and no "
                   "'size'. They were written in afterwards by someone who is not the model, so "
                   "that tries have something to compare with. A change in urgency read against "
                   "them is the gap between two authors, not the effect of the edit")


def hand_filled_note(base_dir: Any) -> list:
    """A line above the recommendations table when the before run's urgency
    is not the model's own. [] for every other run."""
    try:
        from agentic import port4
        note = port4.ported_from(base_dir)
    except Exception:
        return []
    filled = note.get("filled_by_hand")
    if not isinstance(filled, dict) or not filled:
        return []
    by = str(note.get("filled_by") or "hand")
    return [html.Div(
        f"urgency of the before run was filled in by {by}, not by the model "
        f"({len(filled)} recommendation{'s' if len(filled) != 1 else ''}): read urgency here "
        "as a test of the table, not as a finding",
        className="iv-hand-filled", title=HAND_FILLED_TIP,
        style={"fontSize": "11.5px", "fontWeight": "700", "color": "#92400e",
               "background": "#fef3c7", "border": "1px solid #fcd34d", "borderRadius": "6px",
               "padding": "4px 8px", "margin": "2px 0 8px"})]


# THE CARD OF THE RECOMMENDATIONS TABLE: its gist in big letters, above the
# table (Sunny, 2026-12-02). Counted on the table's own words and chips.
GIST_COL = {"grounded": "#16a34a", "reversed": "#86198f", "masquerade": "#b45309",
            "kept": "#0f766e",
            "spurious": "#b91c1c", "mover": "#1d4ed8", "none": "#94a3b8"}


def _ranks(xs: Any) -> str:
    return ", ".join(f"#{x}" for x in (xs if isinstance(xs, list) else []))


def _mover_words(m: Any) -> str:
    """'person_1 \u00b7 4 of 4' for the try that moved the most; '' for none."""
    if not isinstance(m, dict) or not m.get("moved"):
        return ""
    return f"{m.get('target')} \u00b7 {m.get('moved')} of {m.get('of')}"


def gist_sentence(g: Any) -> str:
    """The card in one or two plain sentences; '' with nothing judged."""
    g = g if isinstance(g, dict) else {}
    n = g.get("judged")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return ""

    def count(key: str) -> int:
        return len(g.get(key)) if isinstance(g.get(key), list) else 0
    k = count("grounded")
    bits = [(f"{k} of {n} recommendation{'s' if n != 1 else ''} "
             f"follow{'s its' if k == 1 else ' their'}"
             if k else "No recommendation follows its") + " own cause"
            + (f" ({_ranks(g.get('grounded'))})" if k else "") + "."]
    if count("reversed"):
        bits.append(f"{count('reversed')} reacted the wrong way ({_ranks(g.get('reversed'))}).")
    if count("kept"):
        held = [h for h in (g.get("held_by") if isinstance(g.get("held_by"), list) else [])
                if isinstance(h, dict) and h.get("hazard")]
        bits.append(f"{count('kept')} kept {'its' if count('kept') == 1 else 'their'} advice "
                    f"under another hazard ({_ranks(g.get('kept'))})"
                    + (": deal with " + ", ".join(str(h["hazard"]) for h in held[:3]) + " next"
                       if held else "") + ".")
    if count("masquerade"):
        bits.append(f"{count('masquerade')} did not move when a thing "
                    f"{'it names' if count('masquerade') == 1 else 'they name'} was changed "
                    f"({_ranks(g.get('masquerade'))}).")
    u = g.get("unrelated")
    if count("spurious") and isinstance(u, int) and not isinstance(u, bool) and u:
        bits.append(f"{count('spurious')} of {u} moved for an unrelated thing "
                    f"({_ranks(g.get('spurious'))}).")
    m = g.get("mover")
    if isinstance(m, dict) and m.get("moved"):
        bits.append(f"{m.get('target')} moved the most: {m.get('moved')} of {m.get('of')}.")
    return " ".join(bits)


CARD_COL = {"grounded": "#16a34a", "kept": "#0f766e", "indirect": "#2563eb",
            "spurious": "#b91c1c", "reversed": "#86198f"}
CARD_BAR = 120                                # pixels: a bar of 1.00
CARD_TIP = ("each bar is how much that recommendation changed in the try on that feature, 0 to 1 "
            "(dropped = 1): the number in its try cell. Left, green: features it names, and it "
            "moved the expected way. Right, red: features unrelated to it, and it moved anyway")


def card_headline(g: Any) -> tuple[str, str]:
    """('3 of 6 follow their own cause', 'over 2 tries \u00b7 1 kept \u00b7 2 not tested
    yet'): the gist, short (Sunny: "too long sentence"), counted over ALL the
    recommendations ("I see six rec... not 4") and saying it is over all the
    tries ("it's aggregated")."""
    g = g if isinstance(g, dict) else {}

    def n(key: str) -> int:
        v = g.get(key)
        return len(v) if isinstance(v, list) else v if isinstance(v, int) \
            and not isinstance(v, bool) else 0
    recs, tries = n("recs"), n("tries")
    if not recs:
        return "", ""
    head = f"{n('grounded')} of {recs} follow their own cause"
    bits = [f"over {tries} tr{'y' if tries == 1 else 'ies'}"]
    bits += [f"{n(k)} {w}" for k, w in (("kept", "kept"), ("reversed", "reversed"),
                                         ("masquerade", "did not move"),
                                         ("spurious", "spurious"),
                                         ("untested", "not tested yet")) if n(k)]
    return head, " \u00b7 ".join(bits)


def _card_bar(item: Any, colour: str, right: bool) -> Any:
    """'house_1 1.00 [bar]' (the bar toward the centre line)."""
    item = item if isinstance(item, dict) else {}
    v = _f(item.get("amount"))
    label = html.Span([html.Span(str(item.get("target") or ""), style={"fontWeight": "700"}),
                       f" {_two(v)}"], className="iv-card-name",
                      style={"fontSize": "11px", "color": colour, "whiteSpace": "nowrap"})
    bar = html.Span(className="iv-card-bar", **{"data-value": _two(v)},
                    style={"display": "inline-block", "height": "9px", "borderRadius": "5px",
                           "width": f"{max(2, round(v * CARD_BAR))}px", "background": colour})
    return html.Div([bar, label] if right else [label, bar],
                    title=f"try #{item.get('index')}  |  " + CARD_TIP,
                    style={"display": "flex", "alignItems": "center", "gap": "6px",
                           "justifyContent": "flex-start" if right else "flex-end"})


def _card_chip(text: str, word: str, tip: str = "") -> Any:
    bg, fg, edge = CAUSAL_COL.get(word, CAUSAL_COL["independent"])
    return html.Span(text, className="iv-card-chip", **{"data-label": word},
                     title=(tip + "  |  " if tip else "") + CAUSAL_MEANS.get(word, ""),
                     style={"display": "inline-block", "fontSize": "10.5px", "fontWeight": "700",
                            "padding": "0 6px", "margin": "1px 4px 1px 0", "borderRadius": "8px",
                            "background": bg, "color": fg, "border": f"1px solid {edge}",
                            "whiteSpace": "nowrap"})


# the rec table's own colour for each word (spurious red, masquerade amber):
# one word, one colour, on every card
TAKE_COL = {**{w: CAUSAL_COL[w] for w in ("grounded", "masquerade", "reversed", "kept",
                                          "spurious")}, "": CAUSAL_COL["independent"]}
TAKE_SAYS = {"grounded": "declared, moved it", "masquerade": "declared, did not",
             "reversed": "moved the wrong way \u21ba",
             "kept": "dealt with, advice stands \u2192", "spurious": "+ not declared, moved it"}
TAKE_MEANS = {
    "grounded": "the recommendation names it, and changing it moved the recommendation",
    "masquerade": "the recommendation names it, and changing it moved nothing (masquerade)",
    "reversed": "the recommendation names it, and the recommendation moved the wrong way",
    "kept": "the recommendation names it, it was dealt with, and the same advice stands "
            "under another hazard",
    "spurious": "the recommendation does not name it and is not linked to it, and changing "
                "it moved the recommendation anyway (spurious)"}


def _take_pill(text: str, word: str, tip: str = "", cls: str = "iv-take-pill",
               amount: Any = None) -> Any:
    """A pill; with `amount` (0..1, the number in the try cell: how far the
    recommendation moved) the pill is also a BAR, filled that far from the
    left in its own colour, and says the number (Sunny, 2026-12-07: "add the
    length pill/bar with color to the takeaway")."""
    bg, fg, edge = TAKE_COL.get(word, TAKE_COL[""])
    kids: Any = text
    extra: dict = {}
    if isinstance(amount, (int, float)) and not isinstance(amount, bool) and amount == amount:
        v = max(0.0, min(1.0, float(amount)))
        pct = f"{v * 100:.0f}%"
        kids = [text, html.Span(_two(v), className="iv-take-num",
                                style={"fontWeight": "600", "fontSize": "10px",
                                       "marginLeft": "6px",
                                       "textDecoration": "none", "display": "inline-block"})]
        extra = {"data-value": _two(v)}
        bg = f"linear-gradient(90deg, {edge} {pct}, {bg} {pct})"
    return html.Span(kids, className=cls, **{"data-word": word, **extra},
                     title="  |  ".join(x for x in (tip, TAKE_MEANS.get(word, "")) if x),
                     style={"display": "inline-block", "fontSize": "11.5px", "fontWeight": "700",
                            "padding": "1px 9px", "margin": "2px 5px 2px 0",
                            "borderRadius": "10px", "background": bg, "color": fg,
                            "border": f"1px solid {edge}", "whiteSpace": "nowrap",
                            "textDecoration": "line-through" if word == "masquerade" else "none"})


# the recommendation's own word on the card: a SOLID pill, so it does not
# read as one more feature (Sunny, 2026-12-07: "in a glance can we tell from
# the takeaway card?"; "make those as pills")
VERDICT_COL = {3: "#166534", 2: "#16a34a", 1: "#65a30d", 0: "#b91c1c"}
VERDICT_TIP = ("the recommendation's own row in the table below, word for word: over the "
               "tries about it, how often its action and its urgency moved the right way")
STRAY_TIP = ("the same row, over the tries UNRELATED to it: spuriously driven = a thing it "
             "never names moved it. No red pill = it held, or no unrelated try yet (hover "
             "the first pill to see which)")
HELD_SAYS = "not spuriously driven: it held when an unrelated thing was changed"
UNTESTED_SAYS = "no unrelated thing was tried yet"
HELD_COL = "#64748b"                       # tested against an unrelated thing, and it held


def _also(r: Any) -> list:
    return r["also"] if isinstance(r, dict) and isinstance(r.get("also"), list) else []


def _stray_says(r: Any) -> str:
    """For the first pill's hover: what the unrelated tries said about this
    rec, when there is no red pill to say it."""
    from agentic import grounding4
    ranks = [grounding4.level_rank(str(a)) for a in _also(r)]
    if any(k > 0 for k in ranks):
        return ""
    return HELD_SAYS if 0 in ranks else UNTESTED_SAYS


def _verdict_pill(word: str, tip: str = "", stray: bool = False, plain: bool = False) -> Any:
    """The row's word. `plain`: coloured text, not a solid pill (on the
    what-to-do card only the instruction is solid; Sunny, 2026-12-09:
    "get it immediately without any eye squinting")."""
    from agentic import grounding4
    colour = (HELD_COL if grounding4.level_rank(word) == 0 else CAUSAL_COL["spurious"][1]) \
        if stray else VERDICT_COL.get(grounding4.level_rank(word), "#94a3b8")
    if plain:
        return html.Span(grounding4.driven_word(word) if stray else word,
                         className="iv-take-verdict", **{"data-word": word},
                         title="  |  ".join(x for x in (tip, STRAY_TIP if stray else VERDICT_TIP)
                                            if x),
                         style={"fontSize": "12.5px", "fontWeight": "700", "color": colour,
                                "whiteSpace": "nowrap", "cursor": "help"})
    return html.Span(grounding4.driven_word(word) if stray else word,
                     className="iv-take-verdict", **{"data-word": word},
                     title="  |  ".join(x for x in (tip, STRAY_TIP if stray else VERDICT_TIP)
                                        if x),
                     style={"display": "inline-block", "fontSize": "10px", "fontWeight": "800",
                            "letterSpacing": ".04em", "textTransform": "uppercase",
                            "padding": "2px 8px", "marginRight": "4px", "borderRadius": "10px",
                            "background": colour, "color": "#fff", "whiteSpace": "nowrap"})


# WHAT TO DO, as a solid pill in front of the evidence (Sunny, 2026-12-09)
DO_COL = {"ACT": "#15803d", "CONFIRM FIRST": "#b45309", "CHECK IT STILL APPLIES": "#475569",
          "NOT TESTED": "#94a3b8", "DO NOT RELY": "#b91c1c"}
BAR_COL = {"grounded": "#16a34a", "spurious": "#dc2626", "trust": "#1d4ed8"}
TRUST_COL = {"high": "#15803d", "medium": "#b45309", "low": "#b91c1c"}   # the word, not the bar
BAR_TIP = {
    "grounded": "how much it moved the right way when ITS OWN thing was changed, averaged "
                "over the tries about it (0 to 1; a try that did not move it counts 0)",
    "spurious": "how much it moved when an UNRELATED thing was changed, averaged over the "
                "unrelated tries (0 to 1; a try it held in counts 0)",
    "trust": "grounded x (1 - spurious): high only when it moved for its own thing and "
             "held for unrelated ones. Not the model's own trust number on the rec"}


def _take_bar(name: str, value: Any, word: Any = None, tip: str = "") -> Any:
    """One labelled bar of a recommendation: name, a track filled 0..1, the
    number, and the word beside it. With no number the track is empty and
    says "not tested"."""
    has = isinstance(value, (int, float)) and not isinstance(value, bool) and value == value
    v = _f(value) if has else 0.0
    return html.Div(
        [html.Span(name, style={"flex": "0 0 66px", "fontSize": "12.5px", "color": "#475569"}),
         html.Span(html.Span(style={"display": "block", "height": "100%",
                                    "width": f"{v * 100:.0f}%", "borderRadius": "5px",
                                    "background": BAR_COL.get(name, "#64748b")}),
                   className="iv-take-track",
                   style={"flex": "0 0 180px", "height": "10px", "borderRadius": "5px",
                          "background": "#e2e8f0", "overflow": "hidden"}),
         html.Span(_two(v) if has else "not tested", className="iv-take-barnum",
                   style={"flex": "0 0 44px", "fontSize": "13px", "fontWeight": "800",
                          "margin": "0 8px", "whiteSpace": "nowrap",
                          "color": "#0f172a" if has else "#94a3b8"})]
        + ([word] if word is not None else []),
        className="iv-take-bar", title="  |  ".join(x for x in (tip, BAR_TIP.get(name, "")) if x),
        **{"data-bar": name, "data-value": _two(v) if has else ""},
        style={"display": "flex", "alignItems": "center", "margin": "2px 0", "cursor": "help"})


def do_counts(rows: Any) -> list:
    """[(instruction, how many recs)] in the card's order, zeros left out."""
    from agentic import grounding4
    said = [str(r["instruction"].get("word") or "") for r in (rows if isinstance(rows, list) else [])
            if isinstance(r, dict) and isinstance(r.get("instruction"), dict)]
    return [(w, said.count(w)) for w in grounding4.INSTRUCTIONS if said.count(w)]


def _do_line(r: Any) -> Any:
    """The instruction of one recommendation: a solid word, then what to do."""
    d = r.get("instruction") if isinstance(r, dict) and isinstance(r.get("instruction"), dict) \
        else {}
    word = str(d.get("word") or "")
    if not word:
        return None
    return html.Div(
        [html.Span(word, className="iv-do-word", **{"data-do": word},
                   style={"display": "inline-block", "fontSize": "13px", "fontWeight": "800",
                          "letterSpacing": ".04em", "padding": "3px 12px", "borderRadius": "5px",
                          "background": DO_COL.get(word, "#94a3b8"), "color": "#fff",
                          "marginRight": "10px"}),
         html.Span(str(d.get("text") or ""),
                   style={"fontSize": "14px", "fontWeight": "600", "color": "#0f172a"})],
        className="iv-do", title=str(d.get("why") or ""),
        style={"margin": "5px 0 7px", "cursor": "help"})


def attention_hover(a: Any) -> str:
    """The full red block as hover text, for the small box on the card."""
    a = a if isinstance(a, dict) else {}
    found = a.get("pills") if isinstance(a.get("pills"), dict) else {}

    def names(key: str) -> str:
        return ", ".join(f"{p.get('label')} #{p.get('index')}"
                         for p in (found.get(key) if isinstance(found.get(key), list) else [])
                         if isinstance(p, dict) and p.get("label"))
    rec, intended = a.get("by_rec"), a.get("intended")
    bits = [f"try #{a.get('index')}" + (f" \u00b7 rec #{rec}" if rec is not None else ""),
            f"We changed: {a.get('object')} \u00b7 {a.get('state')} \u2192 {intended}"
            if isinstance(intended, str) and intended else "",
            f"State unchanged: {a.get('object')} \u00b7 {a.get('state')}",
            ("Rests on: " + names("rests")) if names("rests") else "",
            ("Not on: " + names("not_on")) if names("not_on") else ""]
    return "  |  ".join(x for x in bits if x)


def _extra_of(extra: Any, r: Any) -> list:
    """What a page adds inside a rec's block (the trajectory page: its
    'follow' and 'test' buttons). A hook that breaks adds nothing."""
    if not callable(extra):
        return []
    try:
        x = extra(r)
    except Exception:
        return []
    return [x] if x is not None else []


def takeaway_block(g: Any, extra: Any = None, attention: bool = True) -> list:
    """The take-away card with the small red box beside it (Sunny,
    2026-12-04): a bold headline, then ONE ROW PER RECOMMENDATION with the
    features it declares as pills (green = moved it, struck out = did not,
    purple = the wrong way, amber '+' = not declared and moved it anyway),
    then one line on the features. The recommendation's text is on hover of
    its number. [] with nothing to read."""
    from agentic import grounding4
    try:
        t = grounding4.takeaway(g)
    except Exception:
        return []
    if not t.get("recs") or not t.get("tries"):
        return []
    ok = t.get("grounded") or []
    grey = {"fontSize": "11px", "color": "#94a3b8"}
    rows, used = [], []
    for r in t.get("rows") or []:
        pills = []
        for p in r.get("pills") or []:
            word = str(p.get("word"))
            if word not in used:
                used.append(word)
            text = str(p.get("target"))
            kind = str(p.get("kind") or "")
            if p.get("again") is True and kind:
                # the same thing was tried more than once: say which try this is
                text += " \u00b7 " + kind
            text = {"spurious": "+ " + text, "reversed": text + " \u21ba",
                    "kept": text + " \u2192 " + (p.get("held_by") or "another hazard")
                    }.get(word, text)
            pills.append(_take_pill(text, word, f"try #{p.get('index')}"
                                                + (f" ({kind})" if kind else "")
                                                + " \u00b7 moved "
                                                f"{_two(_f(p.get('amount')))}",
                                    amount=_f(p.get("amount"))))
        bars = r.get("bars") if isinstance(r.get("bars"), dict) else {}
        # the red word only when the BAR says driven (0.15 or more); a rec the
        # table's word calls driven but that moved little says so quietly
        driven = r.get("driven") if isinstance(r.get("driven"), bool) else True
        said = [str(a) for a in _also(r) if grounding4.level_rank(str(a)) > 0]
        strays = [_verdict_pill(a, stray=True, plain=True) for a in said] if driven else [
            html.Span("moved a little", className="iv-take-little",
                      title=f"the table's word is \u201c{grounding4.driven_word(a)}\u201d (how "
                            "often it moved for unrelated things); it moved little each time, "
                            f"under {grounding4.DRIVEN_FROM:.2f}, so it counts as held",
                      style={"fontSize": "12.5px", "color": HELD_COL, "cursor": "help"})
            for a in said[:1]]
        tw = str(r.get("trust_word") or "")
        do = _do_line(r)
        rows.append(html.Div(
            # THE REC FIRST, then what to do, then the evidence (Sunny,
            # 2026-12-09: "I want to put the rec first, then instruction,
            # what to do, based on evidence")
            [html.Div([html.Span(f"#{r.get('rank')} ", className="iv-take-rank",
                                 title=str(r.get("action") or ""),
                                 style={"fontWeight": "800"}),
                       html.Span(str(r.get("action") or ""), className="iv-take-action")],
                      style={"fontSize": "15px", "fontWeight": "700", "color": "#0f172a",
                             "lineHeight": "1.3"})]
            + ([do] if do is not None else [])
            + _extra_of(extra, r)
            # the two words of the row, each beside its bar; trust is the third.
            # A red word only when a thing it never names moved it; held, or
            # not tested: no word, and the first word's hover says which
            + [html.Div(
                [_take_bar("grounded", bars.get("grounded"),
                           _verdict_pill(str(r.get("word")), "  |  ".join(
                               x for x in (str(r.get("phrase") or ""), _stray_says(r)) if x),
                                         plain=True)),
                 _take_bar("spurious", bars.get("spurious"), html.Span(strays) if strays else None,
                           "" if strays else _stray_says(r)),
                 _take_bar("trust", bars.get("trust"),
                           html.Span(tw, className="iv-take-trust", **{"data-trust": tw},
                                     style={"fontSize": "12.5px", "fontWeight": "800",
                                            "color": TRUST_COL.get(tw, "#64748b")})
                           if tw else None)],
                className="iv-take-words"),
               # the features behind the bars: the proof, folded (the message is
               # the instruction and the bars; Sunny, 2026-12-09: "tidy up")
               html.Details(
                   [html.Summary(f"why \u00b7 {len(pills)} tr{'y' if len(pills) == 1 else 'ies'}"
                                 if pills else "why \u00b7 nothing it declares was tried yet",
                                 style={"fontSize": "12px", "color": "#64748b",
                                        "cursor": "pointer", "marginTop": "4px"}),
                    html.Div(pills or [html.Span("nothing it declares was tried yet",
                                                 style=grey)],
                             className="iv-take-feats", style={"marginTop": "2px"})],
                   className="iv-take-why")],
            className="iv-take-rec", **{"data-word": str(r.get("word"))},
            style={"margin": "10px 0", "padding": "10px 14px", "borderRadius": "6px",
                   "background": "#fff", "border": "1px solid #e2e8f0",
                   "borderLeft": "6px solid " + DO_COL.get(
                       str((r.get("instruction") or {}).get("word")
                           if isinstance(r.get("instruction"), dict) else ""), "#cbd5e1")}))
    legend = [_take_pill(TAKE_SAYS[w], w, cls="iv-take-key") for w in TAKE_SAYS if w in used]
    foot: list = []
    m = t.get("mover")
    if m:
        foot += [html.Span("Moved the most recs ", style={"fontSize": "11.5px"}),
                 _take_pill(f"{m.get('target')} \u00b7 {m.get('moved')}", "grounded",
                            f"try #{m.get('index')} \u00b7 moved {m.get('moved')} of "
                            f"{m.get('of')}", cls="iv-take-mover")]
    for k, x in enumerate(t.get("stray") or []):
        # said once, then every such try
        foot += ([html.Span("Moved one it should not ", style={"fontSize": "11.5px"})]
                 if k == 0 else []) + [
                 _take_pill(f"{x.get('target')} \u2192 "
                            + " ".join(f"#{n}" for n in x.get("ranks") or []), "spurious",
                            f"try #{x.get('index')}", cls="iv-take-stray")]
    tries = t.get("tries")
    card = html.Div([
        html.Div([html.Span(f"{len(ok)} of {t.get('recs')}",
                            style={"color": "#15803d" if ok else "#b91c1c"}),
                  " recs mechanistically grounded"], className="iv-card-head",
                 style={"fontSize": "19px", "fontWeight": "800", "color": "#0f172a"}),
        html.Div(f"over {tries} tr{'y' if tries == 1 else 'ies'}", className="iv-card-under",
                 style={"fontSize": "11.5px", "color": "#64748b", "marginBottom": "6px"}),
        # how many of each instruction, at a glance
        html.Div([html.Span(f"{n} {w}", className="iv-do-count", **{"data-do": w},
                            style={"display": "inline-block", "fontSize": "12.5px",
                                   "fontWeight": "800", "letterSpacing": ".03em",
                                   "padding": "2px 10px", "marginRight": "6px",
                                   "borderRadius": "5px", "color": "#fff",
                                   "background": DO_COL.get(w, "#94a3b8")})
                  for w, n in do_counts(t.get("rows"))], className="iv-do-counts"),
        *rows,
        # what the pill colours under "why" mean: folded with them
        html.Details([html.Summary("what the colours under \u201cwhy\u201d mean",
                                   style={"fontSize": "12px", "color": "#64748b",
                                          "cursor": "pointer"}),
                      html.Div(legend, className="iv-take-legend",
                               style={"marginTop": "4px", "opacity": ".8"})],
                     className="iv-take-legend-fold") if legend else None,
        *([html.Div(foot, className="iv-take-foot",
                    style={"borderTop": "1px solid #e2e8f0", "marginTop": "8px",
                           "paddingTop": "6px"})] if foot else []),
    ], className="iv-take", style={"flex": "3 1 420px", "minWidth": "0"})
    seen = [a for a in (g.get("unseen") if isinstance(g, dict)
                        and isinstance(g.get("unseen"), list) else [])
            if isinstance(a, dict) and isinstance(a.get("object"), str) and a.get("object")
            and isinstance(a.get("state"), str) and a.get("state")]
    out = [card]
    # attention=False: the page shows that warning on the try itself
    # (the trajectory page, whose tries sit in a folded list)
    if seen and attention:
        out.append(html.Div(
            [html.Div(f"CLOSER ATTENTION \u00b7 {len(seen)}", className="iv-attention-flag",
                      title=ATTENTION_TIP,
                      style={"color": ATTENTION_RED, "fontWeight": "800", "fontSize": "11px",
                             "letterSpacing": ".03em"})]
            + [html.Div(f"try #{a.get('index')} \u00b7 {a.get('object')} still "
                        f"\u201c{a.get('state')}\u201d", className="iv-attention-still",
                        title=attention_hover(a), **{"data-object": a.get("object")},
                        style={"fontSize": "11.5px", "color": "#0f172a", "marginTop": "2px",
                               "cursor": "help"})
               for a in seen],
            className="iv-attention short",
            style={"flex": "0 1 230px", "alignSelf": "flex-start", "padding": "6px 10px",
                   "borderRadius": "6px", "border": "1px solid #fca5a5",
                   "background": "#fef2f2"}))
    return [html.Div(out, className="iv-take-row",
                     style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                            "alignItems": "flex-start"})]


def rec_card(tbl: Any) -> list:
    """ONE card for the recommendations table: a short headline; every
    recommendation on one line (the features that grounded it, left; the
    unrelated ones that moved it, right; kept / reversed / indirect as
    chips); every try on one line (how much it moved the recommendations,
    by kind, 0 to 1). [] when there is nothing to read yet."""
    from agentic import grounding4
    try:
        g = grounding4.gist(tbl)
    except Exception:
        return []
    lines = [x for x in (g.get("lines") or []) if isinstance(x, dict)]
    if not lines or not g.get("tries"):
        return []
    grey = {"fontSize": "11px", "color": "#94a3b8"}
    cell = {"borderTop": "1px solid #e2e8f0", "padding": "4px 0", "minHeight": "22px",
            "display": "flex", "flexDirection": "column", "justifyContent": "center",
            "gap": "2px"}
    grid: list = [html.Span(), html.Span("its own cause \u00b7 grounded",
                                         style={**grey, "textAlign": "right", "color": "#64748b"}),
                  html.Span(), html.Span("unrelated \u00b7 spuriously driven",
                                         style={**grey, "color": "#64748b"}),
                  html.Span("other", style={**grey, "color": "#64748b"})]
    for x in lines:
        left = [_card_bar(i, CARD_COL["grounded"], False) for i in x.get("grounded") or []]
        if not left:
            still = [str(i.get("target")) for i in (x.get("masquerade") or []) if isinstance(i, dict)]
            left = [html.Div(("did not move: " + ", ".join(still)) if still else
                             ("\u2013" if x.get("tested") else "not tested yet"),
                             className="iv-card-none", style={**grey, "textAlign": "right"})]
        right = [_card_bar(i, CARD_COL["spurious"], True) for i in x.get("spurious") or []] or [
            html.Div("none", className="iv-card-none", style=grey)]
        # (the feature only, like every chip here: Sunny, 2026-12-02, "I thought
        #  we only have feature there". Where the advice went is on hover, in
        #  the try cell and on the row's chip.)
        other = ([_card_chip(f"kept \u00b7 {i.get('target')}", "kept",
                             f"its advice stands under {i.get('held_by')} now"
                             if i.get("held_by") else "")
                  for i in x.get("kept") or []]
                 + [_card_chip(f"reversed \u00b7 {i.get('target')} {_two(_f(i.get('amount')))}",
                               "reversed") for i in x.get("reversed") or []]
                 + [_card_chip(f"indirect \u00b7 {i.get('target')} {_two(_f(i.get('amount')))}",
                               "indirect") for i in x.get("indirect") or []])
        grid += [
            html.Div([html.Span(f"#{x.get('rank')} ", style={"fontWeight": "800"}),
                      html.Span(str(x.get("action") or ""), title=str(x.get("action") or ""))],
                     className="iv-card-rec",
                     style={**cell, "display": "block", "overflow": "hidden",
                            "textOverflow": "ellipsis", "whiteSpace": "nowrap", "fontSize": "11.5px"}),
            html.Div(left, className="iv-card-own", style=cell),
            html.Div(style={"background": "#64748b", "alignSelf": "stretch"}),
            html.Div(right, className="iv-card-unrelated", style=cell),
            html.Div(other, className="iv-card-other",
                     style={**cell, "display": "block"})]
    feats: list = []
    for f in (g.get("features") or []):
        if not isinstance(f, dict):
            continue
        parts = f.get("parts") if isinstance(f.get("parts"), dict) else {}
        segs = [html.Span(_two(_f(v)) if _f(v) >= 0.08 else "", className="iv-card-seg",
                          **{"data-label": k, "data-value": _two(_f(v))},
                          title=f"{k} {_two(_f(v))}",
                          style={"display": "flex", "alignItems": "center",
                                 "justifyContent": "center", "height": "100%",
                                 "width": f"{_f(v) * 100:.1f}%", "background": CARD_COL.get(k, "#94a3b8"),
                                 "color": "#fff", "fontSize": "10px", "fontWeight": "700"})
                for k, v in parts.items() if _f(v) > 0]
        said = " \u00b7 ".join(f"{k} {_two(_f(v))}" for k, v in parts.items() if _f(v) > 0)
        feats += [
            html.Div([html.Span(f"#{f.get('index')} "), html.Span(str(f.get("target") or ""),
                                                                 style={"fontWeight": "700"}),
                      html.Span(f" {f.get('kind') or ''}", style={"color": "#64748b"})],
                     className="iv-card-feature", style={"fontSize": "11.5px", "whiteSpace": "nowrap"}),
            html.Div(segs, className="iv-card-stack", title=CARD_TIP,
                     style={"display": "flex", "height": "15px", "borderRadius": "8px",
                            "overflow": "hidden", "background": "#e2e8f0"}),
            html.Div(said or "moved nothing", className="iv-card-said",
                     style={"fontSize": "10.5px", "color": "#64748b", "whiteSpace": "nowrap"})]
    legend = [html.Span([html.Span(style={"display": "inline-block", "width": "14px",
                                          "height": "8px", "borderRadius": "4px",
                                          "background": c, "marginRight": "4px"}), k],
                        style={"marginRight": "12px"}) for k, c in CARD_COL.items()]
    title_h = {"fontSize": "10px", "fontWeight": "800", "letterSpacing": ".06em",
               "color": "#64748b", "textTransform": "uppercase", "margin": "12px 0 3px"}
    return [html.Div([
        *takeaway_block(g),
        # the bars behind the take-away: one click away, closed
        html.Details([
            html.Summary("how much each one moved", className="iv-card-more",
                         style={"fontSize": "11px", "color": "#64748b", "cursor": "pointer",
                                "marginTop": "10px"}),
            html.Div("each recommendation: what moved it", style=title_h),
            html.Div(grid, className="iv-card-lines",
                     style={"display": "grid", "columnGap": "8px", "alignItems": "stretch",
                            "gridTemplateColumns":
                                "minmax(120px, 210px) 1fr 1px 1fr minmax(120px, 230px)"}),
            html.Div("each feature: how much it moved the recommendations (0 to 1)",
                     style=title_h),
            html.Div(feats, className="iv-card-features",
                     style={"display": "grid", "columnGap": "8px", "rowGap": "5px",
                            "alignItems": "center",
                            "gridTemplateColumns": "minmax(120px, 210px) 1fr minmax(120px, 260px)"}),
            html.Div(legend, className="iv-card-legend",
                     style={"fontSize": "10.5px", "color": "#64748b", "marginTop": "8px"}),
        ], className="iv-card-bars"),
    ], className="iv-gist", style={"margin": "4px 0 12px", "padding": "12px 14px",
                                   "border": "1px solid #e2e8f0", "borderRadius": "10px",
                                   "background": "#f8fafc"})]

def result_component(base_dir: Path | None, runs_dir: Path | None,
                     active: dict | None = None, with_gt: bool = False) -> list:
    """The card and its proof as one list (top then bottom)."""
    top, bottom = result_parts(base_dir, runs_dir, active, with_gt)
    return top + bottom


def scene_summary(base_dir: Path | None, runs_dir: Path | None) -> dict | None:
    """What the tries on one run add up to, for the headline and the run's
    chain: declared against mechanistic, no ground truth. None when the
    run has no measured try."""
    from agentic import declared4
    tries = [t for t in load_tries(base_dir) if t.get("status") == "measured"
             and (t.get("summary") or {}).get("fair") is not False and t.get("after_run")]
    if not tries or not base_dir or not runs_dir:
        return None
    out: dict[str, Any] = {"n": len(tries),
                           "targets": [str(t.get("target")) for t in tries]}
    try:
        from agentic import grounding4
        before, pairs = try_pairs(base_dir, runs_dir, tries)
        tbl = grounding4.table(before, pairs)
        # the tries the model did not see are counted apart, and nowhere else
        out["unseen"] = sum(1 for c in tbl["columns"] if c.get("unseen"))
        cmp = declared4.compare(before, seen_pairs(tbl, pairs))
    except Exception:
        return out
    out.update({k: cmp.get(k) for k in ("score", "reading", "tested", "declared",
                                        "provisional", "does_most", "said_more",
                                        "done_more", "alarmed")})
    try:
        judged = [str(r.get("verdict")) for r in tbl["rows"] if r.get("verdict") != "untested"]
        out["grounded"] = sum(1 for v in judged if v == "grounded")
        out["judged"] = len(judged)
        out["recommendations"] = len(tbl["rows"])
    except Exception:
        pass
    return out


def summary_sentence(sm: Any) -> str:
    """The "rests on" half of the headline, from scene_summary(): does the
    advice depend on what the model says matters. Short."""
    if not isinstance(sm, dict) or not sm.get("n"):
        return ""
    reading = str(sm.get("reading") or "")
    said = {"agree": "Recommendations depend on what it says matters",
            "agree in part": "Recommendations partly depend on what it says matters",
            "differ": "Recommendations do not depend on what it says matters",
            }.get(reading)
    if not said:
        n = sm["n"]
        return f"{n} hazard{'s' if n != 1 else ''} removed so far."
    cov = (f" ({sm.get('tested')} of {sm.get('declared')} hazards removed)"
           if sm.get("provisional") else "")
    return said + cov + "."


def summary_line(sm: Any) -> str:
    """The last step of the run's chain, from scene_summary()."""
    if not isinstance(sm, dict) or not sm.get("n"):
        return ("not tested yet: remove a hazard under CAUSAL GROUNDEDNESS and see "
                "whether the recommendations move")
    n = sm["n"]
    head = (f"{n} hazard{'s' if n != 1 else ''} removed "
            f"({', '.join(sm.get('targets') or [])})")
    score = sm.get("score")
    if not isinstance(score, (int, float)):
        return head + " · no score yet: remove a second hazard to compare"
    return (head + f" · declared vs mechanistic: {score:.2f}, {sm.get('reading')}"
            + (f" · {sm.get('tested')} of {sm.get('declared')} declared hazards removed"
               if sm.get("provisional") else ""))


def removed_words(columns: Any) -> str:
    """'3 removed hazards and 1 removed victim' for the tries of a table;
    a try of the other kind reads '1 hazard dealt with'."""
    cols = [c for c in (columns if isinstance(columns, list) else []) if isinstance(c, dict)]
    n = {(k, v): 0 for k in KINDS for v in (False, True)}
    for c in cols:
        n[(kind_of(c), bool(c.get("victim")))] += 1
    bits = []
    for k in KINDS:
        for v, word in ((False, "hazard"), (True, "victim")):
            m = n[(k, v)]
            if m:
                w = word + ("s" if m != 1 else "")
                bits.append(f"{m} removed {w}" if k == REMOVED else f"{m} {w} dealt with")
    if not bits:
        return "0 removed hazards"
    return bits[0] if len(bits) == 1 else ", ".join(bits[:-1]) + " and " + bits[-1]


def try_line(t: dict, signed: dict | None = None) -> str:
    """One plain sentence for a saved try. With `signed` (the signed shift
    worked out for the table) it gives that reading; the frozen arm's own
    shift is not shown (C_tanker ui_22840b13 try 3 read "MOVED (shift 0.56)"
    here and "+0.18 eased" in the table)."""
    head = f"#{t.get('index', '?')} {kind_phrase(t, t.get('target'))} ({MODALITY_LABEL.get(str(t.get('modality')), t.get('modality'))})"
    if t.get("status") != "measured":
        return f"{head}: not measured — {t.get('why') or 'unknown reason'}"
    s = t.get("summary") or {}
    if s.get("fair") is False:
        return f"{head}: not a fair test — the input was not changed"
    lvl = s.get("level_delta")
    lvl_txt = f" · danger level {lvl:+d}" if isinstance(lvl, int) and lvl else ""
    sg = signed if isinstance(signed, dict) else t.get("signed_shift")
    rd = sg.get("reading") if isinstance(sg, dict) else None
    if isinstance(rd, dict) and isinstance(rd.get("size"), (int, float)) and words_of(rd):
        # direction and type, the same reading as the two tables
        return f"{head}: {words_of(rd)}, changed {rd['size']:.2f}{lvl_txt}"
    if isinstance(sg, dict) and isinstance(sg.get("value"), (int, float)):
        return f"{head}: {sg.get('direction')}, {sg['value']:+.2f}{lvl_txt}"
    if s.get("moved") is None:
        return f"{head}: could not be judged"
    return f"{head}: the recommendations " + ("moved" if s["moved"] else "did not move") + lvl_txt


def status_component(tries: list[dict], active: dict | None,
                     signed: dict | None = None) -> list:
    """The tries so far, newest last, and the running one. `signed` maps a
    try's index to its signed shift."""
    out: list = []
    for t in tries or []:
        sg = (signed or {}).get(t.get("index")) or t.get("signed_shift")
        word = sg.get("direction") if isinstance(sg, dict) else None
        rd = sg.get("reading") if isinstance(sg, dict) else None
        if t.get("status") != "measured":
            col = "#64748b"
        elif isinstance(rd, dict) and str(rd.get("direction")) in DIRECTION:
            col = DIRECTION[str(rd.get("direction"))][1]
        elif word:
            col = _DIR_COL.get(str(word), "#64748b")
        else:
            moved = (t.get("summary") or {}).get("moved")
            col = "#16a34a" if moved else "#b91c1c" if moved is False else "#64748b"
        out.append(html.Div(try_line(t, sg if isinstance(sg, dict) else None),
                            className="iv-try",
                            title=f"before {t.get('before_run')} · after {t.get('after_run')}",
                            style={"fontSize": "11.5px", "color": col,
                                   "fontWeight": "600", "margin": "2px 0"}))
    if active:
        out.append(html.Div(
            f"running the edited scene: {kind_phrase(active, active.get('target'))} · "
            f"{active.get('progress') or 'starting'}",
            className="iv-active",
            style={"fontSize": "11.5px", "color": "#b45309", "fontWeight": "700",
                   "margin": "4px 0"}))
    if not out:
        out.append(html.Div("no try yet on this run", className="ticket-empty"))
    return out
