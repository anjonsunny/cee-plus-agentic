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
def plain_name(info: Any, oid: Any) -> str:
    """'the rubble' for rubble_1; 'the tree (large green trees on the left
    side of the scene)' when the scene has two trees: an id means nothing
    to an edit model, and a label alone does not say which one."""
    objs = _objects(info)
    o = objs.get(str(oid))
    if o is None:
        return str(oid or "").replace("_", " ").strip() or "the object"
    label = str(o.get("label") or oid).replace("_", " ").strip()
    twins = [k for k, v in objs.items() if str(v.get("label") or "") == str(o.get("label") or "")]
    desc = " ".join(str(o.get("description") or "").split())
    return f"the {label}" + (f" ({desc})" if len(twins) > 1 and desc else "")


def edit_line(info: Any, pick: Any) -> str:
    """The one line the edit model gets for a pick. "" when it has none."""
    pick = _dict(pick)
    if not str(pick.get("target") or ""):
        return ""
    return REMOVE_LINE.format(thing=plain_name(info, pick["target"]))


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


def picks(info: Any, stage4_picks: Any = None) -> list[dict]:
    """Up to three picks, each a different thing, each REMOVED:
    [{"why", "target", "kind", "follow": None}]. The top hazard of the
    recommendations' graph, the top hazard of the model's own graph (the
    next one down when it is the same thing), and one unrelated thing. A
    backdrop (a whole building) is passed over for the next hazard.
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
                if hz not in can or hz in used or _area_share(info, hz) > BACKDROP:
                    continue
                out.append({"why": why, "target": hz, "kind": uiv.REMOVED, "follow": None})
                # hazards the model called one and the same count as one thing
                used |= set(uiv.pick_unit(info, hz)) | {hz}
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


def edit_command(image: Any, line: str, out: Any, size: tuple[int, int]) -> list[str]:
    return [MFLUX_BIN, "--model", EDIT_MODEL, "--base-model", EDIT_BASE,
            "--image-paths", str(image), "--prompt", line,
            "--width", str(size[0]), "--height", str(size[1]),
            "--steps", str(EDIT_STEPS), "--seed", str(EDIT_SEED), "--output", str(out)]


def make_edit(image: Path, line: str, out: Path,
              run: Callable[..., Any] | None = None) -> str:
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
        done = (run or subprocess.run)(edit_command(image, line, raw, edit_size(*size)),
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
               say: Callable[[str], None] = print) -> list[dict]:
    """Make the picture and the caption of every pick and write plan.json.
    An item that failed keeps its reason and is not run later."""
    items = []
    d = plan_dir(info["run"], edits_dir)
    for n, p in enumerate(picks(info), 1):
        line = edit_line(info, p)
        one = {**p, "n": n, "edit_line": line, "status": "ready"}
        out = d / f"{n}__{p['target']}.png"
        say(f"{n}. {p['why']}: {p['target']} · {line}")
        why = "no edit line for this pick" if not line else \
            make_edit(Path(info["image"]), line, out, run=run)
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
            say(f"   caption: {one['caption']}")
        items.append(one)
    save_plan(info["run"], items, edits_dir)
    return items


# ── stage 2: the after runs ─────────────────────────────────────────────
def auto_note(item: Any) -> dict:
    """What an auto try keeps about how it was made."""
    item = _dict(item)
    return {"why": item.get("why"),
            "edit_line": item.get("edit_line"),
            "caption_prompt": item.get("caption_prompt"),
            "edit_model": Path(EDIT_MODEL).name, "steps": EDIT_STEPS, "seed": EDIT_SEED}


def stage_run(run: str, edits_dir: Path | None = None,
              say: Callable[[str], None] = print, wait: float = 10.0) -> list[dict]:
    """Start the after run of every ready item, one after the other, through
    the same code a hand try uses, and wait for each to be measured."""
    import threading

    from agentic import ui
    items = load_plan(run, edits_dir)
    base = RUNS_DIR / run / "events.jsonl"
    if not items or not base.exists():
        say("nothing to run: make the edits first (--edit)")
        return items
    run_id = ui.start_replay(str(base))
    for one in items:
        if one.get("status") != "ready":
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
                          one.get("follow"), None,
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
STATUS_WORD = {"ready": "edited, not run yet", "running": "running", "done": "run, saved as a try",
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


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("--")]
    if not args or not ({"--edit", "--run", "--picks"} & set(argv)):
        print(__doc__)
        return 2
    run = args[0]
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
