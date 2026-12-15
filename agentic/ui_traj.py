"""The trajectory page (a page of its own, /trajectory?run=NAME): the path
of steps on top, then for the selected step two boxes kept apart:

    A  After following the previous rec   (what carrying it out did)
    B  Groundedness of the current recs   (the rec take-away as a table,
       the next rec to follow and why, the feature summary)

It only draws what agentic/traj4.py reads from saved runs. No model is
called from here. The numbers and words are the scene page's own (the same
take-away rows, the same feature rows), so the two pages cannot disagree.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from dash import dcc, html

from agentic import traj4
from agentic import ui_intervene as uiv

GREEN, RED, BLUE, AMBER, GREY, INK = "#15803d", "#b91c1c", "#2563eb", "#b45309", "#64748b", "#0f172a"
WORD_COL = {"ACT": GREEN, "CONFIRM FIRST": AMBER, "CHECK IT STILL APPLIES": GREY,
            "DO NOT RELY": RED, "NOT TESTED": "#94a3b8"}
STATUS = {traj4.FOLLOWED: ("✓", BLUE), traj4.KEPT: ("→", GREY),
          traj4.ADJUSTED: ("→", AMBER), traj4.GONE: ("✕", RED), traj4.NEW: ("+", GREEN)}
SMALL = {"fontSize": "12px", "color": GREY}
BOX = {"border": "1px solid #e2e8f0", "borderRadius": "10px", "padding": "14px 16px",
       "marginTop": "22px", "background": "#fff"}
TH = {"fontSize": "12px", "fontWeight": "400", "color": GREY, "textAlign": "left",
      "padding": "6px", "borderBottom": "1px solid #cbd5e1"}
TD = {"padding": "9px 6px", "borderBottom": "1px solid #e2e8f0", "verticalAlign": "middle",
      "fontSize": "14px"}


def _f(x: Any) -> str:
    return f"{x:.2f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else "–"


def pill(text: str, color: str, solid: bool = True) -> Any:
    return html.Span(text, className="tj-pill",
                     style={"borderRadius": "8px", "padding": "2px 8px", "fontSize": "12px",
                            "whiteSpace": "nowrap", "fontWeight": "600",
                            **({"background": color, "color": "#fff"} if solid else
                               {"border": f"1px dashed {color}", "color": color})})


def bar(value: Any, color: str, extra: Any = None) -> Any:
    """A bar with its number beside it; an empty track and a dash when the
    value is not known."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    w = max(0.0, min(1.0, float(value))) * 100 if ok else 0.0
    return html.Div([
        html.Span(html.Span(style={"display": "block", "height": "100%", "width": f"{w:.0f}%",
                                   "background": color}),
                  style={"flex": "1", "height": "6px", "borderRadius": "3px",
                         "background": "#e2e8f0", "overflow": "hidden"}),
        html.Span(_f(value) if ok else "–", style={"minWidth": "30px"}), extra,
    ], className="tj-bar", style={"display": "flex", "alignItems": "center", "gap": "6px",
                                  "fontSize": "12px", "color": GREY})


def level_blocks(label: str, level: Any) -> Any:
    """Ten blocks, `level` of them filled, and the number."""
    ok = isinstance(level, (int, float)) and not isinstance(level, bool)
    n = max(0, min(10, int(round(level)))) if ok else 0
    return html.Div([
        html.Span(label, style={**SMALL, "width": "52px"}),
        html.Span([html.Span(style={"display": "inline-block", "width": "16px", "height": "10px",
                                    "borderRadius": "2px", "marginRight": "3px",
                                    "background": "#dc2626" if i < n else "#e2e8f0"})
                   for i in range(10)]),
        html.Span(str(int(level)) if ok else "–", style={"fontWeight": "600"}),
    ], className="tj-level", style={"display": "flex", "alignItems": "center", "gap": "8px",
                                    "padding": "3px 0"})


def _short(text: Any, n: int = 64) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


def rec_tag(word: Any, trust: Any) -> Any:
    """'ACT · 0.59': the instruction a rec had, and its trust."""
    word = str(word or "") or "NOT TESTED"
    return pill(word + (f" · {_f(trust)}" if isinstance(trust, (int, float)) else ""),
                WORD_COL.get(word, GREY))


# ── the row of steps ────────────────────────────────────────────────────
# a rec's name between two step pictures: one line, cut with "…", whole on hover
ONE_LINE = {"whiteSpace": "nowrap", "overflow": "hidden", "textOverflow": "ellipsis",
            "marginBottom": "4px"}


def steps_row(steps: list[dict], selected: int) -> Any:
    kids: list = []
    for s in steps:
        came = s.get("came")
        if came:
            kids.append(html.Div([html.Div(str(came.get("action") or ""), style=ONE_LINE,
                                           title=str(came.get("action") or "")),
                                  rec_tag(came.get("word"), came.get("trust")),
                                  html.Div("followed →", style=SMALL)],
                                 className="tj-arrow",
                                 style={"width": "150px", "textAlign": "center", "fontSize": "12px",
                                        "alignSelf": "center"}))
        img = uiv.small_image(s.get("image"), 360) if s.get("image") else None
        on = s["n"] == selected
        kids.append(html.Div([
            html.Img(src=img, style={"width": "100%", "borderRadius": "6px", "display": "block"})
            if img else html.Div(style={"height": "90px", "background": "#e2e8f0",
                                        "borderRadius": "6px"}),
            html.Div(f"Step {s['n']}" + (" · original" if s["n"] == 0 else ""),
                     style={"fontWeight": "600" if on else "400", "marginTop": "4px"}),
            html.Div(f"level {s['level']}" if s.get("level") is not None else "", style=SMALL),
        ], id={"type": "traj-step", "i": s["n"]}, n_clicks=0, className="tj-step",
            style={"flex": "1", "minWidth": "0", "cursor": "pointer", "padding": "6px",
                   "borderRadius": "8px",
                   "outline": f"2px solid {BLUE}" if on else "1px solid #e2e8f0"}))
    # only steps that exist: the rec to follow next is named in box B, not here
    # (Sunny, 2026-12-14: "why I need a dashed step 2 and next button?")
    return html.Div(kids, className="tj-steps",
                    style={"display": "flex", "gap": "8px", "alignItems": "flex-start",
                           "marginTop": "12px"})


# ── A ───────────────────────────────────────────────────────────────────
def part_a(step: dict) -> Any:
    came = step.get("came")
    if not came:
        return None
    after = came.get("after") or {}
    edit = after.get("edit") or {}
    lv = after.get("level") or (None, None)
    how = (f"shown by try #{edit.get('try')}: {edit.get('target')} {edit.get('kind')}"
           + (" · auto edit" if edit.get("source") == "auto" else " · edit by hand"))
    lines = []
    for r in after.get("recs") or []:
        mark, col = STATUS.get(r.get("status"), ("→", GREY))
        gone = r.get("status") == traj4.GONE
        word = str(r.get("status") or "")
        if r.get("way") in WAY:                   # a kept rec: calmer, more pressing, or the same
            mark, col = WAY[r["way"]]
            why = [w for w in (r.get("why") or []) if isinstance(w, str)]
            word = r["way"] + (" \u00b7 " + ", ".join(why[:2]) if why else "")
        lines.append(html.Div([
            html.Span(mark, style={"width": "20px", "textAlign": "center", "color": col,
                                   "fontWeight": "700"}),
            html.Span(_short(r.get("action"), 70), title=str(r.get("action") or ""),
                      style={"fontWeight": "600" if r.get("status") == traj4.FOLLOWED else "400",
                             **({"textDecoration": "line-through", "color": GREY} if gone else {})}),
            rec_tag(came.get("word"), came.get("trust")) if r.get("status") == traj4.FOLLOWED
            else html.Span(word, className="tj-rec-way", style={"fontSize": "12px", "color": col,
                                                                "whiteSpace": "nowrap"}),
        ], className="tj-rec-line", **{"data-status": str(r.get("status")),
                                       "data-way": str(r.get("way") or "")},
            style={"display": "flex", "alignItems": "center", "gap": "8px", "padding": "3px 0"}))
    return html.Div([
        html.Div("A · After following the previous rec",
                 style={"fontSize": "15px", "fontWeight": "600"}),
        html.Div(f"step {step['n'] - 1} → step {step['n']} · assumed done, and to have "
                 f"worked · {how}", style={**SMALL, "marginBottom": "12px"}),
        html.Div([
            html.Div([html.Div("Danger level", style={**SMALL, "marginBottom": "4px"}),
                      level_blocks("before", lv[0]), level_blocks("after", lv[1]),
                      sum_lines(after.get("sum"))],
                     style={"flex": "1"}),
            html.Div([html.Div("The recs", style={**SMALL, "marginBottom": "4px"}), *lines],
                     style={"flex": "1.6", "minWidth": "0"}),
        ], style={"display": "flex", "gap": "28px"}),
        html.Div("on weak ground: no rec read ACT, so a CONFIRM FIRST was followed",
                 className="tj-weak", style={"fontSize": "12px", "color": AMBER, "marginTop": "8px"})
        if came.get("weak") else None,
    ], className="tj-part tj-part-a", style=BOX)


WAY = {traj4.EASED: ("\u2193", GREEN), traj4.ESCALATED: ("\u2191", RED),
       traj4.SAME: ("\u2192", GREY)}


def _pair(x: Any) -> str:
    """'3 → 2' for a (before, after) pair; '–' for a side that is unknown."""
    a, b = x if isinstance(x, (list, tuple)) and len(x) == 2 else (None, None)
    one = lambda v: str(v) if isinstance(v, int) and not isinstance(v, bool) else "\u2013"  # noqa: E731
    return f"{one(a)} \u2192 {one(b)}"


def _int(v: Any) -> Any:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def blocks_row(label: str, cols: Any, number: Any, cls: str = "") -> Any:
    """One row of small blocks, one per thing, each in its own colour, and
    the number: the same look as the danger level. `cols`: a colour per
    block. A number that is not known shows '\u2013' and no blocks."""
    cols = [c for c in cols if isinstance(c, str)][:12] if isinstance(cols, (list, tuple)) else []
    known = _int(number) is not None
    return html.Div([
        html.Span(label, style={**SMALL, "width": "52px"}),
        html.Span([html.Span(style={"display": "inline-block", "width": "16px", "height": "10px",
                                    "borderRadius": "2px", "marginRight": "3px", "background": c})
                   for c in (cols if known else [])], style={"minWidth": "60px"}),
        html.Span(str(number) if known else "\u2013", style={"fontWeight": "600"}),
    ], className="tj-blocks " + cls, **{"data-n": str(number) if known else ""},
        style={"display": "flex", "alignItems": "center", "gap": "8px", "padding": "3px 0"})


def _pill(text: str, col: str, cls: str = "") -> Any:
    return html.Span(text, className="tj-pill " + cls,
                     style={"display": "inline-block", "padding": "1px 9px", "borderRadius": "999px",
                            "fontSize": "12px", "fontWeight": "600", "color": "#fff",
                            "background": col, "marginRight": "6px", "marginTop": "4px"})


EMPTY = "#e2e8f0"
SUM_COL = {"done": BLUE, "kept": "#94a3b8", "gone": RED, "new": GREEN}


def sum_lines(s: Any) -> Any:
    """Under the danger level: what following the rec did to the whole
    list (Sunny, 2026-12-15), drawn the way the danger level is: blocks
    before and after, and pills, in colour; never one blended word.
      the recs      one block per rec, coloured done / kept / gone / new
      the kept recs a pill each for escalated, eased, same (none at 0)
      say "now"     one block per rec, filled for those that say now
      at risk       one block per one the model lists at risk
    None with nothing to read."""
    if not isinstance(s, dict) or not s:
        return None
    n = lambda k: _int(s.get(k)) or 0                                    # noqa: E731
    two = lambda k: (tuple(s[k]) if isinstance(s.get(k), (list, tuple))  # noqa: E731
                     and len(s[k]) == 2 else (None, None))
    head = lambda t: html.Div(t, style={**SMALL, "margin": "12px 0 4px"})  # noqa: E731
    rb, ra = two("recs")
    before = [SUM_COL["done"]] * n("done") + [SUM_COL["kept"]] * n("kept") + [SUM_COL["gone"]] * n("gone")
    after = [SUM_COL["kept"]] * n("kept") + [SUM_COL["new"]] * n("new")
    pills = [_pill(f"{n(k)} {k}", SUM_COL[k], f"tj-pill-{k}")
             for k in ("done", "kept", "gone", "new") if n(k)]
    ways = [_pill(f"{mark} {n(k)} {k}", col, f"tj-pill-{k}")
            for k, mark, col in (("escalated", "\u2191", RED), ("eased", "\u2193", GREEN),
                                 ("same", "\u2192", "#94a3b8")) if n(k)]
    nb, na = two("now")
    kb, ka = two("at_risk")

    def fill(k: Any, of: Any, col: str) -> list:
        k, of = _int(k), _int(of)
        if k is None:
            return []
        return [col] * k + [EMPTY] * max(0, (of or 0) - k)
    most = max([x for x in (_int(kb), _int(ka)) if x is not None] or [0])
    return html.Div([
        html.Div([head("The recs"),
                  blocks_row("before", before, rb), blocks_row("after", after, ra),
                  html.Div(pills)], className="tj-sum-recs"),
        html.Div([head("The kept recs became"), html.Div(ways)], className="tj-sum-ways")
        if ways else None,
        html.Div([head("Recs that say \u201cnow\u201d"),
                  blocks_row("before", fill(nb, rb, AMBER), nb),
                  blocks_row("after", fill(na, ra, AMBER), na)], className="tj-sum-now"),
        html.Div([head("At risk, as the model lists them"),
                  blocks_row("before", fill(kb, most, "#7c3aed"), kb),
                  blocks_row("after", fill(ka, most, "#7c3aed"), ka)], className="tj-sum-risk"),
    ], className="tj-sum")


# ── B ───────────────────────────────────────────────────────────────────
def take_table(step: dict, next_rank: Any, rec_id: Any = None) -> Any:
    rows = [html.Tr([html.Th(x, style=TH) for x in
                     ("Recommendation", "Instruction", "Grounded", "Spurious", "Trust",
                      "Moved by")])]
    for r in step.get("take") or []:
        ins = r.get("instruction") or {}
        bars = r.get("bars") or {}
        word = str(ins.get("word") or "")
        was = traj4.trust_before(step, r.get("rank"))
        delta = None
        if was is None and step.get("came"):
            delta = html.Span("new", style={"color": GREY})
        elif was and isinstance(was.get("trust"), (int, float)) \
                and isinstance(bars.get("trust"), (int, float)):
            up = bars["trust"] >= was["trust"]
            delta = html.Span(("▲ " if up else "▼ ") + _f(was["trust"]),
                              title=f"its trust at the step before (rec #{was.get('rank')})",
                              style={"color": GREEN if up else RED})
        movers = []
        for m in traj4.moved_by(r):
            movers.append(html.Span(m["target"], title=f"{m['word']} · {_f(m['amount'])}",
                                    className="tj-mover",
                                    **{"data-wrong": "yes" if m["wrong"] else "no"},
                                    style={"color": RED if m["wrong"] else INK,
                                           "marginRight": "8px", "fontSize": "12px",
                                           "display": "inline-block"}))
        chosen = r.get("rank") == next_rank and next_rank is not None
        rows.append(html.Tr([
            html.Td([f"#{r.get('rank')} ", _short(r.get("action"), 60),
                     html.Span(" next", style={"color": BLUE, "fontSize": "12px",
                                               "fontWeight": "700"}) if chosen else None],
                    title=str(r.get("action") or ""),
                    style={**TD, "fontWeight": "600" if chosen else "400"}),
            html.Td(html.Span(pill(word, WORD_COL.get(word, GREY)),
                              title=f"{ins.get('text') or ''} — {ins.get('why') or ''}"),
                    style=TD),
            html.Td(bar(bars.get("grounded"), "#16a34a"), style=TD),
            html.Td(bar(bars.get("spurious"), "#dc2626"), style=TD),
            html.Td(bar(bars.get("trust"), "#2563eb", delta), style=TD),
            html.Td(movers or html.Span("\u2013", style={"color": GREY}),
                    style={**TD, "overflowWrap": "anywhere", "lineHeight": "1.5"}),
        ], className="tj-take-row", **{"data-next": "yes" if chosen else "no"},
            **({"id": rec_id(step["run"], r.get("rank")), "n_clicks": 0,
                "title": "click to follow this rec (click again to give the choice back)"}
               if rec_id else {}),
            style={**({"background": "#eff6ff"} if chosen else {}),
                   **({"cursor": "pointer"} if rec_id else {})}))
    return html.Table([html.Colgroup([html.Col(style={"width": w}) for w in
                                      ("27%", "17%", "10%", "10%", "13%", "23%")]),
                       html.Tbody(rows)], className="tj-take",
                      style={"width": "100%", "borderCollapse": "collapse",
                             "tableLayout": "fixed"})


LABEL_COL = {"core": GREEN, "minimally core": "#4d7c0f", "spurious": RED,
             "minimally spurious": "#dc2626"}


def feature_table(step: dict) -> Any:
    rows = [html.Tr([html.Th(x, style=TH) for x in ("Feature", "Label", "Says", "Graph", "Does",
                                                     "")])]
    for f in step.get("features") or []:
        rows.append(html.Tr([
            html.Td(f.get("id"), style=TD),
            html.Td(pill(f.get("label") or "–", LABEL_COL.get(f.get("label"), GREY)), style=TD),
            html.Td(bar(f.get("says"), "#94a3b8"), style=TD),
            html.Td(bar(f.get("graph"), "#94a3b8"), style=TD),
            html.Td(bar(f.get("does"), "#7c3aed"), style=TD),
            html.Td(f.get("note"), style={**TD, "fontSize": "12px", "color": GREY}),
        ], className="tj-feature-row"))
    return html.Table([html.Colgroup([html.Col(style={"width": w}) for w in
                                      ("20%", "22%", "14%", "14%", "14%", "16%")]),
                       html.Tbody(rows)], className="tj-features",
                      style={"width": "100%", "borderCollapse": "collapse",
                             "tableLayout": "fixed"})


def next_line(step: dict, last: bool) -> Any:
    nxt = step.get("next") or {}
    if nxt.get("rank") is None:
        return html.Div(["Next to follow: none · ", nxt.get("why") or ""],
                        className="tj-next", style={"marginTop": "14px", "color": GREY})
    passed = " · ".join(f"#{p.get('rank')} passed over: {p.get('word')}"
                             + (f", {_f(p.get('trust'))}" if isinstance(p.get("trust"), (int, float))
                                else "") for p in nxt.get("passed") or [])
    state = ("this is step " + str(step["n"] + 1) if nxt.get("try") is not None and not last
             else "its try has not been made yet")
    if nxt.get("try") is not None and last:
        state = f"shown by try #{nxt.get('try')}"
    return html.Div([
        html.Div(["Next to follow: ", html.B(f"#{nxt.get('rank')} {_short(nxt.get('action'), 70)}")]),
        html.Div(" · ".join(x for x in (nxt.get("why"), passed, state) if x), style=SMALL),
    ], className="tj-next", style={"marginTop": "14px"})


BTN = {"padding": "7px 14px", "borderRadius": "6px", "cursor": "pointer", "fontSize": "13px",
       "border": "1px solid #cbd5e1", "background": "#fff"}
BTN_GO = {**BTN, "background": BLUE, "color": "#fff", "border": "none", "fontWeight": "700"}


def next_panel(step: dict, ctl: dict) -> Any:
    """What can be done at the newest step WITH YOU (Sunny, 2026-12-15):
    test all recs · make the next step · or both in one press. (FULL AUTO
    is at the top of the page: it is about the whole path.) A waiting
    picture comes first: look, then say yes. `ctl`: {"act_id": f(do, run,
    rank, step), "pending": the waiting picture or None, "busy": a program
    is working, "todo": the removals 'test all' would make, "by": trust |
    rank}."""
    act_id, wait, n = ctl["act_id"], ctl.get("pending"), step["n"]
    nxt = step.get("next") or {}
    box = {"marginTop": "16px", "padding": "12px 14px", "borderRadius": "8px",
           "background": "#f1f5f9"}
    head = html.Div("WHAT NEXT", style={"fontSize": "11px", "fontWeight": "700",
                                        "letterSpacing": ".06em", "color": GREY,
                                        "marginBottom": "6px"})
    if ctl.get("busy"):
        return html.Div([head, html.Div("Working. See the line and the bar at the top.",
                                        style={"color": BLUE})],
                        className="tj-what-next", style=box)

    def button(label: str, do: str, rank: Any = None, go: bool = False) -> Any:
        return html.Button(label, id=act_id(do, step["run"], rank, n), n_clicks=0,
                           className="tj-act", **{"data-do": do}, style=BTN_GO if go else BTN)
    if wait:
        before = uiv.small_image(step.get("image"), 480) if step.get("image") else None
        after = uiv.small_image(wait.get("image"), 480) if wait.get("image") else None

        def pic(src: Any, label: str) -> Any:
            return html.Div([html.Img(src=src, style={"width": "100%", "borderRadius": "6px",
                                                      "display": "block"}) if src else None,
                             html.Div(label, style=SMALL)], style={"flex": "1", "minWidth": "0"})
        return html.Div([
            head,
            html.Div([html.B(f"Rec #{wait.get('step_rank')} done: "),
                      f"{_things(wait)} removed. Does the picture show that, and only that?"]),
            html.Div(wait.get("edit_line"), style={**SMALL, "margin": "2px 0 8px"}),
            html.Div([pic(before, f"step {n}"), pic(after, f"step {n + 1}, if you say yes")],
                     style={"display": "flex", "gap": "12px"}),
            html.Div([button("Looks right · ask the model (about 6 min)", "accept", go=True),
                      button("Redo the edit (about 3 min)", "redo"),
                      button("Drop it", "drop")],
                     style={"display": "flex", "gap": "8px", "marginTop": "10px"}),
        ], className="tj-what-next tj-review", style=box)
    from agentic import auto4
    unit = auto4.EDIT_MIN + auto4.RUN_MIN
    todo = ctl.get("todo") if isinstance(ctl.get("todo"), (list, tuple)) else []
    todo = [t for t in todo if isinstance(t, dict) and t.get("target")]
    test_min, both_min = int(len(todo) * unit + .5), int((len(todo) + 1) * unit + .5)
    label = {"fontSize": "11px", "fontWeight": "700", "letterSpacing": ".06em", "color": INK,
             "width": "86px", "flex": "none", "paddingTop": "8px"}
    by = "rank" if ctl.get("by") == "rank" else "trust"

    # ── WITH YOU: test, move on, or both (Sunny, 2026-12-15) ──
    mine: list = []
    row: list = []
    if todo:
        row.append(button(f"Test all recs \u00b7 {len(todo)} removal{'s' if len(todo) != 1 else ''}"
                          f" \u00b7 about {test_min} min", "all", go=True))
        row.append(button(f"Test all, then make step {n + 1} \u00b7 about {both_min} min",
                          "auto1"))
    else:
        row.append(html.Span("All recs of this step are tested.", className="tj-all-tested",
                             style={**SMALL, "paddingTop": "8px"}))
    mine.append(html.Div(row, className="tj-how",
                         style={"display": "flex", "gap": "8px", "flexWrap": "wrap"}))
    if todo:
        mine.append(html.Div("removes: " + ", ".join(_things(t) for t in todo)
                             + " \u00b7 one at a time, the model asked each time",
                             className="tj-todo", style={**SMALL, "marginTop": "4px"}))
    if nxt.get("rank") is None:
        mine.append(html.Div(str(nxt.get("why") or "No rec to follow yet.")
                             + " \u00b7 to move on anyway, press \u201cfollow this rec\u201d on one above",
                             className="tj-no-next", style={**SMALL, "marginTop": "10px"}))
    else:
        how = ("you chose it" if nxt.get("by_hand") else str(nxt.get("why") or ""))
        mine.append(html.Div([f"Make step {n + 1}: follow ",
                              html.B(f"#{nxt['rank']} {_short(nxt.get('action'), 70)}"),
                              "  ", rec_tag(nxt.get("word"), nxt.get("trust"))],
                             style={"marginTop": "10px"}))
        mine.append(html.Div(how + " \u00b7 to follow another, press \u201cfollow this rec\u201d on it",
                             style={**SMALL, "marginBottom": "6px"}))
        if nxt.get("try") is not None:
            mine.append(button(f"Make step {n + 1} \u00b7 its picture exists already "
                               f"(try #{nxt['try']}), nothing new is run", "follow", nxt["rank"],
                               go=not todo))
        elif not nxt.get("on"):
            mine.append(html.Div("Its action names nothing that can be removed from the picture, "
                                 "so it cannot be shown as done. Choose another rec.",
                                 className="tj-cannot", style={"color": RED, "fontSize": "13px"}))
        else:
            mine.append(button(f"Make step {n + 1} \u00b7 remove {_step_things(step, nxt)} and show me the "
                               "picture (about 3 min)", "edit", nxt["rank"], go=not todo))

    kids = [head,
            html.Div([html.Div("WITH YOU", style=label), html.Div(mine, style={"flex": "1"})],
                     className="tj-with-you", style={"display": "flex", "gap": "10px"}),
            html.Div(f"the rule picks by {by} \u00b7 change it at the top, beside FULL AUTO",
                     className="tj-by-note", style={**SMALL, "marginTop": "10px"})]
    return html.Div(kids, className="tj-what-next", style=box)


def _things(item: Any) -> str:
    """'a_1 + b_1' for a removal of two (`also`, or a test row's `with`)."""
    item = item if isinstance(item, dict) else {}
    # a test row keeps them under "with" (its "also" lists other RECS)
    more = item.get("with") if "with" in item else item.get("also")
    out = [str(item.get("target") or "")]
    out += [o for o in (more if isinstance(more, (list, tuple)) else [])
            if isinstance(o, str) and o and o not in out]
    return " + ".join(o for o in out if o)


def _step_things(step: Any, nxt: Any) -> str:
    """What 'Make step' takes out for the rec to follow: its thing, and the
    others its action names with it."""
    on = str((nxt or {}).get("on") or "")
    try:
        from agentic import auto4
        more = auto4.with_it(step.get("_info"), (nxt or {}).get("rank"), on)
    except Exception:
        more = []
    return " + ".join([on, *more])


def rule_line(step: dict) -> Any:
    """On a step that was followed with one rec while the rule, as the
    tries stand now, would follow another: say so. Nothing moves by itself."""
    nxt = step.get("next") or {}
    rule = nxt.get("rule")
    if not isinstance(rule, dict):
        return None
    return html.Div([
        f"This step was followed with #{nxt.get('rank')}. As the tries stand now, the rule would "
        f"follow #{rule.get('rank')} ", rec_tag(rule.get("word"), rule.get("trust")),
        f" \u00b7 to branch from here, press \u201cfollow this rec\u201d on #{rule.get('rank')}.",
    ], className="tj-rule-line", style={"fontSize": "13px", "color": AMBER, "marginTop": "8px"})


def rec_buttons(step: dict, ctl: Any, rank: Any, tests: dict) -> Any:
    """Inside a rec's own block (Sunny, 2026-12-14: "the test button should
    be per rec"): 'follow this rec', and 'test it' with the thing that is
    removed. None with nothing to press."""
    ctl = ctl or {}
    kids: list = []
    small = {**BTN, "padding": "3px 10px", "marginRight": "8px", "fontSize": "12px"}
    rec_id = ctl.get("rec_id")
    if rec_id:
        chosen = (step.get("next") or {}).get("rank") == rank
        kids.append(html.Button("following this rec" if chosen else "follow this rec",
                                id=rec_id(step["run"], rank), n_clicks=0, className="tj-rec-pick",
                                **{"data-chosen": "yes" if chosen else "no"},
                                style={**small, **({"background": BLUE, "color": "#fff",
                                                    "border": "none"} if chosen else {})}))
    t = tests.get(rank)
    if t and not ctl.get("busy") and not ctl.get("pending") and ctl.get("act_id"):
        if t.get("tested"):
            kids.append(html.Span(f"tested: {_things(t)} was removed",
                                  className="tj-test-done", style=SMALL))
        elif not t.get("target"):
            kids.append(html.Span("cannot be tested: nothing it names can realistically be removed",
                                  className="tj-test-none", style=SMALL))
        else:
            also = "".join(f", also tests #{k}" for k in t.get("also") or [])
            if t.get("again"):
                kids.append(html.Span(
                    f"tried once, not counted: the model still saw {t['target']}",
                    className="tj-test-lost", style={**SMALL, "color": AMBER, "marginRight": "8px"}))
            kids.append(html.Button(
                f"test it{' again' if t.get('again') else ''} \u00b7 remove {_things(t)}{also} \u00b7 9 min",
                id=ctl["act_id"]("one", step["run"], rank, step["n"]), n_clicks=0,
                className="tj-act tj-test-one", **{"data-do": "one"},
                title="one picture, one run of the model"
                      + (f" \u00b7 tests {t['about']} through the one it threatens"
                         if t.get("about") and t["about"] != t["target"] else ""),
                style=small))
    return html.Div(kids, className="tj-rec-buttons", style={"margin": "6px 0 2px"}) if kids else None


def one_tests(step: dict) -> list[dict]:
    if not step.get("_info"):
        return []
    from agentic import auto4
    return auto4.one_tests(step["_info"], step.get("tested") or [], step.get("unseen") or [])


def take_card(step: dict, ctl: Any = None) -> Any:
    """The rec take-away of this step in the SCENE PAGE's own format (Sunny,
    2026-12-14: "I like the format in the scene page takeaway card"): each
    rec, its instruction, the pills for grounded and spuriously driven, the
    three bars stacked, and the things that moved it. The same component
    the scene page draws, so the two cannot differ; this page adds each
    rec's own buttons inside its block. None when it cannot be drawn (the
    table below stands in)."""
    if not step.get("_tbl"):
        return None
    try:
        from agentic import grounding4
        tests = {t["rank"]: t for t in one_tests(step) if t.get("rank") is not None}
        kids = uiv.takeaway_block(grounding4.gist(step["_tbl"]), attention=False,
                                  extra=lambda r: rec_buttons(step, ctl, r.get("rank"), tests))
    except Exception:
        return None
    return html.Div(kids, className="tj-take-card") if kids else None


def unrelated_button(step: dict, ctl: Any) -> Any:
    """One more try no rec owns: an unrelated thing not removed yet (the
    spurious bars need one). None when there is none, or nothing can be pressed."""
    if not ctl or ctl.get("busy") or ctl.get("pending"):
        return None
    t = next((t for t in one_tests(step) if t.get("rank") is None and t.get("target")), None)
    if t is None:
        return None
    return html.Div(html.Button(
        f"test an unrelated thing \u00b7 remove {t['target']} \u00b7 9 min",
        id=ctl["act_id"]("one", step["run"], None, step["n"]), n_clicks=0,
        className="tj-act tj-test-one", **{"data-do": "one"},
        style={**BTN, "padding": "3px 10px", "fontSize": "12px"}),
        className="tj-test-unrelated", style={"margin": "8px 0 0"})


def _try_rows(step: Any) -> list[dict]:
    rows = step.get("tries") if isinstance(step, dict) else None
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, (list, tuple)) else []


def _lost(step: Any) -> list[dict]:
    return [r for r in _try_rows(step) if r.get("unseen")]


def attention_line(step: dict) -> Any:
    """A very brief warning under the grey line: which try needs closer
    attention (Sunny, 2026-12-15). None when every try was seen."""
    lost = _lost(step)
    if not lost:
        return None
    return html.Div("closer attention: " + " \u00b7 ".join(
        f"try #{r.get('index')} (the model still saw {r.get('target')}"
        + (f"; tried again as #{r['again']}" if r.get("again") else "") + ")" for r in lost),
        className="tj-attention-line",
        style={"fontSize": "12px", "color": RED, "marginBottom": "12px"})


LIVE_COL = {"queued": GREY, "editing": BLUE, "ready": AMBER, "running": BLUE, "done": GREEN,
            "failed": RED}


def _live_row(x: dict) -> Any:
    """A try that is being made: its picture as soon as there is one, and
    where it stands."""
    img = uiv.small_image(x.get("image"), 220) if x.get("image") else None
    return html.Div([
        html.Span("\u2026", style={"width": "26px", "color": GREY}),
        html.Img(src=img, style={"width": "110px", "borderRadius": "4px", "display": "block"})
        if img else html.Div(style={"width": "110px", "height": "62px", "borderRadius": "4px",
                                    "background": "#e2e8f0"}),
        html.Div([html.Div(f"{_things(x)} removed", style={"fontWeight": "600"}),
                  html.Div(x.get("why"), style=SMALL)], style={"flex": "1", "minWidth": "0"}),
        html.Span(x.get("word"), className="tj-live-word",
                  style={"fontSize": "13px", "color": LIVE_COL.get(x.get("status"), GREY)}),
    ], className="tj-live-row", **{"data-status": str(x.get("status"))},
        style={"display": "flex", "alignItems": "center", "gap": "12px", "padding": "6px 0",
               "borderBottom": "1px solid #e2e8f0"})


def tries_fold(step: dict, live: Any = None) -> Any:
    """ONE list of the tries of this step, in one place (Sunny, 2026-12-15:
    the table shown while a test ran vanished when it ended, and a second
    list held the same tries). Each try has a row: its picture, what was
    removed and how many recs moved; a picture the model did not see the
    change in is marked on its own row. `live`: the tries a program is
    making now. While there are any, the list is OPEN with a heading that
    counts them, and each of those rows says where it stands; a try that
    is finished and read turns into its ordinary row. With nothing being
    made the list is folded shut. None with no tries at all."""
    rows = _try_rows(step)
    live = [x for x in live if isinstance(x, dict)] if isinstance(live, (list, tuple)) else []
    read = {str(r.get("after_run")) for r in rows if r.get("after_run")}
    making = [x for x in live
              if not (x.get("status") == "done" and str(x.get("after_run") or "") in read)]
    if not rows and not making:
        return None
    lost = _lost(step)
    kids = []
    for r in rows:
        img = uiv.small_image(r.get("image"), 220) if r.get("image") else None
        if r.get("unseen"):
            word = html.Span(
                "NOT COUNTED \u00b7 the model still saw " + str(r.get("target"))
                + (f" (\u201c{r['still']}\u201d)" if r.get("still") else "")
                + (f" \u00b7 tried again as #{r['again']}" if r.get("again") else ""),
                className="tj-try-lost", style={"fontSize": "13px", "color": RED,
                                                "fontWeight": "600"})
        else:
            n, of = r.get("moved"), r.get("of")
            ok = all(isinstance(x, int) and not isinstance(x, bool) for x in (n, of))
            word = html.Span(f"{n} of {of} recs moved" if ok else "",
                             className="tj-try-moved", style={"fontSize": "13px", "color": INK})
        kids.append(html.Div([
            html.Span(f"#{r.get('index')}", style={"width": "26px", "color": GREY}),
            html.Img(src=img, style={"width": "110px", "borderRadius": "4px", "display": "block"})
            if img else html.Div(style={"width": "110px", "height": "62px", "borderRadius": "4px",
                                        "background": "#e2e8f0"}),
            html.Div([html.Div(f"{_things(r)} {r.get('kind') or 'removed'}",
                               style={"fontWeight": "600"}),
                      html.Div("edit by hand" if r.get("by") == "hand" else "auto edit",
                               style=SMALL)], style={"flex": "1", "minWidth": "0"}),
            word,
        ], className="tj-try-row", **{"data-unseen": "yes" if r.get("unseen") else "no"},
            style={"display": "flex", "alignItems": "center", "gap": "12px", "padding": "6px 0",
                   "borderBottom": "1px solid #e2e8f0"}))
    kids += [_live_row(x) for x in making]
    mark = html.Span(f"  \u25cf {len(lost)} needs closer attention",
                     style={"color": RED}) if lost else None
    if live:                                      # a program is working on this step
        tests = [x for x in live if not x.get("step")]
        done = sum(1 for x in tests if x.get("status") in ("done", "failed"))
        stepping = any(x.get("step") and x.get("status") != "done" for x in live) or not tests
        head = html.Summary([
            html.Span(f"MAKING STEP {step['n'] + 1}" if stepping
                      else f"TESTING STEP {step['n']} \u00b7 {done} of {len(tests)} done",
                      style={"fontSize": "11px", "fontWeight": "700", "letterSpacing": ".06em",
                             "color": BLUE}), mark],
            style={"cursor": "pointer"})
    else:
        head = html.Summary([f"Tries at this step \u00b7 {len(rows)}", mark],
                            style={"cursor": "pointer", "fontSize": "13px", "color": GREY})
    return html.Details([head, html.Div(kids, style={"marginTop": "6px"})], open=bool(live),
                        className="tj-tries-fold" + (" tj-live" if live else ""),
                        style={"margin": "10px 0 14px"})


def live_list(step: dict, items: Any) -> Any:
    """The tries being made, with no finished ones (kept for callers that
    have only the plan). None with nothing being made."""
    items = [x for x in items if isinstance(x, dict)] if isinstance(items, (list, tuple)) else []
    return tries_fold({**(step if isinstance(step, dict) else {}), "tries": []}, items) \
        if items else None


def part_b(step: dict, last: bool = True, ctl: Any = None) -> Any:
    head = [html.Div("B · Groundedness of the current recs",
                     style={"fontSize": "15px", "fontWeight": "600"})]
    rec_id = (ctl or {}).get("rec_id")
    live = (ctl or {}).get("live") or None
    tries = tries_fold(step, live)                # ONE list, in one place, working or not
    # the buttons of the newest step, the same in both modes (Sunny, 2026-12-14)
    panel = next_panel(step, ctl) if ctl and last else None
    if not step.get("take"):
        # not tested: each rec still has its own two buttons
        tests = {t["rank"]: t for t in one_tests(step) if t.get("rank") is not None}
        recs = [html.Div([html.Div(f"#{r['rank']} {_short(r['action'], 110)}"),
                          rec_buttons(step, ctl if last else None, r["rank"], tests)],
                         className="tj-plain-rec", style={"padding": "5px 0"})
                for r in step.get("recs") or []]
        if panel is not None:
            return html.Div(head + [
                html.Div(f"step {step['n']} · not tested yet", className="tj-untested",
                         style={**SMALL, "marginBottom": "10px"}),
                *recs, tries, panel], className="tj-part tj-part-b", style=BOX)
        return html.Div(head + [
            html.Div(f"step {step['n']} · not tested yet: no tries were made on this step's "
                     "picture", className="tj-untested", style={**SMALL, "marginBottom": "10px"}),
            *recs, tries,
            html.Div("This step was passed without being tested." if not last else
                     "Not tested yet.", className="tj-how", style={**SMALL, "marginTop": "10px"}),
            next_line(step, last),
        ], className="tj-part tj-part-b", style=BOX)
    tested = ", ".join(step.get("tested") or [])
    return html.Div(head + [
        html.Div(f"step {step['n']} · {step.get('n_tries')} tries · tested: {tested}"
                 + (" · still testing: these numbers are not final" if live else ""),
                 style={**SMALL, "marginBottom": "2px" if attention_line(step) else "12px"}),
        attention_line(step),
        tries,
        take_card(step, ctl) or take_table(step, (step.get("next") or {}).get("rank"), rec_id),
        unrelated_button(step, ctl),
        rule_line(step),
        panel if panel is not None else next_line(step, last),
        html.Div("Feature summary", style={**SMALL, "margin": "18px 0 4px"}),
        feature_table(step),
    ], className="tj-part tj-part-b", style=BOX)


# ── the page ────────────────────────────────────────────────────────────
def page(run: Any, runs_dir: Any, by: str = traj4.BY_TRUST, selected: Any = None,
         open_id: Any = None, step_ctl: Any = None, picked: Any = None) -> list:
    """The whole page for one run. A run that is an edited run opens the
    path of the original it came from. Plain words when there is nothing
    to show. Never raises."""
    name = str(run or "").strip()
    runs_dir = Path(str(runs_dir))
    if not name or "/" in name or not (runs_dir / name).is_dir():
        return [html.Div("Open a finished run on the scene page, then come here from its "
                         "TRAJECTORY link.", className="tj-empty", style={"color": GREY})]
    try:
        root = traj4.root_of(runs_dir / name, runs_dir)
        steps = traj4.path(root, runs_dir, by, picked=picked)
    except Exception as exc:
        return [html.Div(f"This run's path could not be read: {exc}", className="tj-empty",
                         style={"color": RED})]
    if not steps or not steps[0].get("ok"):
        return [html.Div((steps[0].get("why") if steps else "") or "nothing to show",
                         className="tj-empty", style={"color": GREY})]
    sel = selected if isinstance(selected, int) and not isinstance(selected, bool) \
        and 0 <= selected < len(steps) else len(steps) - 1
    step = steps[sel]
    scene = (html.Button("open this step on the scene page", id=open_id(step["run"]), n_clicks=0,
                         className="tj-open", style={"fontSize": "12px"})
             if open_id else None)
    return [
        steps_row(steps, sel),
        html.Div([html.Span(f"step {sel} · {step['run']}", style=SMALL),
                  dcc.Link(scene, href="/") if scene is not None else None],
                 style={"display": "flex", "gap": "12px", "alignItems": "center",
                        "marginTop": "10px"}),
        part_a(step),
        part_b(step, last=sel == len(steps) - 1,
               ctl=step_ctl(step) if callable(step_ctl) else None),
    ]
