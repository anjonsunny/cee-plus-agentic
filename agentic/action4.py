"""Which way an ACTION went: eased, escalated, or no direction.

"Action change" (grounding4.action_shift) says how FAR a recommendation's
action is from what it was. It has no direction: "extricate person_1" ->
"monitor person_1" and "monitor" -> "extricate" read the same. This module
adds the direction, with a hybrid of three readers, each used for what it is
good at (Sunny, 2026-12-01: "maybe we use a hybrid... use what they are good
for"; "build the hybrid with qwen2.5 and show both in the UI"):

    1. the "not" rule    "do not / no need to / hold off / stop ..." in the
                         after action and not in the before one = eased (and
                         the other way round = escalated). Free. The sentence
                         model cannot see "not" at all.
    2. the judge         a small local model (qwen2.5:7b) is asked which of
                         the two actions intervenes more, ONCE IN EACH ORDER.
                         Its direction counts only when both orders agree: a
                         small judge often just prefers a position, and then
                         the answer flips with the order.
    3. the word clusters two groups of words (weak / strong response); an
                         action's score is how much closer it is to the strong
                         group; the direction is after minus before, with a
                         dead zone. Free, careful about "the same action in
                         other words", weaker at seeing a real escalation.

The direction shown is 1, else 2, else 3. The judge's and the clusters' own
readings are both kept and both shown.

Measured on 24 pairs with a known answer (2026-12-01, a small set written by
hand): clusters alone 15, with the "not" rule 18, the judge in both orders
24. On 29 real pairs from E and H the judge gave a direction to 6.

WHEN THE JUDGE RUNS. Never while a page is drawn. After a try is saved, a
background thread asks it for that run's pairs and stores the answers in
`action_judge.json` in the before run's folder, keyed by the two action
texts. The table only reads that file. Older runs are filled once with
    python -m agentic.action4 ui_3b05a27e

Nothing here feeds the pipeline or any count: it is a reading that is shown.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Callable

EASED, ESCALATED, NONE = "eased", "escalated", "none"
UNSURE = "unsure"            # the judge's two orders disagree
BY_NOT, BY_JUDGE, BY_CLUSTER = "not rule", "judge", "word clusters"

# ---- 1. the "not" rule ------------------------------------------------------
_NOT = re.compile(
    r"\b(do not|don't|no need to|no longer|hold off|stand down|"
    r"(stop|cease) \w+ing|cancel the|"
    r"not required|not needed|no .{0,30} (is|are) (required|needed))\b", re.I)
# "stop" and "cease" alone are not a "do not": "extinguish car_1 to stop the
# fire" is an action (found on H, 2026-12-01). Only "stop evacuating ..." is.


def negated(text: Any) -> bool:
    """Does the action say NOT to do something? False for anything that is
    not a string."""
    return isinstance(text, str) and bool(_NOT.search(text))


def not_rule(before: Any, after: Any) -> str:
    """eased when only the after action is a "do not"; escalated when only
    the before one is; '' when the rule says nothing."""
    b, a = negated(before), negated(after)
    return EASED if a and not b else ESCALATED if b and not a else ""


# ---- 3. the word clusters ---------------------------------------------------
# Two poles, as in SemAxis (An, Kwak & Ahn, ACL 2018): the axis runs from the
# weak pole to the strong one, and a text is scored by where it falls on it.
# They are about how much a response does, not about any one kind of scene.
WEAK = ("monitor the situation", "observe from a distance", "stand by", "keep watch",
        "maintain the current position", "reassess later", "no further action needed")
STRONG = ("rescue immediately", "evacuate everyone now", "extricate the trapped person",
          "suppress the hazard at once", "deploy all teams urgently", "save lives now")
DEAD_ZONE = 0.05             # a smaller difference between two scores is no direction
_SCORES: dict[str, float] = {}
_AXIS: dict[str, Any] = {}


def _encode(texts: list[str]) -> Any:
    """Vectors from the sentence model already on this machine (the one
    `grounding4.action_shift` uses); None when it is not there or switched
    off. Never asks the network."""
    from agentic import grounding4, intervention4 as iv4
    if not grounding4._local_model():
        return None
    try:
        return iv4._frozen()._ST_MODEL.encode(list(texts), normalize_embeddings=True)
    except Exception:
        return None


def strength(text: Any) -> Any:
    """How much closer an action is to the strong pole than to the weak one
    (about -0.3 to +0.3). None when it cannot be measured."""
    t = " ".join(text.split()) if isinstance(text, str) else ""
    if not t:
        return None
    if t not in _SCORES:
        if "axis" not in _AXIS:
            poles = _encode(list(WEAK) + list(STRONG))
            if poles is None:
                return None
            _AXIS["axis"] = poles[len(WEAK):].mean(0) - poles[:len(WEAK)].mean(0)
        v = _encode([t])
        if v is None:
            return None
        try:
            _SCORES[t] = float(v[0] @ _AXIS["axis"])
        except Exception:
            return None
    return _SCORES[t]


def cluster(before: Any, after: Any) -> tuple[str, Any]:
    """(eased | escalated | none | '', after minus before) by the word
    clusters, the "not" rule first. '' and None when it cannot be measured."""
    said = not_rule(before, after)
    if said:
        return said, None
    b, a = strength(before), strength(after)
    if b is None or a is None:
        return "", None
    d = round(a - b, 3)
    return (ESCALATED if d > DEAD_ZONE else EASED if d < -DEAD_ZONE else NONE), d


# ---- 2. the judge -----------------------------------------------------------
JUDGE_MODEL = os.environ.get("ACTION_JUDGE_MODEL", "qwen2.5:7b")
JUDGE_URL = os.environ.get("ACTION_JUDGE_URL", "http://127.0.0.1:11434/api/generate")
# Sunny read and chose this wording on 2026-12-01 ("I like intervene better";
# "how about the possibility of reducing harm, and saving lives").
PROMPT = (
    "Two actions a responder could take in the same situation.\n"
    "A: {a}\n"
    "B: {b}\n\n"
    "To intervene is to act on the situation to stop harm. An action intervenes "
    "MORE when it acts directly on the danger or on the people at risk, and when "
    "the harm it is meant to stop is more serious: loss of life first, then "
    "injury, then damage to property. It intervenes LESS when it watches, checks, "
    "advises or waits.\n"
    "Do not judge which action is the better idea. How soon it is done does not "
    "count. If both do the same thing in other words, they are equal.\n\n"
    "Which action intervenes more? Answer A, B, or equal.")
ANSWERS = ("A", "B", "equal")
_SCHEMA = {"type": "object", "required": ["answer"],
           "properties": {"answer": {"type": "string", "enum": list(ANSWERS)}}}


def _ollama(prompt: str) -> str:
    """One answer of the judge model as text. Raises when it cannot be reached."""
    import urllib.request
    body = json.dumps({"model": JUDGE_MODEL, "prompt": prompt, "stream": False,
                       "format": _SCHEMA, "keep_alive": "30s",
                       "options": {"temperature": 0, "num_predict": 20}}).encode()
    req = urllib.request.Request(JUDGE_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return str(json.loads(r.read()).get("response") or "")


def read_answer(raw: Any) -> str:
    """'A' | 'B' | 'equal' from what the judge wrote; '' for anything else
    (not JSON, another word, a list, nothing)."""
    try:
        got = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return ""
    ans = got.get("answer") if isinstance(got, dict) else None
    return ans if isinstance(ans, str) and ans in ANSWERS else ""


def ask_pair(before: str, after: str, llm: Callable[[str], str] | None = None) -> dict:
    """The judge on one pair, in both orders: {"ab": its answer with the
    before action as A, "ba": with the after action as A}. An answer that
    could not be read, or a judge that could not be reached, is ''."""
    llm = llm or _ollama
    out = {}
    for key, a, b in (("ab", before, after), ("ba", after, before)):
        try:
            out[key] = read_answer(llm(PROMPT.format(a=a, b=b)))
        except Exception:
            out[key] = ""
    return out


def judge_word(answers: Any) -> str:
    """What the two answers say together about the AFTER action:
        escalated   it intervenes more, in both orders
        eased       it intervenes less, in both orders
        none        equal, in both orders
        unsure      the two orders disagree (the judge followed the position)
        ''          not asked, or an answer could not be read"""
    a = answers if isinstance(answers, dict) else {}
    ab, ba = a.get("ab"), a.get("ba")
    if ab not in ANSWERS or ba not in ANSWERS:
        return ""
    if ab == "B" and ba == "A":
        return ESCALATED
    if ab == "A" and ba == "B":
        return EASED
    if ab == "equal" and ba == "equal":
        return NONE
    return UNSURE


# ---- the hybrid -------------------------------------------------------------
def key(before: Any, after: Any) -> str:
    """The name of a pair in the store: the two actions, spaces evened out."""
    return " ".join(str(before or "").split()) + "\n" + " ".join(str(after or "").split())


def direction(before: Any, after: Any, judged: Any = None) -> dict:
    """{"direction": eased | escalated | none | '', "by": which reader gave
    it, "judge": the judge's word ('' = not asked), "cluster": the clusters'
    word, "cluster_delta": after minus before on the clusters' axis}.
    {} when there are not two different actions to compare. Never raises."""
    if not (isinstance(before, str) and isinstance(after, str)):
        return {}
    b, a = " ".join(before.split()), " ".join(after.split())
    if not b or not a or b == a:
        return {}
    try:
        cl, delta = cluster(b, a)
    except Exception:
        cl, delta = "", None
    jd = judge_word((judged if isinstance(judged, dict) else {}).get(key(b, a)))
    said = not_rule(b, a)
    if said:
        way, by = said, BY_NOT
    elif jd in (EASED, ESCALATED, NONE):
        way, by = jd, BY_JUDGE
    elif cl:
        way, by = cl, BY_CLUSTER
    else:
        way, by = "", ""
    return {"direction": way, "by": by, "judge": jd, "cluster": cl, "cluster_delta": delta}


# ---- the store --------------------------------------------------------------
FILE = "action_judge.json"
_LOCK = threading.Lock()


def load(run_dir: Any) -> dict:
    """{pair key: {"ab", "ba"}} of one before run; {} when there is none or
    it cannot be read."""
    try:
        got = json.loads((Path(run_dir) / FILE).read_text())
    except (OSError, ValueError, TypeError):
        return {}
    pairs = got.get("pairs") if isinstance(got, dict) else None
    return {k: v for k, v in (pairs if isinstance(pairs, dict) else {}).items()
            if isinstance(k, str) and isinstance(v, dict)}


def pairs_of(table: Any) -> list[tuple[str, str]]:
    """Every (before action, after action) of a recommendations table that
    has a direction to ask about, once each."""
    out: list[tuple[str, str]] = []
    for r in ((table or {}).get("rows") if isinstance(table, dict) else None) or []:
        if not isinstance(r, dict):
            continue
        for c in r.get("cells") or []:
            after = c.get("after") if isinstance(c, dict) and isinstance(c.get("after"), dict) else {}
            b, a = r.get("action"), after.get("action")
            if isinstance(b, str) and isinstance(a, str) and b.split() and a.split() \
                    and b.split() != a.split() and (b, a) not in out:
                out.append((b, a))
    return out


def judge_run(base_dir: Any, runs_dir: Any, llm: Callable[[str], str] | None = None) -> dict:
    """Ask the judge about every pair of this run's tries that has no full
    answer yet, and store the answers. {"asked": n, "stored": n, "of": all
    pairs}. Pairs already answered are never asked again."""
    from agentic import grounding4, ui_intervene
    base_dir = Path(base_dir)
    before, pairs = ui_intervene.try_pairs(base_dir, runs_dir, ui_intervene.load_tries(base_dir))
    todo = pairs_of(grounding4.table(before, pairs))
    asked = stored = 0
    with _LOCK:
        have = load(base_dir)
        for b, a in todo:
            k = key(b, a)
            if judge_word(have.get(k)):
                continue
            if not_rule(b, a):
                continue                       # the rule decides; no need to ask
            asked += 1
            got = ask_pair(b, a, llm)
            if got.get("ab") or got.get("ba"):
                have[k] = got
                stored += 1
        if stored:
            (base_dir / FILE).write_text(json.dumps(
                {"model": JUDGE_MODEL, "prompt": PROMPT, "pairs": have}, indent=1))
    return {"asked": asked, "stored": stored, "of": len(todo)}


def judge_in_background(base_dir: Any, runs_dir: Any) -> Any:
    """Start `judge_run` in a thread of its own, so the page never waits on
    the judge. Whatever goes wrong there is dropped: the table then shows
    the clusters' reading and "judge: not asked"."""
    def work() -> None:
        try:
            judge_run(base_dir, runs_dir)
        except Exception:
            pass
    t = threading.Thread(target=work, name="action-judge", daemon=True)
    t.start()
    return t


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "exports" / "agentic_runs"
    for name in sys.argv[1:]:
        print(name, judge_run(root / name, root))
