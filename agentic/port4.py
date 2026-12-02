"""A PORTED COPY of an older saved run, so tries can be made on it without
running the scene again (Sunny, 2026-12-02: "can you create a re-run from
previous run? A separate one... port a previous run such a way that I can
run tries. I know it's not ideal").

    python -m agentic.port4 ui_d8c7141f ui_a3a711f4

makes, for each, a NEW run folder beside it (a new id; the old run is never
touched) that the UI lists and replays like any run, marked "ported from".

What a port does:
    * people are named as the pipeline names them since 2026-11-23: man,
      woman -> person; boy, girl -> child. The ids follow (man_1 ->
      person_1, or the next free number when person_1 is taken), in every
      record, in the flight recorder and in the names of the outline files.
    * the tries of the old run are NOT carried over: a port starts with none.

What a port does NOT do: it never writes anything the model did not say.
Runs from before the quads had "how soon" and "size" keep them empty, and
the recommendations table then reads their URGENCY as "not measured" (it is
not "no change"). `ported_from.json` in the new folder says what was
renamed and what is missing.
"""
from __future__ import annotations

import datetime as _dt
import json
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

RENAME = {"man": "person", "woman": "person", "boy": "child", "girl": "child"}
MARK = "ported_from.json"
NOT_CARRIED = ("interventions.json", "action_judge.json", "after_of.json", MARK)
URGENCY_FIELDS = ("how_soon", "size")


class PortError(ValueError):
    """The run cannot be ported (said in plain words)."""


def _load(p: Path) -> Any:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def id_map(objects: Any) -> dict[str, str]:
    """{old id: new id} for the people whose label is renamed. A new id
    takes the next number that is free for its new label, in the order the
    objects are listed; ids that already have the new label keep theirs."""
    objs = [o for o in (objects if isinstance(objects, list) else []) if isinstance(o, dict)]
    used: dict[str, set[int]] = {}
    for o in objs:
        m = re.fullmatch(r"([a-z_]+?)_(\d+)", str(o.get("object_id") or ""))
        if m and m.group(1) not in RENAME:
            used.setdefault(m.group(1), set()).add(int(m.group(2)))
    out: dict[str, str] = {}
    for o in objs:
        oid = str(o.get("object_id") or "")
        m = re.fullmatch(r"([a-z_]+?)_(\d+)", oid)
        if not m or m.group(1) not in RENAME or oid in out:
            continue
        new = RENAME[m.group(1)]
        n = 1
        while n in used.setdefault(new, set()):
            n += 1
        used[new].add(n)
        out[oid] = f"{new}_{n}"
    return out


def _renamer(ids: dict[str, str], old_run: str, new_run: str):
    """One pass over a string: ids (never inside a longer word: 'woman_1'
    holds no 'man_1', 'man_10' is not 'man_1') and the run's own name."""
    parts = [re.escape(k) for k in sorted(ids, key=len, reverse=True)]
    pat = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(parts) + r")(?![A-Za-z0-9])") if parts else None
    old_hex = old_run[3:] if old_run.startswith("ui_") else old_run
    new_hex = new_run[3:] if new_run.startswith("ui_") else new_run

    def fix(s: str) -> str:
        if pat is not None:
            s = pat.sub(lambda m: ids[m.group(1)], s)
        return s.replace(old_run, new_run).replace(old_hex, new_hex)
    return fix


def _walk(x: Any, fix) -> Any:
    if isinstance(x, str):
        return fix(x)
    if isinstance(x, list):
        return [_walk(v, fix) for v in x]
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if k == "label" and isinstance(v, str) and v in RENAME:
                out[k] = RENAME[v]
            else:
                out[fix(k) if isinstance(k, str) else k] = _walk(v, fix)
        return out
    return x


def missing_fields(stage4: Any) -> list[str]:
    """Which of "how soon" / "size" NO recommendation of the run carries."""
    recs = stage4.get("recommendations") if isinstance(stage4, dict) else None
    recs = [r for r in (recs if isinstance(recs, list) else []) if isinstance(r, dict)]
    if not recs:
        return []
    return [f for f in URGENCY_FIELDS
            if not any(isinstance(r.get("structured_reasoning"), dict)
                       and r["structured_reasoning"].get(f) for r in recs)]


def port(run_dir: Any, new_name: str | None = None) -> Path:
    """Make the ported copy of one finished run; returns the new folder.
    Raises PortError for a run that is not a finished run of its own."""
    src = Path(run_dir)
    if not src.is_dir():
        raise PortError(f"{src.name}: no such run")
    if (src / "after_of.json").exists():
        raise PortError(f"{src.name}: this is the edited run of a try, not a run of its own")
    perc_path = next(iter(sorted(src.glob("*__perception.json"))), None)
    if perc_path is None or not (src / "stage4.json").exists() \
            or not (src / "events.jsonl").exists():
        raise PortError(f"{src.name}: not a finished run (a record is missing)")
    perc = _load(perc_path)
    if not isinstance(perc, dict):
        raise PortError(f"{src.name}: its perception record cannot be read")
    ids = id_map(perc.get("detected_objects"))
    new = src.parent / (new_name or "ui_" + uuid.uuid4().hex[:8])
    if new.exists():
        raise PortError(f"{new.name}: already there")
    fix = _renamer(ids, src.name, new.name)
    new.mkdir(parents=True)
    try:
        for f in sorted(src.iterdir()):
            if not f.is_file() or f.name in NOT_CARRIED:
                continue
            target = new / fix(f.name)
            if f.suffix == ".json":
                data = _load(f)
                if data is None:
                    shutil.copy2(f, target)            # unreadable: carried as it is
                else:
                    target.write_text(json.dumps(_walk(data, fix), indent=1))
            elif f.suffix == ".jsonl":
                lines = []
                for line in f.read_text().splitlines():
                    if not line.strip():
                        continue
                    try:
                        lines.append(json.dumps(_walk(json.loads(line), fix)))
                    except ValueError:
                        lines.append(line)             # a torn line stays as it was
                target.write_text("\n".join(lines) + "\n")
            else:
                shutil.copy2(f, target)                # pictures, outlines, the caption
        (new / MARK).write_text(json.dumps({
            "from": src.name, "t": time.time(),
            "at": _dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "renamed": ids,
            "labels": {k: v for k, v in RENAME.items()
                       if any(i.rsplit("_", 1)[0] == k for i in ids)},
            "missing": missing_fields(_load(src / "stage4.json")),
            "note": "a copy of an older run with people renamed; nothing the model did not "
                    "say was added, and its tries were not carried over",
        }, indent=1))
    except Exception:
        shutil.rmtree(new, ignore_errors=True)
        raise
    return new


HOW_SOON, SIZE = ("now", "minutes", "later"), ("small", "medium", "large")


def fill_by_hand(run_dir: Any, values: Any, by: str = "hand") -> dict:
    """Write "how soon" and "size" into the recommendations of a PORTED run
    that has none, from someone who is NOT the model (Sunny, 2026-12-02: "you
    could do your own urgency from the image and caption... I don't care if
    it's your words against model, because I want to see if the mechanics
    are working in tries").

    `values`: {rank: {"how_soon": now | minutes | later, "size": small |
    medium | large}}. Only a ported run is ever touched (a run the model
    made is never edited), only fields the model left empty are written,
    and the port note records every value and who gave it, so the screen
    can say the urgency of this run is not the model's. Returns the note.

    WHAT IT IS GOOD FOR: seeing the table work on more scenes. A change in
    urgency read against these values is the gap between two authors, not
    the effect of the edit. It is not a finding."""
    d = Path(run_dir)
    note = ported_from(d)
    if not note.get("from"):
        raise PortError(f"{d.name}: not a ported run; a run the model made is never edited")
    s4 = _load(d / "stage4.json")
    recs = s4.get("recommendations") if isinstance(s4, dict) else None
    if not isinstance(recs, list):
        raise PortError(f"{d.name}: its recommendations cannot be read")
    vals = values if isinstance(values, dict) else {}
    done: dict[str, dict] = dict(note.get("filled_by_hand") or {}) \
        if isinstance(note.get("filled_by_hand"), dict) else {}
    for r in recs:
        if not isinstance(r, dict):
            continue
        v = vals.get(r.get("rank"), vals.get(str(r.get("rank"))))
        if not isinstance(v, dict):
            continue
        sr = r.get("structured_reasoning")
        if not isinstance(sr, dict):
            continue
        wrote = {}
        for key, allowed in (("how_soon", HOW_SOON), ("size", SIZE)):
            if v.get(key) in allowed and not sr.get(key):
                sr[key] = v[key]
                wrote[key] = v[key]
        if wrote:
            done[str(r.get("rank"))] = {**done.get(str(r.get("rank")), {}), **wrote}
    if done:
        (d / "stage4.json").write_text(json.dumps(s4, indent=1))
        note = {**note, "filled_by_hand": done, "filled_by": by,
                "missing": missing_fields(s4)}
        (d / MARK).write_text(json.dumps(note, indent=1))
    return note


def ported_from(run_dir: Any) -> dict:
    """The port note of a run folder; {} for a run that is not a port."""
    got = _load(Path(run_dir) / MARK) if run_dir else None
    return got if isinstance(got, dict) else {}


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "exports" / "agentic_runs"
    for name in sys.argv[1:]:
        try:
            made = port(root / name)
            note = ported_from(made)
            print(f"{name} -> {made.name}  renamed {note.get('renamed') or 'nobody'}"
                  + (f"  missing {note['missing']}" if note.get("missing") else ""))
        except PortError as exc:
            print(f"not ported: {exc}")
