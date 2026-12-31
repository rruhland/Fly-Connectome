"""Score matched prefixes. Verify numeric reissue separately from image formation."""
from dataclasses import replace
import gzip
from time import process_time
import json

import numpy as np

from . import isolation119_scenes as scenes, isolation119_play as responsive
from . import reversal111_score as old, isolation119_window as shift
from .isolation119_trials import ROOT, app, public, trial, delivery, play

ROLES = responsive.ROLES
ROOMS = responsive.earlier.ROOMS


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def evidence(row):
    data = row["evidence"]
    if data is None:
        return None
    a, b = (public.Patch(**v) if (v := data[k]) else None for k in ("side", "wrist"))
    return public.Evidence(tuple(data["turn"]), a, b)


def screen(rows):
    candidates = [e for r in rows if (e := evidence(r))]
    for r in rows:
        e = evidence(r)
        assert r["cue"] == (list(e.turn) if e and e.isolated else None)
    def keep(view):
        return sum(p is not None and p.isolated for p in view)
    free = [r for r in rows if r["scene"] in (*scenes.FREE, "drop") and r["cue"]]
    return dict(n=len(rows), impulse=len(candidates),
                stronger=sum(e.turn[5] > 1.20 for e in candidates),
                side=keep(e.side for e in candidates), wrist=keep(e.wrist for e in candidates),
                both=sum(e.isolated for e in candidates),
                missing_wrist=sum(e.wrist is None for e in candidates),
                before_first=sum(r["first"] is None or r["cue"][0] < r["first"] for r in free),
                wait_reads=sum(r["wait"]+int(not r["cue"]) for r in rows),
                median_ms=float(np.median([r["cue"][0] for r in free])*1e3) if free else None)


def report(rows, names):
    assert len(rows) == 8*len(names)
    assert {(r["height"], r["scene"], r["j"]) for r in rows} == {
        (*key, j) for key in names for j in range(8)}
    return {f"{h}-{scene}": screen([r for r in rows if (r["height"], r["scene"]) == (h, scene)])
            for h, scene in names}


def varied(rows):
    free, visible, hidden = ([r for r in rows if r["scene"] in names]
                             for names in (scenes.FREE, scenes.VISIBLE, ("unseen",)))
    margin = lambda r: r["evidence"]["turn"][5]
    errors = screen(visible)["both"]
    threshold = sorted([margin(r) for r in visible if r["evidence"]]+[0.], reverse=True)[errors]
    oracle = lambda g: sum(bool(r["evidence"]) and margin(r) > threshold for r in g)
    by_scene = report(rows, [(h, s) for h in (0, 160) for s in scenes.SCENES])
    by_setup = [{"free": screen([r for r in free if r["j"] == j]),
                 "visible": screen([r for r in visible if r["j"] == j])} for j in range(8)]
    return dict(free=screen(free), visible=screen(visible), unseen=screen(hidden),
                hindsight=dict(margin=threshold, free=oracle(free), visible=oracle(visible)),
                by_scene=by_scene, by_setup=by_setup)


class Replay(app.Vision):
    """Verify the inherited impulse, replay the logged pixel measurement at its read."""
    def __init__(self, row):
        super().__init__(True)
        self.sample = evidence(row)
        self.consumed = False

    def observe(self, obs):
        v = super().observe(obs)
        if not v.engage:
            return v
        assert not self.consumed and tuple(self.first) == self.sample.turn
        self.consumed = True
        return replace(v, engage=self.sample.isolated)


def reissue(groups, w, params, rooms, *, isolated=True, delay=trial.SETS["shared"][1]):
    n = 0
    with trial.exchange(delay):
        for key, rows in groups.items():
            assert [(r["i"], r["j"]) for r in rows] == [(i, j) for i in rooms for j in range(8)]
            for row in rows:
                if row["j"] == 0:
                    a = app.Skill(w, key)
                assert [row["before"], row["trace"]] == list(a.save())
                actor = a.session(params)
                actor.vision = Replay(row) if isolated else shift.Original()
                reading, commands = old.base.audit.reissue(row["log"], actor)
                assert commands == row["command"]
                if isolated:
                    e = actor.vision.sample
                    assert actor.vision.consumed == bool(e)
                    assert row["active"] == bool(e and e.isolated)
                else:
                    assert row["turn"] == actor.vision.first
                assert row["reading"] == json.loads(json.dumps(play.live.records.bank.pack(reading)))
                old.base.check.validate(np.array(commands), row["start"], row["end"], 4)
                for score, h in (("combined", .045), ("combined50", .05), ("small", .025)):
                    assert play.lift.streak(row["hits"][:len(row["clearance"])], row["clearance"], h) == row[score]
                final = responsive.earlier.finish(key, a, actor, reading)
                for k, v in final.items():
                    if k != "turn":
                        assert row[k] == json.loads(json.dumps(v))
                assert row["turn"] == (actor.vision.first if row["active"] else None)
                n += len(commands)
    return n


def effects(new, baseline):
    expiring = sum(r["reason"] == "expired" for r in new)
    moving = held = 0
    for row in new:
        if row["reason"] != "expired":
            continue
        for a, b in zip(row["log"][row["end"]:], row["log"][row["end"]+1:]):
            held += 1
            assert not a[5] and a[2] == b[2]
            moving += a[1] != b[1]
    assert all(r["start"] == z["start"] or not r["active"] for r, z in zip(new, baseline, strict=True))
    for r, z in zip(new, baseline, strict=True):
        assert (r["evidence"]["turn"] if r["evidence"] else None) == z["turn"]
        if r["active"] and (r["before"], r["trace"]) == (z["before"], z["trace"]):
            assert r["command"] == z["command"] and r["log"] == z["log"]
    missed = [[r["i"], r["j"], z["combined"]] for r, z in zip(new, baseline)
              if not r["active"] and z["active"]]
    moved = sum(r["active"] and z["command"] != r["command"] for r, z in zip(new, baseline))
    return dict(old=old.opportunity(baseline), new=old.opportunity(new),
                first=old.opportunity(new[::8]), later=old.opportunity([r for r in new if r["j"]]),
                expired=expiring, changed_retained=moved, missed=missed,
                measured_changes_after_expiry=moving, constant_intervals=held,
                waits=sum(r["start"] for r in new), contrast=old.base.contrast(new, baseline))


def compare(rows, left, right):
    """Same height, exposure sample and movement under two appearances."""
    groups = [{(r["height"], r["j"]): r for r in rows if r["scene"] == scene}
              for scene in (left, right)]
    assert list(groups[0]) == list(groups[1])
    pairs = [(a, groups[1][k]) for k, a in groups[0].items()]
    common = [(a, b) for a, b in pairs if a["evidence"] and b["evidence"]
              and a["evidence"]["turn"] == b["evidence"]["turn"]]
    return dict(n=len(pairs), identical_impulse=len(common),
                left_only=sum(bool(a["cue"]) and not b["cue"] for a, b in common),
                right_only=sum(bool(b["cue"]) and not a["cue"] for a, b in common))


def panel(prefix, files, w, params):
    cpu = 0.
    data, baseline = ({key: [] for key in ROLES} for _ in range(2))
    for i in ROOMS:
        orig = old.base.read(app.ROOT/f"mjpg-{i}.json.gz", files)
        new = read(ROOT/f"{prefix}mjpg-{i}.json.gz")
        cpu += new["cpu"]
        for key in ROLES:
            data[key].extend(new["groups"][key])
            baseline[key].extend(orig["groups"][key])
    reads = reissue(data, w, params, ROOMS)
    assert all(a["evidence"] == b["evidence"] for a, b in zip(*data.values(), strict=True))
    action = {key: effects(data[key], baseline[key]) for key in ROLES}
    action["online"] = old.base.contrast(*data.values())
    cases = read(ROOT/f"{prefix}controls.json.gz")
    challenge = read(ROOT/f"{prefix}varied.json.gz")
    cpu += cases["cpu"]+challenge["cpu"]
    control = report(cases["rows"], [(0, "drop"), (160, "drop"), (160, "fast")])
    changes = varied(challenge["rows"])
    changes["appearance"] = {f"{a}_{b}": compare(challenge["rows"], a, b)
                             for a, b in (("open", "follow"), ("pinch", "glove"), ("stem", "unseen"))}
    timings = [r["timings"][-1] for r in cases["rows"]+challenge["rows"] if r["evidence"]]
    duration = (np.percentile(timings, [50, 95, 99, 100])/1e6).tolist()
    out = dict(controls=control, varied=changes, play=action, reads=reads, decision_ms=duration,
               timed=len(timings), cpu=cpu)
    print({k: changes[k] for k in ("free", "visible", "unseen", "hindsight")})
    print(reads, [(k, action[k]["new"]["combined"]) for k in ROLES], out["cpu"])
    return out


def changed(title):
    old_rows = read(ROOT/f"{title}.json.gz")["rows"]
    new_rows = read(ROOT/f"contrast-{title}.json.gz")["rows"]
    differences = []
    for a, b in zip(old_rows, new_rows, strict=True):
        for key in ("height", "scene", "j", "wait", "first"):
            assert a[key] == b[key]
        assert bool(a["evidence"]) == bool(b["evidence"])
        if a["evidence"]:
            assert a["evidence"]["turn"] == b["evidence"]["turn"]
        if a["cue"] != b["cue"]:
            differences.append([a["height"], a["scene"], a["j"], bool(b["cue"])])
    return differences


def window(w, params):
    holds = read(ROOT/"window-held.json.gz")
    cpu = holds["cpu"]
    rows = holds["rows"]
    blocked = report(rows, [(h, s) for h in shift.HEIGHTS for s in shift.NEGATIVE])
    proposed, baseline = ({key: [] for key in ROLES} for _ in range(2))
    rooms = {}
    for h in shift.HEIGHTS:
        records = read(ROOT/f"window-{h}.json.gz")
        cpu += records["cpu"]
        groups = records["groups"]
        rooms[h] = {}
        for key in ROLES:
            new = groups["contrast"][key]
            reference = [a or b for a, b in zip(groups["impulse"][key], new, strict=True)]
            proposed[key].extend(new)
            baseline[key].extend(reference)
            rooms[h][key] = effects(new, reference)
    reads = reissue(proposed, w, params, shift.HEIGHTS, delay=shift.DELAY)
    reads += reissue(baseline, w, params, shift.HEIGHTS, isolated=False, delay=shift.DELAY)
    assert all(a["evidence"] == b["evidence"] for a, b in zip(*proposed.values(), strict=True))
    action = {key: effects(proposed[key], baseline[key]) for key in ROLES}
    action["online"] = old.base.contrast(*proposed.values())
    free = [dict(scene="open", cue=r["turn"], first=r["hits"][0][3] if r["hits"] else None,
                 wait=r["start"], evidence=r["evidence"]) for r in proposed["carry"]]
    return dict(held=screen(rows), by_scene=blocked, free=screen(free),
                by_height=rooms, play=action, reads=reads, cpu=cpu)


def core_check():
    records = read(ROOT/"core.json.gz")
    controls = read(ROOT/"core-controls.json.gz")
    paired = read(ROOT/"contrast-controls.json.gz")["rows"]
    challenge = read(ROOT/"contrast-varied.json.gz")["rows"]
    historical = [r for i in ROOMS for r in read(ROOT/f"contrast-mjpg-{i}.json.gz")["groups"]["carry"]]
    for group, earlier in ((records["high"], historical), (controls["rows"], paired),
                           (records["varied"], challenge)):
        for r, e in zip(group, earlier, strict=True):
            keys = ("i", "j") if "i" in r else ("height", "j", "scene")
            assert all(r[k] == e[k] for k in keys)
            assert r["evidence"] == e["evidence"]
            assert (r["test"] is not None) == r["accepted"] == bool(e.get("cue") or e.get("turn"))
    def counts(rows):
        attempts = [r["test"] for r in rows if r["accepted"]]
        return dict(n=len(rows), contrast=len(attempts), color=sum(q["color"] for q in attempts),
                    vertical=sum(q["vertical"] for q in attempts),
                    both=sum(q["color"] and q["vertical"] for q in attempts),
                    withheld=[[r["height"], r.get("i", r["scene"]), r["j"]] for r in rows
                              if r["accepted"] and not (r["test"]["color"] and r["test"]["vertical"])])
    cases = {f"{h}-{k}": counts([r for r in controls["rows"] if r["height"] == h and r["scene"] == k])
             for h, k in ((0, "drop"), (160, "drop"), (160, "fast"))}
    select = lambda group: counts([r for r in records["varied"] if r["scene"] in group])
    return dict(higher=counts(records["high"]), control=cases, free=select(scenes.FREE),
                visible=select(scenes.VISIBLE), unseen=select(("unseen",)),
                by_scene={k: select((k,)) for k in scenes.SCENES},
                cpu=records["cpu"]+controls["cpu"])


def score():
    start = process_time()
    files, w, _, params = responsive.earlier.materials()
    old.base.read(old.hand.OUT, files)
    out = {key: panel(prefix, files, w, params)
           for key, prefix in (("initial", ""), ("contrast", "contrast-"))}
    out["changed"] = {key: changed(key) for key in ("controls", "varied")}
    out["window"] = window(w, params)
    out["core"] = core_check()
    clocks = read(ROOT/"clock.json.gz")
    out["clock"] = {key: value for key, value in clocks.items() if key != "rows_ns"}
    frames = json.loads((ROOT/"examples.json").read_text())
    catalog = {(r["height"], r["scene"], r["j"]): r["evidence"]
               for r in read(ROOT/"contrast-varied.json.gz")["rows"]}
    for entry in frames["samples"]:
        assert entry["evidence"] == catalog[0, entry["scene"], entry["j"]]
    out["examples"] = len(frames["samples"])
    out["cpu"] = sum(out[k]["cpu"] for k in ("initial", "contrast", "window", "core", "clock"))+frames["cpu"]+process_time()-start
    with (ROOT/"summary.json").open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    score()
