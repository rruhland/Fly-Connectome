"""CL2068. Reissue high reactions at archived cues. Grading stays outside the player."""
from copy import deepcopy
from pathlib import Path
import gzip
import json
import sys
from time import process_time

import numpy as np

from . import rally_extension_live as high, rival_rise68 as actor
from . import rival_reversal_trial as archive, rival_floor_shadow as shadow
from . import rival_symmetry_match as match
from .rival_clock38_history import SOURCE, pins, games

ROOT = Path("artifacts/cl2068_rival_rise")
PLAN = ROOT/"PROTOCOL.md"
PANELS = ("earlier", "next", "carry")


def sight(f, packets):
    sample = actor.Reading(f, "stock")
    for packet in packets:
        if sample.read(packet) is not None:
            break
    if sample.first is None or sample.key is None:
        return None
    late = actor.camera.measurement(packets)
    if late is None or late[0] <= sample.first[0]:
        return None
    return sample.key, float(late[1][1]-sample.first[1][1]), late[0]


def acquire(files):
    model = actor.Height()
    for game in games(SOURCE["joint"], "joint", files):
        for p, _, j, r, offset, _, _ in match.witness.windows(game):
            if not j:
                continue
            t = r["tick"]-offset
            lesson = sight(r["choice"]["f"], [o[1] for o in p["obs"][t:t+46]])
            if lesson is not None:
                model.observe(*lesson[:2])
    return model


def prepare(params, limits, p, t, m):
    at, trial = m["start"], m["trial"]
    a = high.High(params, p["obs"][0][3], p["obs"][at][3], p["actions"][at-1],
                  limits, trial["guess"])
    for j in range(at, t):
        u = a.prepare(*p["obs"][j][:2])
        np.testing.assert_allclose(u, p["actions"][j][:5], atol=1.e-9, rtol=0.)
    assert a.cue(np.array(m["r"]["choice"]["f"])) == trial["branch"]
    return a


class Replay:
    def __init__(self, drive, packets):
        self.drive, self.packets = drive, packets

    def __call__(self, k, q, ref):
        assert self.drive.k == k
        return self.drive.issue(self.packets[k] if k < len(self.packets) else None, q, ref)


def candidates(h, packets, models):
    tasks, lookup, groups, decisions = {}, {}, {}, {}
    for role in actor.ROLES:
        model = models.get(role)
        probe = actor.Reading(h.f, role, model)
        for packet in packets:
            probe.read(packet)
            if probe.done:
                break
        when = probe.choice[0] if probe.choice is not None else None
        decisions[role] = when
        lookup[role] = groups.setdefault(when, role)
        if lookup[role] == role:
            drive = actor.Drive(deepcopy(h), role, model)
            tasks[role] = Replay(drive, packets)
    return tasks, lookup, decisions


def trial(court, h, cut, p, t, m, packets, models):
    n = match.check_start(p, m, t)
    tasks, roles, decisions = candidates(h, packets, models)
    results = court.run(cut, tasks)
    original = results["stock"]
    steps = min(n, len(original["q"]))
    np.testing.assert_allclose(original["tape"][:steps], np.asarray(p["actions"][t:t+steps])[:, :5],
                               rtol=0., atol=1.e-8)
    np.testing.assert_allclose(original["q"][:steps], [o[2] for o in p["obs"][t:t+steps]],
                               rtol=0., atol=1.e-7)
    event = p["placements"]["delivered"][m["j"]]
    assert original["grades"][0]["win"] == event["near_landed"]
    assert original["grades"][0]["hit"] == bool(event["near_contact"])
    pair = {roles[r]: results[roles[r]] for r in ("stock", "confirm")}
    shadow.measure(court, cut, pair, n)
    for name, result in results.items():
        if name not in pair:
            result.pop("q")
            result.pop("tape")
    first = tasks["stock"].drive.reading.first
    return dict(branch=h.branch, f=h.f.tolist(), n=n, roles=roles, decisions=decisions,
                first=first[1].tolist() if first is not None else None,
                hit_offset=float(np.linalg.norm(np.subtract(event["near_contact"]["ball"],
                          event["near_contact"]["racket"]))) if event["near_contact"] else None,
                results=results)


def panel(name, court, params, prior, files):
    models = dict(frozen=prior, warm=deepcopy(prior), cold=actor.Height())
    models["reverse"] = models["warm"]
    rows, optical = [], []
    last = None
    for (_, _, cut), p, t, m, _ in archive.cases(match, SOURCE[name], name, files):
        if not m["j"]:
            continue
        if last != m["i"]:
            models["reset"] = deepcopy(prior)
            last = m["i"]
            end = -1
        assert t+m["offset"] > end
        index = [m["i"], m["p"], m["j"]]
        f = np.array(m["r"]["choice"]["f"])
        packets = [o[1] for o in p["obs"][t:t+46]]
        branch = (m["trial"] or {}).get("branch")
        if branch in actor.HIGH:
            h = prepare(params, court.limits, p, t, m)
            row = trial(court, h, cut, p, t, m, packets, models)
            rows.append(dict(index=index, **row))
            print(name, index, branch, "".join("".join("+" if g["win"] else "-"
                  for g in row["results"][row["roles"][r]]["grades"])+" "
                  for r in actor.ROLES), round(process_time(), 2), flush=True)
        lesson = sight(f, packets)
        if lesson is not None:
            x, delta, k = lesson
            predictions = {r: model.predict(x) for r, model in models.items() if r != "reverse"}
            optical.append(dict(index=index, high=branch in actor.HIGH, target=delta, predicted=predictions))
            for role in ("warm", "cold", "reset"):
                models[role].observe(x, delta)
            end = t+k+m["offset"]
    return dict(rows=rows, optical=optical)


def run():
    sys.setrecursionlimit(8200)
    files = {PLAN, Path(__file__), *[Path(m.__file__) for m in (actor, actor.camera,
             high, high.motion, high.prior, shadow, archive, match, match.witness)],
             Path(actor.renewed.__code__.co_filename), Path(games.__code__.co_filename),
             Path(pins.__code__.co_filename)}
    params = high.load(files)
    prior = acquire(files)
    print("prior", prior.n, flush=True)
    with match.native(files) as court:
        results = {name: panel(name, court, params, prior, files) for name in PANELS}
        data = dict(prior=prior.n, panels=results, checks=court.checks, cpu=process_time(), pins=pins(files))
    with (ROOT/"trials.json.gz").open("xb") as fp:
        fp.write(gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    print(data["cpu"], flush=True)


if __name__ == "__main__":
    run()
