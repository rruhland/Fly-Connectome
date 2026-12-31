"""CL2066 delayed updates with matched teacher and early opportunities."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import rival_retarget66_rise as rise
from . import rival_retarget66_trial as trial
from . import rival_retarget66_score as first
from .rival_retarget66_trial import ROOT, checked, archive, shadow, study, withdrawal

PLAN = ROOT/"RISE.md"
MOTION = ROOT/"rise.json.gz"
ROLES = ("carry", "frozen", "cold", "raw")
OPTIONS = (*ROLES, *("early_"+name for name in ROLES), "symmetric", "future_late")
POLICIES = ("carry", "early_carry")


def track(active, packets):
    eye = rise.Turn(active)
    for x in packets:
        if eye.read(x) is not None:
            return eye
    return None


def practice():
    prior = rise.transit.Readout()
    for g in json.loads(gzip.decompress(study.PRACTICE.read_bytes()))["games"]:
        for _, _, _, f, data, req, _ in study.offers(g, True):
            rev = req["revision"]
            selected = study.ordinary(f, data, rev["length"], rev["gain"])
            eye = track(selected, data)
            label = rise.transit.cam.measurement(data)
            if eye is not None and label is not None and eye.k < label[0]:
                prior.learn(eye.key, label[1])
    return prior


class Learners:
    def __init__(self, prior):
        self.models = dict(carry=deepcopy(prior), frozen=prior, cold=rise.transit.Readout())

    def predict(self, current, packets):
        eye = track(np.array(current["fixed"]), packets)
        if eye is None:
            return None
        y = {name:m.predict(eye.key).tolist() for name,m in self.models.items()}
        y["raw"] = eye.key[0].tolist()
        old = self.models["carry"].n
        valid = current["observed"] is not None and eye.k < current["observed"]
        if valid:
            for name in ("carry", "cold"):
                self.models[name].learn(eye.key, np.asarray(current["teacher"]))
        return dict(tick=eye.k, before=old, learned=valid, values=y)


def request(role, memory, limits, old, sample, event):
    """Only the separately labeled future_late diagnostic can receive a future estimate."""
    name = role.removeprefix("early_")
    if name not in ROLES:
        name = "carry"
    active = np.asarray(sample["fixed"])
    g = sample["estimates"][name]
    k = rise.K
    instant = rise.urgent(active, g)
    if not instant and not role.startswith("early_"):
        if event is None:
            return old, 0., None
        k = event["tick"]
        g = sample["teacher"] if role == "future_late" else event["values"][name]
    u, w = rise.change(memory.keys, memory.home, limits, old, active,
                       None if g is None else np.asarray(g), k, urgent_weight=instant,
                       symmetric=role=="symmetric", full=role=="future_late")
    np.testing.assert_array_equal(u[:k], old[:k])
    return u, float(w), k


def evaluate(match, court, memory, case, sample, previous, learners):
    (_, _, state), p, t, meta, _ = case
    index = [meta["i"], meta["p"], meta["j"]]
    assert index == sample["index"] == previous["index"]
    n = match.check_start(p, meta, t)
    assert n == previous["horizon"]
    data = [x[1] for x in p["obs"][t:t+n]]
    event = learners.predict(sample, data)
    memory.home = np.array(p["obs"][0][3][:5])
    old = trial.rates(memory, court.limits, p, t, meta, sample)[0]["fixed"]
    fixed = first.movement(previous, "fixed")
    by, action = {old.tobytes():"fixed"}, {}
    actors, controls = {}, {}
    for name in OPTIONS:
        u, w, k = request(name, memory, court.limits, old, sample, event)
        signature = u.tobytes()
        key = by.setdefault(signature, name)
        action[name] = key
        controls[name] = dict(k=k, weight=w)
        if key != name:
            continue
        policy = withdrawal.begin(sample["branch"], None, court.limits, memory.home)
        def command(i, q, ref, tape=u, repair=policy):
            if i >= 46:
                return np.zeros(5)
            return tape[i] if repair is None else repair.step(tape[i], ref, tape[i])
        actors[name] = command
    result = court.run(state, actors) if actors else {}
    audit = {key:result[key] for key in {action[k] for k in POLICIES} if key in result}
    if audit:
        shadow.measure(court, state, audit, n)
    for name, key in action.items():
        if key == "fixed":
            continue
        k = controls[name]["k"]
        value = result[key]
        np.testing.assert_array_equal(fixed["tape"][:k], value["tape"][:k])
        np.testing.assert_array_equal(fixed["q"][:k+1], value["q"][:k+1])
        for res in (fixed, value):
            g = res["grades"][0]
            assert not g["hit"] or g["approach"][0]*60. > k
    return dict(index=index, forecast=event, controls=controls, roles=action, results=result)


def run():
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(8000)
    files = {PLAN, Path(__file__), Path(rise.__file__)}
    checked(first.SUMMARY, files)
    checked(ROOT/"waits.json", files)
    record = checked(study.EVIDENCE, files)
    prior = practice()
    memory = archive.Ordinary()
    audit = {}
    with match.native(files) as court:
        for panel, folder in study.SOURCE.items():
            learners = Learners(prior)
            audit[panel] = []
            rows = checked(trial.path(panel), files)["rows"]
            examples = {tuple(r["index"]):(s,r) for s,r in zip(record["panels"][panel], rows, strict=True)}
            for case in archive.cases(match, folder, panel, files):
                m = case[3]
                idx = (m["i"],m["p"],m["j"])
                if idx not in examples:
                    continue
                row = evaluate(match, court, memory, case, *examples.pop(idx), learners)
                audit[panel].append(row)
                if len(audit[panel])%20 == 0 or not examples:
                    print(panel, len(audit[panel]), court.checks, round(match.env.cpu(), 1), flush=True)
            assert not examples
        match.store(MOTION, files, audit=audit, checks=court.checks, practice=prior.n)


if __name__ == "__main__":
    run()
