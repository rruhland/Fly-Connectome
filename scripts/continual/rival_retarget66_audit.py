"""CL2066. Reissue early cold without stored forecasts, then measure locked CL2063 transfer."""
from pathlib import Path
import sys

import numpy as np

from . import rival_retarget66_lock as lock, rival_retarget66_live as live
from . import rival_retarget66_report as overview
from .rival_retarget66_report import first, trial, checked, study, ROOT, late
from .rival_retarget66_trial import archive, shadow, withdrawal

STRIDE = ROOT.parent/"cl2063_rival_stride"
PROBES = {**study.SOURCE, "stride":STRIDE}
ROLES = lock.ROLES
actor = live.actor


class Wrong(live.rise.transit.Readout):
    """Use each label once against the previous input. Skip the first."""
    previous = None

    def learn(self, state, target):
        previous, self.previous = self.previous, state
        return super().learn(previous, target)


class Replay:
    def __init__(self, meta, packets, limits, branch, bank, model, update):
        r = meta["r"]
        f = np.array(r["choice"]["f"])
        revision = r["revision"]
        gain, length = revision["gain"], revision["length"]
        self.request = archive.patch.player.Return(bank, f, packets[0][3], limits, "wait",
                                                   "stock", gain, length)
        self.packets = packets
        self.model = model
        self.stream = actor.Stream("early", bank.keys, bank.home, limits, branch, f, length,
                                   gain, model, update=update) if model is not None else None
        self.pay = withdrawal.begin(branch, None, limits, bank.home)

    def __call__(self, k, q, ref):
        if k >= 46:
            return np.zeros(5)
        x = self.packets[k][1] if k < len(self.packets) else None
        u = self.request.issue(x)
        if self.stream is not None:
            return self.stream.step(x, ref, self.request.tape)
        return u if self.pay is None else self.pay.step(u, ref, u)


def previous(panel, files):
    if panel == "stride":
        return {}
    data = checked(late.MOTION, files)["audit"][panel]
    samples = checked(study.EVIDENCE, files)["panels"][panel]
    original = checked(trial.path(panel), files)["rows"]
    return {tuple(r["index"]):r for r in overview.joined(samples, original, data, panel, True)}


def evaluate(match, court, case, name, models, bank, historic):
    (_, _, state), p, t, meta, _ = case
    index = [meta["i"],meta["p"],meta["j"]]
    n = match.check_start(p, meta, t)
    assert n > 4
    bank.home = np.array(p["obs"][0][3][:5])
    actors = {k:Replay(meta, p["obs"][t:t+n], court.limits, name, bank, models[k], k!="raw")
              for k in ROLES}
    prior = {k:m.n for k,m in models.items() if m is not None}
    out = court.run(state, actors)
    label = actors["cold"].stream.track.target
    for k,r in out.items():
        g = r["grades"][0]
        if g["hit"]:
            assert g["approach"][0]*60. > 4
            assert label is None or label[0] < g["approach"][0]*60., (index, k, label[0])
        np.testing.assert_array_equal(r["tape"][:4], out["fixed"]["tape"][:4])
        if k != "fixed":
            observation = actors[k].stream.track.target
            assert (observation is None) == (label is None)
            if label is not None:
                np.testing.assert_array_equal(observation[1], label[1])
    assert models["raw"].n == 0 and models["wrong"].n <= models["cold"].n
    fixed = out["fixed"]
    if historic is None:
        count = min(n, len(fixed["q"]))
        np.testing.assert_allclose(fixed["tape"][:count], np.array(p["actions"][t:t+count])[:,:5],
                                   atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(fixed["q"][:count], [o[2][:5] for o in p["obs"][t:t+count]],
                                   atol=1.e-7, rtol=0.)
        grant = p["placements"]["delivered"][meta["j"]]
        g = fixed["grades"][0]
        assert (g["hit"],g["win"]) == (bool(grant["near_contact"]),grant["near_landed"])
        audit = {"fixed":fixed,"cold":out["cold"]}
    else:
        for k in ("fixed","cold","raw"):
            ref = first.movement(historic, k)
            for field in ("tape","q"):
                np.testing.assert_array_equal(ref[field],out[k][field])
            assert ref["grades"] == out[k]["grades"]
        fixed["clearance"] = first.movement(historic, "fixed")["clearance"]
        count = historic["matched"]
        audit = {"cold":out["cold"]}
    shadow.measure(court, state, audit, n)
    return dict(index=index, branch=name, horizon=n, matched=count, before=prior,
                teacher=None if label is None else label[0], roles={k:k for k in ROLES}, results=out)


def path(panel):
    return ROOT/f"audit-{panel}.json.gz"


def panel(match, court, key, files):
    start = match.env.cpu()
    checks = court.checks
    past = previous(key, files)
    models = dict(fixed=None, cold=live.Memory().map, raw=live.Memory(False).map, wrong=Wrong())
    memory = archive.Ordinary()
    rows, skipped = [], []
    source = key if key!="stride" else "carry"
    current = None
    for case in archive.cases(match, PROBES[key], source, files):
        _, p, _, meta, _ = case
        i,j = meta["i"],meta["j"]
        b = meta["trial"] or {}
        name = b.get("branch","wait") if j else "opening"
        ident = (i,meta["p"],j)
        if name not in ("wait","rejoin") or b.get("trigger") is not None:
            skipped.append(dict(index=ident, branch=name, win=p["placements"]["delivered"][j]["near_landed"]))
            continue
        if i != current:
            current = i
            models["reset"] = live.Memory().map
        old = past.pop(ident) if key != "stride" else None
        rows.append(evaluate(match, court, case, name, models, memory, old))
        if len(rows) in (1, 5) or len(rows)%20 == 0:
            print(key,len(rows),[sum(first.score(r,k)[1] for r in rows) for k in ROLES],
                  round(match.env.cpu(),1),flush=True)
    assert not past
    print(key,len(rows),[sum(first.score(r,k)[1] for r in rows) for k in ROLES],
          round(match.env.cpu(),1),flush=True)
    match.store(path(key), files, rows=rows, skipped=skipped, checks=court.checks-checks,
                lessons={k:m.n for k,m in models.items() if m is not None},
                incremental=match.env.cpu()-start)


def run():
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(8200)
    files = {Path(__file__), Path(match.__file__), Path(match.witness.__file__)}
    lock.verify(files)
    with match.native(files) as court:
        for key in ("stride", *study.SOURCE):
            if not path(key).exists():
                panel(match, court, key, files.copy())
            else:
                checked(path(key), set())


if __name__ == "__main__":
    run()
