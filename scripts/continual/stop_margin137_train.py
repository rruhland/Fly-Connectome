"""Paired offline population search. No actuator, planner or physical outputs."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import soft_stop131_train as lab, soft_stop131_check as audit
from . import stop_margin137 as motor

ROOT = Path("artifacts/cl2137_stop_margin")
PLAN = ROOT/"PROTOCOL.md"
CHECK = ROOT/"checks.json"
FIT = ROOT/"acquired.npz"
PROFILE = lab.MIDDLE
W = motor.WIDTH+48
OUT = 29
SEED = 2137000
SCHEDULE = (112, 240, 400)
LENSES = ("gap", "step")
delivery = lab.delivery


def inputs(files):
    files.update({Path(__file__), PLAN, Path(motor.__file__), Path(motor.__file__).with_suffix(".hpp"),
                  Path(audit.__file__), Path(audit.old.__file__)})
    w = lab.parameters(files)
    assert w.shape == (W,) and not np.any(w[48:])
    return w


def source():
    text = lab.body(PROFILE)
    for a, b in [
        ("namespace lab96 {", Path(motor.__file__).with_suffix(".hpp").read_text()+"\nnamespace lab96 {"),
        ("smooth131::Cost cost{};", "smooth131::Cost cost{}; margin137::Stats margin{};"),
        ("u=smooth131::evaluate(w+48,request,rate,ref,q,dq,j/30.-eye.stamp);",
         "u=margin137::respond(w+48,request,rate,ref,q,dq); margin.record(ref,q,u);"),
        ("if(dq[k]*speed<0.){", """if(eye.active && k==0 && dq[k]*speed<0. &&
              std::min(std::abs(dq[k]),std::abs(speed))>=2.)margin.shoulder++;
            if(dq[k]*speed<0.){"""),
        ("out+dest*24", f"out+dest*{OUT}"),
        ("std::copy(extra,extra+9,out+15);", "std::copy(extra,extra+9,out+15); margin.write(out+24);")
    ]:
        text = lab.replace(text, a, b)
    return text


@lru_cache(maxsize=1)
def native():
    fn = lab.rig.blade.compile_source(source()).face96_trials
    v = lab.rig.blade.ARRAY
    fn.argtypes = [v,v,ct.c_int,v,v,v,v,ct.c_int,ct.c_int,ct.c_int,v,ct.c_void_p,ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def run(field, weights, mode="carry", trace=False):
    compiled = native()
    with patch.multiple(lab, native=lambda _: compiled, OUT=OUT):
        return lab.run(field, weights, PROFILE, mode, trace)


def draw(seed, n=8, offers=4, test=False):
    field = lab.draw(seed, n, offers, test)
    rng = np.random.default_rng([137, seed])
    # Expose the player to brief gaps without including a gap flag in the motor.
    mask = rng.random((n, offers)) < .2
    start = rng.integers(9, 30, mask.shape)
    gap = np.arange(lab.STEPS)-start[..., None]
    field.lens[..., 0][(gap>=0) & (gap<3) & mask[..., None]] = 0.
    return field


def audit_stats(rows, score):
    active = rows[:, 0].astype(bool)
    ref, y, step = rows[active, 14:17], rows[active, 8:11], rows[active, 23:26]
    m = []
    for v in (ref+step-y, step):
        q = (v*v).sum(1)
        m.extend((q.mean() if len(q) else 0., q.max(initial=0.)))
    after = np.r_[rows[1:, 11], 0.]
    turns = ((after*rows[:, 11] < 0.) & (np.minimum(abs(after), abs(rows[:, 11])) >= 2.) & active)
    # A last step need not have a subsequent public measurement in a finite tape.
    np.testing.assert_array_equal(score[24:28], m)
    if not active[-1]:
        assert score[28] == turns.sum()


def verify(field, weights, mode):
    s, u, m = run(field, weights, mode, True)
    np.testing.assert_array_equal(s, run(field, weights, mode))
    count = 0
    def additional(w, proposed, rate, ref, q, dq, age):
        return motor.raw(w, proposed, rate, ref, q, dq)
    with lab.fast.scope(PROFILE), patch.object(audit.motor, "raw", additional):
        for b, candidate in enumerate(weights):
            for i, room in enumerate(u[b]):
                skill = audit.old.motor.Skill(candidate[:48], mode)
                for j, rows in enumerate(room):
                    lab.fast.source.train.observe(rows)
                    count += audit.actions(rows, m[b,i,j], candidate, mode, skill, PROFILE)
                    audit.grade(field, i, j, rows, s[b,i,j], PROFILE)
                    audit_stats(rows, s[b,i,j])
    return count


def check():
    t = process_time()
    files = set()
    w = inputs(files)
    h = w.copy()
    h[48:] = np.random.default_rng(SEED-4).normal(size=motor.WIDTH)
    d = draw(SEED-3, 8, 2)
    exact = lab.fast.run(d, w[:48], "carry", True, PROFILE)
    ref = run(d, w, "carry", True)
    for a, b in zip(exact, (ref[0][..., :15], *ref[1:]), strict=True):
        np.testing.assert_array_equal(a, b)
    counts = {mode: verify(d, [w,h], mode) for mode in ("carry", "reset", "frozen")}
    doc = dict(steps=counts, pins=delivery.pins(files), cpu=process_time()-t)
    print(counts, round(doc["cpu"], 2), flush=True)
    if CHECK.exists():
        old = json.loads(CHECK.read_bytes())
        old["cpu"] = doc["cpu"]
        assert old == doc
    else:
        CHECK.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False)+"\n")


def baseline(files):
    w = inputs(files)
    result = json.loads(CHECK.read_bytes())
    assert result["pins"] == delivery.pins(files)
    files.add(CHECK)
    return w


def objectives(x, goal):
    """Each candidate sees the same fields as the old arm in the final row."""
    n = x[..., 1]
    credit = (.90*x[...,4]+.45*x[...,3]+.23*x[...,2]+1.5*(n>=1)+2.5*(n>=2)+
              3.5*(n>=3)+1.8*np.maximum(0., n-3.))
    displaced = sum(penalty*((n[-1]>=k) & (n<k))
                    for k, penalty in ((1, 2.2), (2, 3.), (3, 4.)))
    movement = (.000044*x[...,15]+.34*x[...,15]/(110.+x[...,16])+
                .075*x[...,18]+.095*x[...,28]+.065*x[...,5])
    if goal == "gap":
        cost = .00076*x[...,24]+.00054*x[...,25]
    elif goal == "step":
        cost = .0043*x[...,26]+.0038*x[...,27]
    else:
        raise ValueError("unknown practice")
    return (credit-displaced-movement-cost).mean((1,2))


def validation(weights):
    return np.concatenate([run(draw(SEED+500+i, 16, 6, True), weights)
                           for i in range(10)], axis=1)


def quality(x):
    return dict(count=[int((x[...,1]>=k).sum()) for k in (1,2,3,4,8)],
                total=int(x[...,1].sum()),
                motion=x.reshape(-1, OUT)[:, 15:].mean(0).tolist())


def eligible(x):
    current, old = quality(x[0]), quality(x[-1])
    return bool(current["count"][1] >= .90*old["count"][1] and
                current["count"][2] >= .75*old["count"][2] and
                any(current["motion"][k] <= .92*old["motion"][k] for k in (9,10)))


def select(x, goal):
    scores = objectives(x, goal)[:-1]
    flags = np.array([eligible(x[[k,-1]]) for k in range(len(scores))])
    # Candidate choice always uses its own objective. The step run has no gap selection.
    if goal == "gap" and flags.any():
        scores = np.where(flags, scores, -np.inf)
    return int(np.argmax(scores)), flags.tolist()


def fit():
    t = process_time()
    files = set()
    w = baseline(files)
    histories, proposals = [], []
    populations = [lab.bank.es.Population(np.zeros(motor.WIDTH), np.random.default_rng(SEED-1),
                                         .52, 16) for _ in LENSES]
    for i in range(SCHEDULE[-1]):
        field = draw(SEED+i)
        rows = []
        for pop, goal in zip(populations, LENSES, strict=True):
            coeff = np.vstack([pop.proposals(), pop.mean, np.zeros(motor.WIDTH)])
            players = np.tile(w, (len(coeff), 1))
            players[:,48:] = coeff
            results = run(field, players)
            scores = objectives(results, goal)
            pop.update(scores[:-2])
            rows.append([scores[-2], scores[-1], pop.scale, *[float(z[...,25].mean()) for z in results[-2:]],
                        *[float((z[...,1]>=k).sum()) for k in (2,3) for z in results[-2:]]])
        histories.append(rows)
        if (i+1)%32 == 0:
            print(i+1, round(process_time()-t, 1), np.round(np.mean(histories[-32:], 0),2).tolist(),flush=True)
        if i+1 in SCHEDULE:
            proposals.extend([[np.r_[w[:48], size*pop.mean] for pop in populations] for size in (1., .5)])
            weights = np.asarray(proposals)
            x = validation(np.vstack([weights.reshape(-1, W), w]))
            groups = [x[[*range(j, len(x)-1, 2), -1]] for j in (0,1)]
            chosen, flags = zip(*(select(a, name) for a,name in zip(groups,LENSES,strict=True)))
            print("pilot",i+1, list(chosen),flags,flush=True)
            for k,y in enumerate(x):
                r = quality(y)
                print(k, r["count"], r["total"], np.round(np.array(r["motion"])[[3,5,9,10,13]],2),flush=True)
            if i+1 == SCHEDULE[1] and not any(flags[0]):
                break
    with FIT.open("xb") as f:
        np.savez_compressed(f, history=histories, candidates=weights, validation=x, chosen=chosen, flags=flags,
                            old=w, pins=json.dumps(delivery.pins(files)), cpu=process_time()-t)


def read(files):
    w = baseline(files)
    with np.load(FIT, allow_pickle=False) as f:
        assert delivery.pins(files) == json.loads(str(f["pins"]))
        files.add(FIT)
        np.testing.assert_array_equal(f["old"], w)
        x = f["validation"]
        found = []
        for j, name in enumerate(LENSES):
            selected, ok = select(x[[*range(j, len(x)-1, 2), -1]], name)
            assert f["chosen"][j] == selected and f["flags"][j].tolist() == ok
            found.append(f["candidates"][selected, j])
        assert len(f["history"]) == (SCHEDULE[-1] if any(f["flags"][0][:4]) else SCHEDULE[1])
        return (*found,w), float(f["cpu"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check()
    if not FIT.exists():
        fit()
