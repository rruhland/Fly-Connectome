"""Reconstruct another TT708 memory on a point only if every action must be identical."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt708_stroke_trust as M
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

T,A = M.T,M.A
ROOT = Path("artifacts/tt709_identical_points")
PLAN = ROOT/"protocol.json"
OTHERS = ("carry","reset","frozen")
N = 4


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    with M.context():
        T.check()
        files = [Path(__file__),Path(M.__file__),M.PLAN,M.BANK,Path(T.__file__),
                 *[T.path(r,i) for r in M.ROLES for i in range(N)]]
        assert all(_read(T.path(r,i))["complete"] for r in M.ROLES for i in range(N))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Commission on the independently run first four complete historical TT708 streams, "
        "known to agree in length. The stream running the drive on every cue is the sole donor. "
        "Recompute all public decisions and updates chronologically from each target's memory, "
        "including any intervening re-serves. If every action agrees verify each issued feedback "
        "command, carry forward the target history and reuse the point. On any difference discard "
        "the trial memory entirely. A new point must then run natively under that target. "
        "Never use another stream's value estimate, memory or outcome to choose an action.",
        gate="Require no rejection on the first four and exact equality with all three target "
        "runs on signed actions, native events, placement, credit, per-cue records and final "
        "memory. Only then permit reuse for TT708-family direct policies with the same dynamics, "
        "joint readout, trigger and identical action indices at every decision. Check the cost "
        "against the independent runs."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p["pins"].items())
    return p


def rebuild(point,card,shot,index,count,model,memory):
    if (point["card"],point["shot"],point["point_index"],point["opening_count"])!=(card,shot,index,count):
        return None
    if point["reason"]=="timeout":
        return None
    # TT708 changes only on a choice at cue+10. Its base observer runs on every clock.
    probe = type(memory)(memory.role,memory.state())
    windows,credit = [],[]
    actual = rally_outcomes(point["events"])
    if len(point["windows"])!=len(actual) or len(actual)!=len(point["credit"]):
        return None
    last = -1
    for event,w,c in zip(actual,point["windows"],point["credit"],strict=True):
        if c["onset"]!=w["t"] or c["eligibility"] is None or not w["ticks"]:
            return None
        if not last<w["t"]<=c["t"] or event["reward"]!=float(c["legal"]):
            return None
        key,d = model.read(*(np.asarray(w[k]) for k in ("x","q","prev","ref")))
        decision = probe.select(key,model.practice)
        if decision["action"]!=c["eligibility"]["action"]:
            return None
        if d.tolist()!=w["drive"]:
            return None
        windows.append(dict(w,memory=digest_json(probe.state())))
        for j,z in enumerate(w["ticks"]):
            if not z["t"]==w["t"]+10+j<=c["t"]:
                return None
            expected = z["u"]
            if decision["action"]:
                expected = (np.r_[np.clip(d[j]-model.actor.gain@np.array(z["s"]),-.8,.8),0.].tolist()
                            if j<10 else [0.]*6)
            if expected!=point["actions"][z["t"]]:
                return None
        credit.append(dict(c,eligibility=decision))
        probe.update(decision,c["legal"])
        last = c["t"]
    new = dict(point,windows=windows,credit=credit)
    return probe,new


def equivalent(a,b):
    return all(a[k]==b[k] for k in ("card","shot","actions","events","placements","opening_count",
                                    "closing_count","reason","credit","windows","changed"))


def commission():
    check()
    p = T.check()
    deck = p["deck"]
    with np.load(M.BANK) as z:
        model = M.Model(z)
    costs = {}
    for role in OTHERS:
        n,ticks,seconds = 0,0,0.
        mem = M.Memory(role)
        elapsed = 0.
        for i in range(N):
            source = _read(T.path("drive",i))
            target = _read(T.path(role,i))
            if role=="reset":
                mem = M.Memory(role)
            assert target["start"]==mem.state()
            count = 0
            for j,(donor,truth) in enumerate(zip(source["points"],target["points"],strict=True)):
                card,shot = A.S.match.serve(deck,i,j)
                start = process_time()
                result = rebuild(donor,card,shot,j,count,model,mem)
                elapsed += process_time()-start
                assert result is not None
                mem,new = result
                assert equivalent(new,truth)
                count = new["closing_count"]
                ticks += len(new["actions"])
                seconds += truth["point_cpu_s"]
                n += 1
            assert count==target["returns"] and mem.state()==target["end"]
        costs[role] = dict(points=n,controls=ticks,native=seconds,reconstruction=elapsed)
    out = dict(costs=costs,protocol=_hash(PLAN),advance=True)
    print(out)
    _write(ROOT/"commission.json",out)


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
    else:
        with M.context():
            commission()
