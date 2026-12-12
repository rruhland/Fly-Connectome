"""Measure what the direct controller loses on a representative slice of earned demonstrations."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
import mujoco
from scipy.spatial import cKDTree

from . import (tt634_preparation as T, tt503_factored_servo as phase, tt524_snapshot_cache as helper,
               tt633_crossover as cross)
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

A,S,teacher = T.A,T.S,T.mentor
ROOT = Path("artifacts/tt638_ordinary_takeover")
PLAN = ROOT/"protocol.json"
INDEX = phase.base.ROOT/"training.json"
N = 6
ROLES = ("pupil","after10")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    games = []
    files = [Path(__file__),INDEX,teacher.PLAN,phase.PLAN,phase.WEIGHTS,phase.base.ROOT/"residual.npz",
             Path(phase.__file__),Path(phase.base.__file__),Path(A.__file__),Path(A.skill.P.__file__),
             A.skill.P.TRAIN,Path(T.fast.__file__),Path(teacher.far.__file__),Path(helper.__file__),Path(cross.__file__)]
    for i,e in enumerate(_read(INDEX)["rows"]):
        f = Path(e["source"])
        files.append(f)
        z = _read(f)
        r = z["record"]
        assert z["plan"]==_hash(teacher.PLAN) and len(r["actions"])==e["clocks"]
        cases = []
        for j,d in enumerate(r["placements"]["delivered"][:N]):
            result = A.receipts.pair_result(r,j)
            if not result or not result["legal"]:
                continue
            times = [v["tick"] for v in r["searches"] if d["far_contact"]["step"]<=v["tick"]<d["near_contact"]["step"]]
            assert times and times[0]+10<d["near_contact"]["step"]
            cases.append(dict(leg=j,t=times[0],arrival=result["incoming"]))
        assert len(cases)==min(z["summary"]["legal"],N)
        games.append(dict(index=i,id=z["id"],file=str(f),cases=cases))
    _write(PLAN,dict(games=games,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Up to the first six successful receives in each of 12 TT476 source games. No selection on student "
               "performance. Exclude the entire source from all five TT503 heads inside TT553. Reissue actual "
               "TT476 signed actions with TT463 and live stereo, running the direct controller in shadow. Fork "
               "at the first teacher decision. Issue live pupil or first ten archived actions then pupil. "
               "Require identical native arrivals, public packets and through-prefix reference controls. "
               "Short practice only. These games contributed to prior research and are never qualification.",
        gate="If the direct arm loses at least six and ten-command guidance restores at least half the losses "
             "with positive net gain, ordinary early causal contrasts warrant additional training. If pupil "
             "loses fewer than six, examine distribution shift to ordinary TT478 arrivals and pre-cue history. "
             "Otherwise shift from preparation to how later guidance repairs earlier errors. Require measured "
             "cost per paired receive below the TT634 six-way collection cost."))
    print(sum(len(g["cases"]) for g in games),flush=True)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def leave_out(i):
    sizes = [r["clocks"] for r in _read(INDEX)["rows"]]
    parent = np.repeat(np.arange(len(sizes)),sizes)
    with np.load(phase.WEIGHTS) as z:
        ages,targets = z["ages"],z["targets"].astype(float)
    _,keys,_ = phase.base.bank()
    assert len(keys)==len(ages)==len(parent)
    heads = {}
    for j in range(5):
        ids = np.flatnonzero((ages==j)&(parent!=i))
        x = keys[ids]
        heads[j] = (cKDTree(x),x,targets[ids])
    return heads


def capture(a):
    # TT524's registered chain includes TT478. The older TT476 source instead
    # used the TT463 and TT457 pair only. Save their actual live tables.
    fn = teacher.far.Native.advance
    saved = []
    for source,table in ((teacher.far,"attempts"),(teacher.far.net_fix,"attempted")):
        assert fn.__module__==source.__name__
        env = dict(zip(fn.__code__.co_freevars,(v.cell_contents for v in fn.__closure__),strict=True))
        for k in (table,"audit"):
            obj = env[k]
            saved.append((obj,deepcopy(obj)))
        fn = env.get("earlier")
    return saved,[(o,helper.workspace(o)) for o in helper.isolated(a)]


def restore(saved):
    context,physical = saved
    for obj,data in context:
        obj.clear()
        if isinstance(obj,list):
            obj.extend(deepcopy(data))
        else:
            obj.update(deepcopy(data))
    for o,data in physical:
        mujoco.mj_copyData(o.data,o.model,data)


def fork(c,a,rig,eye,pupil,ref,x,q,u,prev,r):
    t = c["t"]
    cut = dict(t=t,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),prev=prev.tolist(),u=u.tolist())
    s = dict(plant=A.State(a),helpers=capture(a),camera=deepcopy(eye.camera.prior),
             vision=deepcopy(eye.base,{id(rig):rig}),pupil=deepcopy(pupil),color=a.model.geom_rgba.copy(),cut=cut)
    results = {}
    prefix = r["actions"][t:t+10]
    try:
        with patch.object(A,"restore_helpers",restore):
            for role in ROLES:
                motor = cross.Override(prefix) if role=="after10" else None
                z = T.fast.short_grade(c,s,motor)
                assert z["legal"] in (0,1)
                if motor:
                    assert z["commands"][:10]==prefix
                    assert z["observed"][:11]==[v["x"] for v in r["public_demonstration"][t:t+11]]
                results[role] = z
    finally:
        s["plant"].restore(a)
        restore(s["helpers"])
        a.model.geom_rgba[:] = s["color"]
    return dict(cut=cut,results=results)


def play(g):
    start = process_time()
    r = _read(Path(g["file"]))["record"]
    card = r["placements"]["card"]
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(r["shot"],card=card)
    a.partner.reset(seed=card["seed"])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    pupil = A.skill.P.Player("learned")
    pupil.heads = leave_out(g["index"])
    ref = np.array(_read(teacher.PLAN)["ready"])
    cases = {c["t"]:c for c in g["cases"]}
    rows = []
    paid = 0
    with patch.object(S.M.C.core,"draw",teacher.motor.draw),teacher.far.enabled([]):
        for t,sent in enumerate(r["actions"]):
            q = a.joints.copy()
            _,x,_,_,_ = eye.step(t,wide,q)
            recorded = r["public_demonstration"][t]
            assert q.tolist()==recorded["q"] and ref.tolist()==recorded["ref"],("body",g["id"],t)
            assert (None if x is None else x.tolist())==recorded["x"],("optics",g["id"],t)
            u = pupil.command(x,q,ref,stride,lo,hi)
            if t in cases:
                assert pupil.prior.age==0
                rows.append(fork(cases[t],a,rig,eye,pupil,ref,x,q,u,prev,r))
            _,_,done,cap,info = a.exchange(np.array(sent),S.MP.FAR_COMMAND)
            paid = sum(v["legal"] for v in rally_outcomes(a.events))
            if paid==len(cases):
                break
            assert not (done or cap)
            prev = q
            ref = np.clip(ref+stride*sent,lo,hi)
    assert len(rows)==len(cases)==paid
    assert digest_json(a.events)==digest_json(r["events"][:len(a.events)])
    return dict(rows=rows,steps=t+1,prefix=digest_json(r["actions"][:t+1]),events=digest_json(a.events),
                n_events=len(a.events),cpu=process_time()-start,index=g["index"],protocol=_hash(PLAN))


def run(part):
    p = check()
    S.C.worker([part])
    for g in p["games"][part::4]:
        f = ROOT/f'game-{g["index"]:02}.json.gz'
        if not f.exists():
            _write(f,play(g))
        z = _read(f)
        assert z["protocol"]==_hash(PLAN)
        print(g["id"],[[int(v["legal"]) for v in row["results"].values()] for row in z["rows"]],round(z["cpu"],1),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
