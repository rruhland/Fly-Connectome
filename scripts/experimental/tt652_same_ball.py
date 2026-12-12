"""Native training intervention. Transfer identical motor tapes between two postures on one sight."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt634_preparation as C, tt645_independent_finish as D
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

A,S = C.A,C.S
ROOT = Path("artifacts/tt652_same_ball")
PLAN = ROOT/"protocol.json"
MODES = ("own","rate","reference","relative")
N = 16


def source(i):
    return C.ROOT/f"trial-{i:02}.json.gz"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = C.check()
    files = [Path(__file__),Path(A.__file__),Path(C.__file__),C.PLAN,D.T.PLAN,
             Path(C.fast.__file__),Path(S.C.__file__),D.T.ROOT/"summary.json"]
    files.extend(source(i) for i in range(len(p["cases"])))
    files.extend(sorted({Path(c["origin"]) for c in p["cases"]}))
    _write(PLAN,dict(cases=p["cases"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Use every TT634 same-ball pair. Verify matching archived optical estimates through +10. "
               "Reissue exact prefixes, both preparations, then all three original end movements, requiring "
               "exact native events. Cross each finish onto the other posture as rates, absolute references, "
               "or displacements relative to observed encoders at +10. Respect actuator limits, issue at most "
               "16 controls and then hold. No new observations after +10 used for transfer. Teacher and saved "
               "trajectories are training interventions only. Count per arrival as well as per tape.",
        gate="Require exact replay of all 354 originals. If any common coordinate loses <=5 percent of "
             "successful source tapes and matches the original total within 5 percent, pursue posture-invariant "
             "recall. Else test feedback compensation on posture changes. These are correlated development "
             "receives only and score no continuation or streak."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def save(a):
    return A.State(a),A.freeze_helpers(),a.model.geom_rgba.copy()


def load(a,state):
    plant,aux,color = state
    plant.restore(a)
    A.restore_helpers(aux)
    a.model.geom_rgba[:] = color


def advance(a,u):
    _,_,end,cap,info = a.exchange(np.asarray(u),S.MP.FAR_COMMAND)
    return end,cap,info


def prepare(c,z):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    pt = A.grade_record(c["origin"],c["point"])
    a.launch(pt["shot"],card=pt["card"])
    a.partner.reset(seed=pt["card"]["seed"])
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    cut = z["cut"]
    t = cut["t"]
    assert cut["prefix"]==digest_json(pt["actions"][:t])
    for u in pt["actions"][:t]:
        end,cap,_ = advance(a,u)
        assert not end and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    assert ref.tolist()==cut["ref"] and a.joints.tolist()==cut["q"]
    initial = save(a)
    states,history = {},{}
    observed = z["results"]["stock"]["base"]["observed"][:11]
    assert len(observed)==11 and observed[-1] and observed[-1][4]<-.85
    for prep in C.PREP:
        load(a,initial)
        r = ref.copy()
        h = []
        tape = z["commands"] if prep=="guide" else pt["actions"][t:t+10]
        for v in z["results"][prep].values():
            assert v["observed"][:11]==observed and v["commands"][:10]==tape
        for j,x in enumerate(observed):
            h.append(dict(q=a.joints.tolist(),ref=r.tolist(),x=x))
            if j<10:
                end,cap,_ = advance(a,tape[j])
                assert not end and not cap
                r = np.clip(r+stride*tape[j],lo,hi)
        states[prep] = save(a)
        history[prep] = h
    return states,history


def transfer(commands,mode,src,dst,limits):
    stride,lo,hi = limits
    if mode in ("own","rate"):
        return np.array(commands[:N])
    if mode not in ("reference","relative"):
        raise ValueError(mode)
    offset = np.subtract(dst["q"],src["q"]) if mode=="relative" else np.zeros(6)
    s,r = np.array(src["ref"]),np.array(dst["ref"])
    path = []
    for u in commands[:N]:
        s = np.clip(s+stride*u,lo,hi)
        v = np.clip((np.clip(s+offset,lo,hi)-r)/stride,-.8,.8)
        v[5] = 0.
        r = np.clip(r+stride*v,lo,hi)
        path.append(v)
    return np.asarray(path)


def branch(c,state,tape):
    a = S.M.WORLD[0][0]
    load(a,state)
    assert np.max(np.abs(tape))<=.8000001 and np.max(np.abs(tape[:,5]))<1.e-12
    for j in range(170):
        end,cap,info = advance(a,tape[j] if j<len(tape) else np.zeros(6))
        assert not cap
        if end or any(e["kind"]=="legal_return" and e["side"]==1 for e in info["events"]):
            break
    offers = rally_outcomes(a.events)
    assert len(offers)==c["leg"]+1 and offers[-1]["reward"] is not None
    d = a.point_placements()["delivered"][c["leg"]]
    assert A.receipts.arrival(a.events,d)==c["arrival"]
    hit = d["near_contact"]
    return dict(legal=offers[-1]["legal"],events=digest_json(a.events),ticks=j+1,
                hit=hit["step"] if hit else None,commands=digest_json(tape.tolist()))


def trial(i,c):
    start = process_time()
    z = _read(source(i))
    assert z["protocol"]==_hash(C.PLAN)
    limits = S.M.WORLD[0][1][2:]
    states,h = prepare(c,z)
    prefix = process_time()-start
    rows = []
    for dst,other in (C.PREP,C.PREP[::-1]):
        for name in C.FINISH:
            results = {}
            for mode in MODES:
                src = dst if mode=="own" else other
                receipt = z["results"][src][name]
                actions = receipt["commands"][10:]
                assert not np.any(actions[N:])
                tape = transfer(actions,mode,h[src][-1],h[dst][-1],limits)
                result = branch(c,states[dst],tape)
                if mode=="own":
                    assert result["events"]==receipt["events"] and result["legal"]==receipt["legal"]
                results[mode] = result
            rows.append(dict(dst=dst,finish=name,results=results,source=bool(z["results"][other][name]["legal"])))
    return dict(i=i,parent=c["parent"],arrival=c["arrival"],history=h,rows=rows,prefix=prefix,cpu=process_time()-start)


def run(part):
    p = check()
    S.C.worker([part])
    for i in range(part,len(p["cases"]),4):
        with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
            f = ROOT/f"case-{i:02}.json.gz"
            if not f.exists():
                _write(f,dict(trial(i,p["cases"][i]),protocol=_hash(PLAN)))
            assert _read(f)["protocol"]==_hash(PLAN)
            print(i,flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
