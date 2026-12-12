"""Can one successful practiced movement teach many oblique visual approaches?"""
from pathlib import Path
from time import process_time
import os,sys
import numpy as np

from . import tt674_crossing_skill as C
from .tt4_transfer_trial import _read,_write,_hash

D,L,T,F = C.D,C.L,C.T,C.F
A = C.H.P.M.donors
ROOT = Path("artifacts/tt675_angle_practice")
PLAN = ROOT/"protocol.json"
SPEED = .75


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    C.check()
    assert not _read(C.ROOT/"practice.json")["advance"]
    L.T.check()
    with np.load(A.BANK) as z:
        group = z["group"]
    rng = np.random.default_rng(675)
    selected = []
    for g in np.unique(group):
        i = np.where(group==g)[0]
        selected.extend(rng.permutation(i)[:24].tolist())
    files = [Path(__file__),C.PLAN,C.ROOT/"practice.json",L.T.PLAN,L.T.MODEL,A.BANK,Path(T.__file__),
             Path(F.__file__),F.CPP,Path(D.T.fast.__file__),Path(D.E.T.__file__)]
    _write(PLAN,dict(selected=sorted(selected),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Training only. Sample up to 24 of the 960 paid TT476 drives per game. At the public "
               "+10 sight change the nominal lateral velocity by +/-0.75 m/s. Compare keeping position "
               "with offsetting the lateral position to keep projected width fixed at y=-1.53 m. "
               "Replay the same feedback drive in the isolated grader. Also compare TT655 trained "
               "without the current game under the new public packet. Keep all failures. No simulated "
               "action can qualify as an actual legal return. The repositioned optical and arm states "
               "need not be jointly reachable in preceding course play.",
        gate="To pursue learning from widened angles require >=80% nominal legal for preserved crossing, "
             ">=10 percentage point gain vs unshifted positions and >=7 points over omitted-game TT655 "
             "under the altered sight, plus >=10 point advantage on legal with predicted setup >=1m "
             "over omitted-game. If passed, check transfer to existing real pupil observations without "
             "any modification of test inputs."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def rotate(x,dv,preserve):
    out = np.array(x,dtype=float)
    if preserve:
        out[0] -= dv*(-1.53-out[1])/out[4]
    out[3] += dv
    return out


def grade(grader,obs,t,drive,gain,prior,stride):
    cur = obs[t]
    x = np.array(cur["x"])
    q,prev,ref = np.array(cur["q"]),np.array(obs[t-1]["q"]),np.array(cur["ref"])
    D.T.fast.load_state(grader,obs,t)
    twin = grader.engine.twin
    np.testing.assert_array_equal(np.r_[twin.ball,twin.velocity],x)
    def issue(y,compare):
        twin.ball[:] = y[:3]
        twin.velocity[:] = y[3:]
        options = [drive]
        if compare:
            options.append(prior.predict(L.key(y)).reshape(10,5))
        return T.grade(grader,np.stack(options),gain,q,prev,ref,stride)
    original = issue(x,True)
    cases = []
    for v in (-SPEED,SPEED):
        moved = rotate(x,v,True)
        raw = issue(rotate(x,v,False),False)
        alt = issue(moved,True)
        cases.append(dict(x=moved.tolist(),raw=raw[0].tolist(),same=alt[0].tolist(),pred=alt[1].tolist()))
    return dict(original=original.tolist(),cases=cases)


def run(part):
    os.sched_setaffinity(0,{part})
    p = check()
    f = ROOT/f"test-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    F.compiled()
    stride = D.prior.limits()[0]
    with np.load(L.T.MODEL) as z,np.load(A.BANK) as b:
        x,y,gain,group = z["x"][:,:6],z["values"][:,2],z["gain"],b["group"]
    use = set(p["selected"][part::4])
    out = []
    i = -1
    with D.E.grade_environment() as grader:
        for game in _read(L.T.PLAN)["games"]:
            mask = group!=game["index"]
            bank = D.E.T.J.Prior(x[mask],y[mask])
            for obs,t,j,k,path in D.E.T.examples(game):
                i += 1
                if i not in use:
                    continue
                assert group[i]==game["index"]
                np.testing.assert_array_equal(x[i],k[:6])
                start = process_time()
                results = grade(grader,obs,t,y[i],gain,bank,stride)
                out.append(dict(i=i,group=int(group[i]),results=results,cpu=process_time()-start))
    assert [r["i"] for r in out]==sorted(use)
    _write(f,dict(protocol=_hash(PLAN),rows=out))
    print(len(out))


def report():
    p = check()
    files = [ROOT/f"test-{p}.json.gz" for p in range(4)]
    rows = []
    for f in files:
        v = _read(f)
        assert v["protocol"]==_hash(PLAN)
        rows.extend(v["rows"])
    assert sorted(r["i"] for r in rows)==p["selected"]
    cases = [v for r in rows for v in r["results"]["cases"]]
    stats = {}
    def count(y):
        return dict(legal=int(y[:,1].sum()),high=int((y[:,2]>=1.).sum()),n=len(y))
    for role in ("same","raw","pred"):
        stats[role] = count(np.array([v[role] for v in cases]))
    for i,k in enumerate(("teacher","prior")):
        stats[k] = count(np.array([v["results"]["original"][i] for v in rows]))
    a,b,c = [stats[k] for k in ("same","raw","pred")]
    n = len(cases)
    advance = (a["legal"]>=.8*n and a["legal"]-b["legal"]>=.1*n and a["legal"]-c["legal"]>=.07*n
               and a["high"]-c["high"]>=.1*n)
    result = dict(stats=stats,advance=advance,cpu=sum(r["cpu"] for r in rows))
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN),files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    arg = sys.argv[1]
    if arg=="design":
        design()
    elif arg=="report":
        report()
    else:
        run(int(arg))
