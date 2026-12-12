"""Replicate TT700's exploratory pooled reflex on separate native arrivals."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt700_centering_reflex as M, tt668_native_crossover as N
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T,D,C = M.T,M.D,M.C
A,S,O = N.A,N.S,N.O
ROOT = Path("artifacts/tt701_native_centering")
PLAN = ROOT/"protocol.json"
ROLES = ("unchanged","pooled","opposite")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    M.check()
    prior = M.ROOT/"practice.json"
    assert _read(prior)["legal"]==[11,15,16,7]
    estimates = M.R.ROOT/"summary.json"
    offset = _read(estimates)["data"]["transfer"]["estimate"]
    rows = list(D.prior.records("transfer"))
    active = [i for i,x in enumerate(offset) if x>=.06]
    assert len(rows)==178 and len(active)==19
    files = [Path(__file__),Path(M.__file__),Path(N.__file__),Path(O.__file__),M.PLAN,M.MODEL,prior,
             estimates,D.T.PLAN,C.S.MODEL,T.MODEL,*[Path(r["case"]["origin"]) for r in rows],
             *[D.T.path(g) for g in _read(D.T.PLAN)["games"] if g["role"]=="transfer"]]
    _write(PLAN,dict(active=active,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="TT700 context failed. Replicate its better exploratory control, the mean inverse, "
        "on every TT571 arrival with a TT699 predicted offset >=60mm. The offset and baseline "
        "nominal results are known. Freeze this separate test before observing any treatment "
        "here. Reissue native signed prefixes, verify body readings, use TT643 archived optical "
        "input at cue+10, then issue ten direct drives with native encoder feedback. Compare the "
        "same approaching arm with no correction and the opposite correction. Hold after the ten "
        "ticks until actual fault or legal return. Reissue every signed finish. No claim of "
        "continued play, clearance certification, online learning or fresh performance.",
        gate="Require >=3 net native recoveries vs unchanged, <=1 lost legal shot, >opposite "
        "and no fewer than the historic TT553 legal count on all 19 flagged cases. Otherwise stop."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    M.check()
    return p


class Reflex:
    def __init__(self):
        self.actor = T.Policy()
        self.mapper = C.O.BodyMap()
        self.limits = D.prior.limits()
        with np.load(C.S.MODEL) as z:
            self.model = z["a"],z["b"],z["readout"]
        with np.load(M.MODEL) as z:
            self.mean = z["gain"].mean(0)

    def command(self,x,q,previous,ref):
        k = D.E.T.J.key(x,q,ref,previous)
        s = T.B.body(q,previous,ref)
        base = self.actor.opt.predict(k[:6])[-50:]
        z = M.projection(s[None,:],np.asarray(x)[None,:],base[None,:],self.actor,self.limits,
                         self.model,self.mapper)[0]
        return base,M.correction(z,self.mean),float(z[4])


def restore(row):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    c = row["case"]
    pt = A.grade_record(c["origin"],c["point"])
    a.launch(pt["shot"],card=pt["card"])
    a.partner.reset(seed=pt["card"]["seed"])
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    t = row["onset"]+10
    assert row["prefix"]==digest_json(pt["actions"][:t])
    for j,u in enumerate(pt["actions"][:t]):
        prev = a.joints.copy()
        done,cap,_ = O.advance(a,u)
        assert not done and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    h = row["history"]
    assert ref.tolist()==h[24]["ref"] and a.joints.tolist()==h[24]["q"] and prev.tolist()==h[23]["q"]
    return O.save(a)


def run(part):
    p = check()
    rows = list(D.prior.records("transfer"))
    old = _read(M.R.ROOT/"summary.json")["data"]["transfer"]["estimate"]
    S.C.worker([part])
    reflex = Reflex()
    for i in p["active"][part::4]:
        f = ROOT/f"trial-{i:03}.json.gz"
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        start = process_time()
        r = rows[i]
        c,h = r["case"],r["history"][:25]
        base,change,offset = reflex.command(h[-1]["x"],h[-1]["q"],h[-2]["q"],h[-1]["ref"])
        assert abs(old[i]-offset)<1.e-10 and offset>=.06
        with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
            state = restore(r)
            results = [N.execute(c,state,h,drive.reshape(10,5),reflex.actor,True)
                       for drive in (base,base+change,base-change)]
        _write(f,dict(protocol=_hash(PLAN),i=i,parent=c["parent"],stock=c["paid"],arrival=c["arrival"],
                      offset=offset,results=results,cpu=process_time()-start))
        print(i,flush=True)


def stats(ok,stock):
    n = ok.sum(0)
    gain = (ok&~ok[:,:1]).sum(0)
    loss = (~ok&ok[:,:1]).sum(0)
    advance = bool(n[1]>=n[0]+3 and loss[1]<=1 and n[1]>n[2] and n[1]>=sum(stock))
    return dict(legal=n.tolist(),gain=gain.tolist(),lost=loss.tolist(),stock=int(sum(stock)),advance=advance)


def report():
    p = check()
    files = [ROOT/f"trial-{i:03}.json.gz" for i in p["active"]]
    rows = [_read(f) for f in files]
    assert all(v["protocol"]==_hash(PLAN) and v["i"]==i for i,v in zip(p["active"],rows,strict=True))
    assert all(z["replayed"] for v in rows for z in v["results"])
    assert len({r["arrival"] for r in rows})==len(rows)
    ok = np.array([[z["legal"] for z in v["results"]] for v in rows],bool)
    result = dict(stats(ok,[v["stock"] for v in rows]),parents=len({r["parent"] for r in rows}),
                  cpu=sum(v["cpu"] for v in rows),roles=ROLES)
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN),files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    cmd = sys.argv[1]
    if cmd in ("design","report"):
        globals()[cmd]()
    else:
        run(int(cmd))
