"""Retrieve a practiced approach from vision and reach its two intermediate arm states."""
import os,sys
from pathlib import Path
from time import process_time

import numpy as np
from . import tt692_reaching as I, tt686_continual_repair as L, tt687_crossover as C
from .tt4_transfer_trial import _read,_write,_hash

B,D,T,F,R = I.B,I.D,I.T,I.F,I.E.R
ROOT = Path("artifacts/tt693_recall_route")
PLAN = ROOT/"protocol.json"
BANK = ROOT/"paths.npz"
ROLES = ("copy","absolute","ramp","inverse")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = C.check()
    I.check()
    learn = _read(L.ROOT/"stage-0.json.gz")["attempts"]
    paid = [r["i"] for r in learn if r["events"][0] in ("kept","coached","restored")]
    assert len(paid)==103
    files = [Path(__file__),Path(I.__file__),I.PLAN,I.ROOT/"summary.json",L.PLAN,L.ROOT/"stage-0.json.gz",
             C.PLAN,C.A,L.A.C.B.BANK,I.S.MODEL,T.MODEL,T.PLAN,Path(R.__file__),F.F.CPP]
    _write(PLAN,dict(pairs=p["pairs"],paid=paid,other=L.check()["steps"][1],
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Start at the first cue. Store the public +5 and +10 states of the 103 paid A "
               "episodes in TT686. At each of the first two five-tick decisions recall the nearest "
               "episode by the current six optical values alone. Execute the next five commands with "
               "the expanded TT692 inverse aimed at its attained endpoint, ramp to its reference, "
               "track its recorded references or copy its signed commands. At +10 use the same "
               "TT686 correction and feedback for every role. First give all 116 A visual histories "
               "a different initial body as paired in TT687. Test the original camera history and "
               "also two changes of sideways speed preserving projected width as TT686 applied "
               "to every available packet. Do not provide the source ID or target body at test. "
               "Also measure the same frozen policies on the 101 untouched B arrivals, one evaluation "
               "per policy per arrival, plus original TT553 preparation with TT686 finish. All "
               "rehearsals are nominal. No live play or qualification.",
        gate="For evidence of local reuse require the inverse to beat each alternative by >=6 "
             "legal on the 232 perturbed observations and earn >=90 legal on the changed-body "
             "originals. Further require >=4 gains net over original preparation and >=2 net "
             "over all three alternatives on B before pursuing native deployment."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def fit():
    check()
    start = process_time()
    limits = D.prior.limits()
    early,recent = I.corpus()
    with np.load(I.S.MODEL) as z:
        extra = I.practice(early,limits,(z["a"],z["b"],z["readout"]))
    np.savez_compressed(BANK,paths=np.vstack([early,recent,extra]))
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),bank=_hash(BANK),cpu=process_time()-start))


def state(h,j):
    return B.body(h[j]["q"],h[j-1]["q"],h[j]["ref"])


class Route:
    def __init__(self,history,inverse,limits):
        self.inv,self.stride = inverse,limits[0]
        self.keys = np.array([[L.V.L.key(h[j]["x"]) for h in history] for j in (14,19)])
        self.ends = np.array([[state(h,j) for h in history] for j in (19,24)])
        self.path = np.array([[r["ref"] for r in h[14:25]] for h in history])

    def control(self,role):
        ids = []
        def action(i,x,q,prev,ref):
            step,part = divmod(i,5)
            if part==0:
                ids.append(np.argmin(np.sum((self.keys[step]-L.V.L.key(x))**2,axis=1)))
            k = ids[-1]
            if role=="inverse":
                return self.inv.issue(part,B.body(q,prev,ref),self.ends[step,k])
            if role=="ramp":
                rate = (self.path[k,(step+1)*5]-ref)/(5-part)/self.stride
            elif role=="absolute":
                rate = (self.path[k,i+1]-ref)/self.stride
            elif role=="copy":
                rate = (self.path[k,i+1]-self.path[k,i])/self.stride
            else:
                raise ValueError(role)
            return np.r_[np.clip(rate[:5],-.8,.8),0.]
        return action,ids


def mix(src,dst,speed):
    return [dict(v,x=L.V.rotate(s["x"],speed,True).tolist()
                 if s["x"] is not None and s["x"][4]<-.85 else s["x"])
            for s,v in zip(src["history"][:25],dst["history"][:25],strict=True)]


def test(g,h,actor,mem,route,limits,ordinary):
    k = L.V.L.key(h[-1]["x"])
    d = actor.opt.predict(k)[-50:]+mem.delta(k)
    scores = []
    for role in ROLES:
        control,ids = route.control(role)
        body = R.prepare(g,h,limits,control)
        if role=="copy":
            used = list(map(int,ids))
        assert list(ids)==used
        scores.append(L.grade(g,actor,body,limits[0],[d])[0].tolist())
    if ordinary:
        x,body = L.prepare(g,dict(history=h))
        scores.append(L.grade(g,actor,body,limits[0],[d])[0].tolist())
    return dict(used=used,scores=scores)


def run(part):
    os.sched_setaffinity(0,{part})
    p = check()
    assert _read(ROOT/"fit.json")["bank"]==_hash(BANK)
    data = _read(L.A.C.B.BANK)["rows"]
    F.F.compiled()
    limits,actor,mem = D.prior.limits(),T.Policy(),C.restore()
    with np.load(BANK) as z:
        inv = I.Inverse(z["paths"],limits[0])
    route = Route([data[i]["history"] for i in p["paid"]],inv,limits)
    out = []
    with D.E.grade_environment() as g:
        for i,j,_ in p["pairs"][part::4]:
            start = process_time()
            probes = [test(g,mix(data[i],data[j],speed),actor,mem,route,limits,False)
                      for speed in (0.,-L.SPEED,L.SPEED)]
            out.append(dict(i=i,group="A",probes=probes,cpu=process_time()-start))
        for i in p["other"][part::4]:
            start = process_time()
            v = test(g,data[i]["history"][:25],actor,mem,route,limits,True)
            out.append(dict(i=i,group="B",probes=[v],cpu=process_time()-start))
    _write(ROOT/f"practice-{part}.json.gz",dict(protocol=_hash(PLAN),rows=out,bank=_hash(BANK)))
    print(len(out))


def report():
    p = check()
    rows,files = {},{}
    for f in sorted(ROOT.glob("practice-*.json.gz")):
        v = _read(f)
        assert v["protocol"]==_hash(PLAN) and v["bank"]==_hash(BANK)
        files[f.name] = _hash(f)
        for r in v["rows"]:
            assert r["i"] not in rows
            rows[r["i"]] = r
    assert len(rows)==217
    aa = [rows[i]["probes"] for i,_,_ in p["pairs"]]
    bb = [rows[i]["probes"][0] for i in p["other"]]
    groups = dict(original=[r[0] for r in aa],angles=[v for r in aa for v in r[1:]],other=bb)
    stats = {}
    for k,vs in groups.items():
        x = np.array([r["scores"] for r in vs])
        ok = x[:,:,1].astype(bool)
        stats[k] = dict(legal=ok.sum(0).tolist(),high=((x[:,:,2]>=1.)&ok).sum(0).tolist(),
                        same=sum(v["used"][0]==v["used"][1] for v in vs),
                        gained=(ok[:,3:4]&~ok).sum(0).tolist(),lost=(~ok[:,3:4]&ok).sum(0).tolist())
    a,b,c = [s["legal"] for s in stats.values()]
    local = a[3]>=90 and b[3]>=max(b[:3])+6
    transfer = c[3]>=max(c[:3])+2 and c[3]>=c[4]+4
    info = dict(stats=stats,local=local,transfer=transfer,advance=local and transfer,
                cpu=sum(r["cpu"] for r in rows.values()))
    print(info)
    _write(ROOT/"summary.json",dict(info,files=files,protocol=_hash(PLAN),bank=_hash(BANK)))


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
        fit()
    elif sys.argv[1]=="report":
        report()
    else:
        run(int(sys.argv[1]))
