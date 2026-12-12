"""Native pilot of a direct optical servo acting across preparation and finish."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt655_factored_feedback as T
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

B,D = T.B,T.D
C = B.T.C
A,S = C.A,C.S
ROOT = Path("artifacts/tt658_visual_servo")
PLAN = ROOT/"protocol.json"
BANK = ROOT/"bank.npz"
ROLES = ("rate","early","late","full")
CLOCKS = (0,5,10,15)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    p = C.check()
    cases = p["cases"]
    options = {}
    for i,c in enumerate(cases):
        options.setdefault(c["parent"],[]).append(i)
    parents = sorted(options,key=lambda v:(any(cases[i]["paid"] for i in options[v]),digest_json([658,v])))
    faults = [v for v in parents if any(not cases[i]["paid"] for i in options[v])][:12]
    selected = []
    for v in parents:
        ids = [i for i in options[v] if cases[i]["paid"]==(v not in faults)]
        selected.append(min(ids,key=lambda i:digest_json([658,i])))
    assert len(selected)==24 and sum(cases[i]["paid"] for i in selected)==12
    files = [Path(__file__),Path(C.fast.__file__),Path(A.__file__),C.PLAN,T.PLAN,T.MODEL,
             T.ROOT/"practice.json",Path("artifacts/tt657_contrast_memory/summary.json"),
             *[B.T.source(i) for i in selected]]
    _write(PLAN,dict(selected=selected,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="One receive per TT634 parent. Twelve TT553 failures, twelve controls. Live native short "
               "practice with TT610 and the original pupil through the public cue. Optical drives learned "
               "at ages 0,5,10,15 on TT476. Read a new ten-control drive when an inward optical packet is "
               "visible at those clocks. Fall back to previous drive until exhausted. Compare rates alone, "
               "TT655-style feedback on first or last ten controls, and full feedback throughout. Track "
               "every issued action and verify matched arrivals. TT553 and late TT612 from TT634 receipts.",
        gate="Full feedback must retain >=11/12, rescue >=8/12, and exceed each of rates alone, early, late "
             "and TT612 overlap. Only then pursue the whole approach on distinct real practice. No selection "
             "by native state, outcome or future packets. Short grades cannot establish qualification."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    T.check()
    return p


def fit():
    check()
    start = process_time()
    stride = D.prior.limits()[0][:5]
    with np.load(T.MODEL) as z:
        gain = z["gain"]
        frozen = z["values"]
    data = {i:[] for i in CLOCKS}
    for g in _read(T.PLAN)["games"]:
        for obs,t,j,k,path in D.E.T.examples(g):
            for i in CLOCKS:
                at = t-10+i
                x = obs[at]["x"]
                if x is None or x[4]>=-.85:
                    continue
                s = np.stack([B.body(obs[l]["q"],obs[l-1]["q"],obs[l]["ref"]) for l in range(at,at+10)])
                r = np.stack([v["ref"][:5] for v in obs[at:at+11]])
                u = np.diff(r,axis=0)/stride
                assert np.abs(u).max()<=.800001
                key = D.E.T.J.key(x,obs[at]["q"],obs[at]["ref"],obs[at-1]["q"])[:6]
                data[i].append((key,u,u+s@gain.T))
    arrays = {}
    for i,rows in data.items():
        assert len(rows)>=80
        arrays[f"x{i}"] = np.array([r[0] for r in rows])
        arrays[f"y{i}"] = np.array([r[1:] for r in rows])
    np.testing.assert_array_equal(arrays["y10"],frozen[:,[0,2]])
    np.savez_compressed(BANK,**arrays,gain=gain)
    counts = {str(i):len(v) for i,v in data.items()}
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),bank=_hash(BANK),cpu=process_time()-start,counts=counts))
    print(counts)


class Bank:
    def __init__(self):
        z = _read(ROOT/"fit.json")
        assert z["protocol"]==_hash(PLAN) and z["bank"]==_hash(BANK)
        with np.load(BANK) as d:
            self.gain = d["gain"]
            self.heads = {i:D.E.T.J.Prior(d[f"x{i}"],d[f"y{i}"]) for i in CLOCKS}


class Player:
    def __init__(self,bank,role):
        self.bank,self.role = bank,role
        self.tick = 0
        self.start = -10
        self.trace = []

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        i = self.tick
        self.tick += 1
        if i>=20 or (self.role=="early" and i>=10) or (self.role=="late" and i<10):
            return u
        if i in CLOCKS and x is not None and x[4]<-.85:
            k = D.E.T.J.key(x,q,ref,prev)[:6]
            self.drive = self.bank.heads[i].predict(k).reshape(2,10,5)
            self.start = i
        j = i-self.start
        if j>=10:
            return u
        state = B.body(q,prev,ref)
        y = self.drive[0,j] if self.role=="rate" else self.drive[1,j]-self.bank.gain@state
        self.trace.append(dict(i=i,start=self.start,state=state.tolist()))
        return np.r_[np.clip(y,-.8,.8),0.]


def play(c,i,bank):
    start = process_time()
    old = _read(B.T.source(i))
    s = A.snapshot(c)
    assert all(s["cut"][k]==v for k,v in old["cut"].items())
    out = {}
    for role in ROLES:
        mod = Player(bank,role)
        v = C.fast.short_grade(c,s,mod)
        assert v["legal"] in (0,1)
        if role=="late":
            assert v["commands"][:10]==old["results"]["stock"]["base"]["commands"][:10]
        out[role] = dict(v,trace=mod.trace)
    assert out["early"]["commands"][:10]==out["full"]["commands"][:10]
    return dict(i=i,parent=c["parent"],arrival=c["arrival"],out=out,cpu=process_time()-start)


def run(part):
    p = check()
    cases = _read(C.PLAN)["cases"]
    bank = Bank()
    S.C.worker([part])
    for i in p["selected"][part::4]:
        f = ROOT/f"case-{i:02}.json.gz"
        if not f.exists():
            with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
                _write(f,dict(play(cases[i],i,bank),protocol=_hash(PLAN)))
        assert _read(f)["protocol"]==_hash(PLAN)
        print(i,flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    if v=="design":
        design()
        fit()
    else:
        run(int(v))
