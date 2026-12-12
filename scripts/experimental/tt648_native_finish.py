"""Live opening calibration of TT645's direct finish on a third historical cohort."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt645_independent_finish as D, tt612_overlap as history
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt648_native_finish")
PLAN = ROOT/"protocol.json"
A,S = D.T.A,D.T.S


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    D.check()
    s = _read(D.ROOT/"summary.json")
    assert s["chosen"]=="prior" and s["advance"]
    p = history.check()
    paths = [Path(__file__),Path(D.__file__),D.PLAN,D.ROOT/"summary.json",D.E.fit.MODEL,
             history.PLAN,history.ROOT/"summary.json",Path(A.__file__)]
    for c in p["cases"]:
        paths.extend(history.ROOT/f'{c["id"]}-{r}.json.gz' for r in ("stock","overlap"))
    _write(PLAN,dict(cases=p["cases"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="All 24 TT595 stock openings from TT612. TT553 live through +9, selected TT645 prior on public "
               "packet at +10, then follow only the predicted ten references until optical exit or +20. "
               "Run actual TT553 on the next offer. No teacher or nominal model in the control path. After "
               "native play, compare TT641 nominal predictions from earlier observations alone with actual "
               "scores. Reissue all changed labels vs TT553 including losses.",
        gate="Calibration only. Require >=21/24 paid, <=1 stock success lost, no fewer following legal than "
             "stock and higher opening count than TT612 overlap for a live improvement. Require at most two "
             "model disagreements and at least two of any three observed faults recognized to trust this "
             "forecast on the new action family. No full streak promotion in this experiment."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    D.check()
    return p


class Player:
    def __init__(self,expert):
        self.expert = expert
        self.i = 0
        self.targets = None

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        i = self.i
        self.i += 1
        if i==10 and x is not None and x[4]<-.85:
            k = D.E.T.J.key(x,q,ref,prev)
            self.targets = q[:5]+self.expert.predict(k).reshape(D.N,5)
        if self.targets is None or not 10<=i<20:
            return u
        desired = np.clip(self.targets[i-10],lo[:5],hi[:5])
        return np.r_[np.clip((desired-ref[:5])/stride[:5],-.8,.8),0.]


def play(c,expert):
    stock = _read(history.ROOT/f'{c["id"]}-stock.json.gz')
    src = A.grade_record(c["origin"],c["point"])
    trace = []
    build = A.roi.observer
    def watched(*args):
        eye = build(*args)
        step = eye.step
        def read(t,wide,q):
            result = step(t,wide,q)
            x = result[1]
            trace.append(dict(q=q.tolist(),x=None if x is None else x.tolist()))
            return result
        eye.step = read
        return eye
    with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
        with patch.object(A.roi,"observer",watched):
            s = A.snapshot(c)
        assert s["cut"]==stock["cut"]
        actor = Player(expert)
        with patch.object(A.skill,"direct",actor):
            r = A.branch(c,"prior",None,{"prior":None},s)
    assert r["scorable"] and r["target"]["incoming"]==c["arrival"]
    assert r["actual_suffix"][:10]==stock["actual_suffix"][:10]
    t = r["cut"]["t"]
    assert len(trace)==t+1
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    stride,lo,hi = D.prior.limits()
    for j,v in enumerate(trace):
        v["ref"] = ref.tolist()
        ref = np.clip(ref+stride*np.array(src["actions"][j]),lo,hi)
    assert trace[-1]["ref"]==r["cut"]["ref"]
    return dict(r,history=trace[t-14:t]+r["public_suffix"][:11],
                targets=actor.targets.tolist() if actor.targets is not None else None)


def run(part):
    p = check()
    expert = D.Basis().expert
    S.C.worker([part])
    for c in p["cases"][part::4]:
        f = ROOT/f'{c["id"]}-prior.json.gz'
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        start = process_time()
        r = play(c,expert)
        _write(f,dict(r,protocol=_hash(PLAN),cpu=process_time()-start))
        print(c["id"],r["target"]["legal"],r["target"]["next_legal"],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
