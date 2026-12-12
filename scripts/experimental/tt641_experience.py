"""Measure late-control learning curves at fixed public sensor states without running a court."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from time import process_time
import os

import numpy as np

from . import tt640_report as fit, tt38_joint_mpc as nominal
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt641_experience")
PLAN = ROOT/"protocol.json"
T = fit.T
DOSES = (120,240,480,960)
SEEDS = (64101,64102,64103)


class Grader:
    """Only the nominal observation and scoring components, with no search or camera renderer."""
    begin = nominal.MPC.begin
    trial = nominal.MPC.trial
    serial = 0

    def __init__(self):
        self.engine = nominal.OpticalClinic(body=True)


@contextmanager
def grade_environment():
    # The live teacher worker sets this posture around every body reset.
    with nominal.centered(_read(T.fast.teacher.PLAN)["ready"]):
        g = Grader()
        try:
            yield g
        finally:
            g.engine.twin.close()


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = fit.check()
    files = [Path(__file__),Path(nominal.__file__),fit.FIT,fit.MODEL,T.ROOT/"summary.json",
             *sorted(T.ROOT.glob("test-*.json.gz"))]
    _write(PLAN,dict(games=[p["games"][j] for j in T.HELD],seeds=SEEDS,doses=DOSES,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Hold the TT640 ordinary controller fixed and change the number of learned trajectories. "
               "Three random nested curricula from the same 960 examples, same 250 test strokes on four other "
               "teacher releases. Same nominal late reference test. Require the stripped grader to reproduce "
               "all 500 TT640 ordinary and teacher labels and costs. Compare both return probability and joint "
               "error across doses. Repeated curricula are not additional test arrivals.",
        gate="Look for >=2 percentage point improvement per doubling from 240 to 480 and from 480 to 960 "
             "averaged over curricula, and no reversal on the largest held game. Only then prioritize sourcing "
             "more demonstrations for this architecture. Retain the lightweight grader only on replay parity."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p["pins"].items())
    fit.check()
    return p


def models():
    out = []
    with np.load(fit.MODEL) as d:
        assert len(d["x"])==DOSES[-1] and set(d["group"]).isdisjoint(T.HELD)
        for seed in SEEDS:
            order = np.random.default_rng(seed).permutation(len(d["x"]))
            for n in DOSES[:-1]:
                i = order[:n]
                out.append(T.J.Prior(d["x"][i],d["y"][i]))
        full = fit.Model(d)
    return out,full


def run(part):
    os.sched_setaffinity(0,{part})
    p = check()
    f = ROOT/f"fold-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    subset,full = models()
    start = process_time()
    rows = []
    with grade_environment() as grader:
        setup = process_time()-start
        for g in p["games"]:
            expected = _read(T.ROOT/f'test-{g["index"]:02}.json.gz')["rows"]
            for i,((obs,t,j,k,path),e) in enumerate(zip(T.examples(g),expected,strict=True)):
                if i%4!=part:
                    continue
                assert e["leg"]==j and e["t"]==t
                T.fast.load_state(grader,obs,t)
                q = np.array(obs[t]["q"][:5])
                targets = np.tile(path,(len(subset)+2,1,1))
                targets[1,:T.N,:5] = q+full.query(k,"ordinary")
                for b,model in enumerate(subset,2):
                    targets[b,:T.N,:5] = q+model.predict(k).reshape(T.N,5)
                loss,ok,_,_,_ = grader.trial(targets,long=True)
                assert ok[:2].tolist()==e["ok"][:2],(g["index"],i,ok[:2],e["ok"])
                np.testing.assert_allclose(loss[:2],e["loss"][:2],atol=1.e-9,rtol=0.)
                rmse = np.sqrt(np.mean((targets[:,:T.N,:5]-path[:T.N,:5])**2,axis=(1,2)))
                rows.append(dict(game=g["index"],i=i,ok=ok.tolist(),loss=loss.tolist(),rmse=rmse.tolist()))
    _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start,setup=setup))
    print(part,len(rows),round(setup,2),round(process_time()-start,2),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
