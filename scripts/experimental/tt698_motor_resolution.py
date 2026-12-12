"""What precision must the pupil learn to reproduce the effect of a teacher correction?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt666_report as P
from .tt4_transfer_trial import _read,_write,_hash

F,D,T = P.T,P.T.D,P.T.T
ROOT = Path("artifacts/tt698_motor_resolution")
PLAN = ROOT/"protocol.json"
FRACTIONS = (0.,.25,.5,.75,.99,1.,1.01,1.25)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    _,files = P.collect()
    paths = [Path(__file__),Path(F.__file__),Path(P.__file__),F.PLAN,T.PLAN,T.MODEL,F.F.CPP,*files]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        fractions=FRACTIONS,method="Measure the tolerance of the TT666 lessons to approximating "
        "the correction on the original 148 modeled arrivals. Keep the reference feedback law fixed. "
        "For all moves regrade at 0, 25, 50, 75, 99, 100, 101 and 125 percent along the actual "
        "improvement direction. Separate real gains in modeled legality and placement from retention. "
        "Absolute placement change conditional on two legal results. Historical training model only.",
        gate="If both 99 and 101 percent recover fewer than 90 percent jointly of the teacher's new "
        "deep central setups, or lose more than five teacher legal cases combined (distinct), address "
        "fine-scale sensitivity. Otherwise if halfway preserves >=80 percent of repairs and >=65 "
        "percent of new good setups and loses <=3 original legal shots, fractional teaching suffices. "
        "Otherwise measure whether altered outcomes concentrate in grazing contacts before trying "
        "to teach individual joint differences."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())


def drives(row):
    a,b = np.array(row["original"]),np.array(row["target"])
    return a+(b-a)*np.array(FRACTIONS)[:,None]


def summarize(y):
    legal = y[:,:,1].astype(bool)
    good = y[:,:,2]>=1.
    assert not (good&~legal).any()
    j = FRACTIONS.index(1.)
    earned = legal[:,j]&~legal[:,0]
    placed = good[:,j]&~good[:,0]
    assert earned.any() and placed.any()
    original = legal[:,0]
    close = [j-1,j+1]
    tiny_lost = int(sum(legal[:,j]&~legal[:,close].all(1)))
    tiny_preserved = int(sum(placed&good[:,close].all(1)))
    rows = []
    for i,fraction in enumerate(FRACTIONS):
        both = legal[:,j]&legal[:,i]
        diff = np.abs(y[both,i,2]-y[both,j,2])
        rows.append(dict(f=fraction,legal=int(sum(legal[:,i])),high=int(sum(good[:,i])),
            repairs=int(sum(earned&legal[:,i])),placed=int(sum(placed&good[:,i])),
            lost=int(sum(original&~legal[:,i])),shift_gt_10cm=int(sum(diff>.1)),
            median_cm=100.*float(np.median(diff))))
    half = rows[FRACTIONS.index(.5)]
    resolution = ("fine" if tiny_lost>5 or tiny_preserved<.9*placed.sum() else
        "coarse" if half["repairs"]>=.8*earned.sum() and half["placed"]>=.65*placed.sum()
        and half["lost"]<=3 else "intermediate")
    return dict(stats=rows,tiny_lost=tiny_lost,tiny_preserved=tiny_preserved,resolution=resolution)


def run():
    check()
    cases,_ = P.collect()
    actor,stride = T.Policy(),D.prior.limits()[0]
    F.F.compiled()
    y = []
    with D.E.grade_environment() as g:
        start = process_time()
        for r,v in zip(D.prior.records("practice"),cases,strict=True):
            h = r["history"]
            assert r["case"]["arrival"]==v["arrival"]
            _,q,ref = D.packet(r)
            D.T.fast.load_state(g,h,24)
            out = F.grade(g,drives(v),actor.gain,q,np.array(h[23]["q"]),ref,stride)
            for i,k in [(0,0),(FRACTIONS.index(1.),v["chosen"])]:
                np.testing.assert_allclose(out[i],v["grades"][0][k],atol=1.e-8,rtol=0.)
            y.append(out)
        cpu = process_time()-start
    result = dict(summarize(np.stack(y)),cpu=cpu)
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN),grades=np.stack(y).tolist()))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()
