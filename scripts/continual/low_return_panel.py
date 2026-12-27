"""CL1910. Render one independently observed trajectory after each learned shift."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import shaft_clock_score as source, low_return as actor

ROOT = Path("artifacts/cl1910_low_return")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "f55ebe982bd73cae978feb67fef2a6d36a7d565e32e44c78959bfb914a886ed2"
JS = Path(__file__).with_name("low_return.cjs")
FIXED = ROOT/"constants.json"
RESULT = ROOT/"results.json.gz"
ROLE = "rehearsal"


def request(film):
    return actor.request(film["trace"],film["detections"])


def calibrate():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    rows,files = [],[]
    for i in range(20):
        for path in source.pair("fresh",i):
            film,_ = source.load(path,files)
            r = request(film)
            lesson = actor.observe(film["detections"],r)
            if lesson is not None:
                rows.append([lesson,r.original+.040-r.age+lesson-r.motor])
    mean, shift = np.mean(rows,axis=0)
    source.save(FIXED,dict(n=len(rows),mean=mean,shift=shift,
                            pins={str(p):sha256(p.read_bytes()).hexdigest() for p in [*files,PLAN]}))
    return mean,shift


@contextmanager
def config(i,r,shift):
    from . import motion_return as exp
    assert r is not None
    policy = dict(exp.policy(ROLE),lowReturn=dict(index=r.index,shift=shift))
    with (patch.multiple(exp.sessions.study,FIRST=exp.FIRST,curves=exp.curves,profile=exp.profile,
                         launch=exp.fresh.launch,group=lambda j:(j//6)%4,slot=lambda j:j),
          exp.sessions.base.config(i,exp.fresh.mode(i),ROOT/"carry"),
          patch.multiple(exp.trial,JS=JS,policy=lambda:np.array(policy,dtype=object))):
        yield


def path(i):
    return ROOT/"carry"/f"active-{i}.json.gz"


def prefix(a,b,r):
    assert request(b)==r
    assert a["prefix"]==b["prefix"] and a["release_z"]==b["release_z"]
    for s,t in zip(a["trace"],b["trace"],strict=True):
        for k in ("obs","encoder","measured","started"):
            assert s[k]==t[k]
        if s["obs"]["now"]==r.at:
            break
        assert s["issued"]==t["issued"]
    else:
        raise AssertionError("Missing decision")
    left,right = ([d for d in f["detections"] if d["gate"]["read"]<=r.at] for f in (a,b))
    assert left==right


def generate():
    constants = calibrate()
    from . import motion_return as exp
    (ROOT/"carry").mkdir(exist_ok=True)
    initial = [PLAN, FIXED, JS, Path(__file__), *exp.inputs(),
               *(Path(m.__file__) for m in (exp,actor,actor.arc_credit,source,actor.clock,actor.clock.cue))]
    for i in range(24):
        if i%6==0:
            mem, files = actor.Memory(), initial.copy()
        donor = exp.path(i,ROLE)
        film,_ = source.load(donor,files)
        r = request(film)
        shift = mem.shifts(r,*constants)["carry"]
        if shift:
            with config(i,r,shift):
                if not path(i).with_name(f"cost-active-{i}.json").exists():
                    exp.trial.generate(i,"active",exp.films.src.pins(files))
            actual,_ = source.load(path(i),files)
            prefix(film,actual,r)
            film = actual
        mem.update(film["detections"],r)


if __name__=="__main__":
    generate()
