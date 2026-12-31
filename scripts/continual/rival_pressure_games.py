"""CL2000. Full native responsive rallies with independent replay and signed clearances."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import json
import sys
import numpy as np

from . import rival_pressure_aim as aim, rival_clearance as clearance
from .rival_pressure_aim import prior,ROOT,PRACTICE,policy
from .rival_pressure_compare import live, match,newer
from .rival_confirm import job,proof

PLAN=ROOT/"RALLY.md"
PANELS=("next","earlier")


def load(panel):
    if panel not in PANELS:
        raise ValueError(panel)
    if panel=="next":
        with newer.fixed():
            deck,practice,(_,arm),locked=newer.checked()
            roster=job.DECK
    else:
        with match.history.protocol():
            deck,practice,arm,locked=job.roster()
            roster=job.DECK
    files={*map(Path,locked),Path(__file__),PLAN,policy.PLAN,PRACTICE,aim.PLAN,
           Path(clearance.fast.__file__).with_suffix(".cpp"),
           ROOT/"aim-earlier.json.gz",ROOT/"aim-next.json.gz"}
    files.update(Path(m.__file__) for m in (aim,prior,live,policy,policy.motor,policy.motor.motion,
                      match,newer,job,proof,match.history,clearance.fast,clearance.fast.court_speed))
    with np.load(PRACTICE) as data:
        bank=aim.train(data)
    for p in ("earlier","next"):
        import gzip
        result=json.loads(gzip.decompress((ROOT/f"aim-{p}.json.gz").read_bytes()))
        assert {k:t.tolist() for k,t in vars(bank).items()}==result["learned"]
    return roster,(deck,practice,(arm,bank,"learned"),job.pins(files))


@contextmanager
def application(panel):
    roster,inputs=load(panel)
    with (patch.multiple(job,ROOT=ROOT,DECK=roster,ROLES=PANELS,roster=lambda:inputs,
                         controller=lambda _:live.Controller),
          patch.multiple(proof,ROOT=ROOT,DECK=roster,ROLES=PANELS)):
        yield inputs


@contextmanager
def monitor(files):
    """Attach the detailed shadow to a stock independent witness only."""
    w,_,_,stock=clearance.describe(files)
    native=w.W.court
    stock_point=w.replay
    rows=[]
    shadow=[]

    @contextmanager
    def checked(ready):
        with native(ready) as (a,cad):
            stock.geometry(cad.model,"stock")
            assert a.model.nq==cad.model.nq
            assert [a.model.joint(i).name for i in range(a.model.njnt)]==[
                    cad.model.joint(i).name for i in range(cad.model.njnt)]
            shadow.append(cad)
            yield a,cad

    def replay(a,pt,opening):
        sensor=clearance.Inspector(shadow[0])
        launch=a.launch
        def begin(*args,**kwargs):
            out=launch(*args,**kwargs)
            w.W.guarded(a,sensor)
            return out
        try:
            with patch.object(a,"launch",begin):
                result=stock_point(a,pt,opening)
            rows.append(sensor.report(a,result))
        finally:
            a.sample_clearance(False)
        return result

    with (patch.object(w.W,"court",checked),patch.object(w,"replay",replay)):
        yield rows


def verify(panel):
    from scripts.experimental import tt1432_long_cut as long
    files={Path(__file__),Path(clearance.__file__),PLAN}
    with (application(panel),monitor(files) as checks,
          patch.object(long.P.T,"motor",lru_cache(1)(long.P.T.motor))):
        paths,out,cuts=proof.inputs(panel)
        proof.archive(paths,job.DECK,out,cuts)
    files.add(out)
    items=[]
    for i,path in enumerate(paths):
        g=job.read(path)["game"]
        n=len(g["points"])
        series,checks=checks[:n],checks[n:]
        assert series[-1]["scored"]==g["returns"]
        items.append(dict(i=i,points=series))
    assert not checks
    with (ROOT/f"clearance-{panel}.json").open("x") as f:
        json.dump(dict(pins=job.pins(files),rows=items),f,indent=2,allow_nan=False)
        f.write("\n")


def run(panel):
    with application(panel),clearance.fast.enabled():
        job.run(panel)


if __name__=="__main__":
    sys.setrecursionlimit(7900)
    if sys.argv[2:]==["verify"]:
        verify(sys.argv[1])
    elif len(sys.argv)==2:
        run(sys.argv[1])
    else:
        raise ValueError(sys.argv)
