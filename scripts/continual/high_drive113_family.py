"""CL2113. Post hoc sensitivity of flight and fixed strokes to small hidden height changes."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import numpy as np

from . import high_drive113_smooth_check as graded
from . import high_drive113_rate as rate
from .high_drive113_cases import ROOT,TRAIN,fit,checked,save,sample,match
from .high_drive113_fit import skill

OUT = ROOT/"family.json.gz"
HEIGHT = np.arange(-8,9)*.0005


def plane(path):
    at = np.searchsorted(-path[:,2],1.53)
    assert 0<at<len(path)
    a,b = path[at-1:at+1]
    return a+(-1.53-a[2])/(b[2]-a[2])*(b-a)


def perturb(court,s,h):
    a = court.native
    cut = court.body.restore(s,a,court.hand,court.long)
    cut.restore(a)
    if h:
        a.ball[2] += h
        cut = type(cut).capture(a,cut.args)
    return cut


def sample_family(court,flight,row,body,shift,budget):
    s = fit.state(row)
    family = []
    for h in HEIGHT:
        perturb(court,s,h)
        a = court.native
        path = flight.path(a.ball,a.velocity,a.spin,1,horizon=1.)
        if not h:
            np.testing.assert_array_equal(path,row["path"])
        family.append(dict(row,path=path))
    options = rate.solve(family,body,shift,budget)
    return [(b["path"],option[3]) for b,option in zip(family,options,strict=True)]


def run():
    from scripts.experimental import tt29_partner_fast as fast
    files = {Path(__file__),Path(fast.__file__),Path(rate.__file__),ROOT/"DIAGNOSIS.md"}
    source = checked(TRAIN,files)["rows"]
    trials = checked(graded.OUT["practice"],files)["rows"]
    rates = checked(rate.OUT,files)
    body,shift,_ = sample.high.load(files)
    result = []
    with match.native(files) as court:
        flight = fast.NativeBallFlight(court.native)
        engine = court.job.fork.engine.native.advance
        for row,proof,nominal in zip(source,trials,rates["rows"],strict=True):
            if proof["change"] is None:
                continue
            assert row["index"]==proof["index"]==nominal["index"]
            family = sample_family(court,flight,row,body,shift,rates["rates"])
            movements = [proof["results"][k] for k in ("held","drive")]
            group = []
            for height,(path,code) in zip(HEIGHT,family,strict=True):
                tapes = np.stack([r["tape"] for r in movements]+[
                         skill.motion.drive(code[:11],row["ref"],row["tape"][0],row["limits"])])
                s = fit.state(row)
                cut = perturb(court,s,height)
                with patch.object(engine,"LEAD",14):
                    grade,_ = engine.extended(court.native,court.env[1],cut,bool(s["latch"]),tapes)
                legal = grade["legal"].astype(bool).tolist()
                if abs(height) in (0.,.001):
                    i = 0 if not height else (1 if height<0 else 2)
                    assert [r["checks"][i][1] for r in movements]==legal[:2]
                if not height:
                    np.testing.assert_allclose(code,nominal["options"][3],atol=1.e-8,rtol=0.)
                    assert nominal["results"][3]["grade"]["win"]==legal[2]
                group.append(dict(height_mm=1000.*height,rebound=path[0].tolist(),plane=plane(path).tolist(),
                            legal=legal,hit=(grade["approach"][:,18]>0).tolist(),code=code.tolist()))
            result.append(dict(index=row["index"],fault=row["fault"],family=group))
            if len(result)%5==0:
                print(len(result),round(process_time(),1),flush=True)
    print(np.array([[q["legal"] for q in r["family"]] for r in result]).sum((0,1)))
    save(OUT,files,rows=result)


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
