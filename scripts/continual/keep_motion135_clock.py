"""Ready timing and measured response are outside the public learner."""
from functools import lru_cache
from pathlib import Path
import json
import sys
from time import process_time

from . import keep_motion135_score as earlier,clock_power132_panel as times
from .keep_motion135_score import ROOT,panel,delivery,PROFILE
from .clock_power132_panel import clock

PLAN=ROOT/"HOST.md"
KEYS=("carry","old","reset","transfer","frozen")
CASES=("ordinary","higher","delayed","latehigh","tilt","change")


def path(name,i):
    if name not in CASES or i not in range(times.COUNTS[name]):
        raise ValueError("unregistered batch")
    return ROOT/f"clock-{name}-{i}.json.gz"


@lru_cache(maxsize=1)
def ingredients():
    files={Path(__file__),PLAN,Path(earlier.__file__),Path(times.__file__),Path(clock.__file__)}
    projected=earlier.replay.read_json(earlier.OUT,files)
    a,b=panel.inputs(files)
    for v in projected["grades"].values():
        r=v["stats"]
        for k in (0,2):
            assert r["carry"]["all"]["combined"][k]>=.90*r["old"]["all"]["combined"][k]
        held=v["motion"]
        assert held["carry"]["held_travel"][0]<=held["old"]["held_travel"][0]*2./3.
    plain=projected["pressure"]["random"]["all"]["rows"]
    for k in (0,2):
        assert plain["carry"]["count"][k]>=.90*plain["old"]["count"][k]
    assert plain["carry"]["travel"][0]<=plain["old"]["travel"][0]*2./3.
    inputs=times.materials()[-1]
    signed=delivery.pins(files)
    return a,b,signed,inputs


def run(name):
    models,params,pins,earlier_inputs=ingredients()
    t=process_time()
    for i in range(times.COUNTS[name]):
        location=path(name,i)
        if location.exists():
            raise FileExistsError(location)
        start=process_time()
        prior=[]
        p,view,cfg=times.room(name,i)
        players={k:panel.Skill(k,models) for k in KEYS}
        for j,x in enumerate(p):
            traces=[]
            assignments={}
            for key,a in players.items():
                result,lesson=times.one(x,view(j),j,cfg[j],a,params)
                # The same physical path can result from distinct issued
                # positions, for example under delay or mechanical slack.
                if result not in traces:
                    traces.append(result)
                assignments[key]=dict(index=traces.index(result),**lesson)
                assert assignments[key]["cue"]==assignments["carry"]["cue"]
            if j==0:
                assert assignments["carry"]["index"]==assignments["reset"]["index"]
            prior.append(dict(paths=traces,roles=assignments))
        delivery.store(location,dict(name=name,i=i,pins=pins,earlier=earlier_inputs,
                 trials=prior,cpu=process_time()-start))
        print(name,i,round(process_time()-t,2),
           [sum(y["paths"][y["roles"][k]["index"]]["power"] for y in prior) for k in KEYS],flush=True)


if __name__=="__main__":
    for key in sys.argv[1:] or CASES:
        run(key)
