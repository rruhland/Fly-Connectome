"""CL2101. Public signal inventory on earlier departures."""
from pathlib import Path
from copy import deepcopy
import numpy as np
from unittest.mock import patch

from . import rally_pressure01 as live,rally_contact94_archive as prior
from .rally_contact94_archive import model as eye,checked,save,history

ROOT=Path("artifacts/cl2101_rally_pressure")
PLAN=ROOT/"PROTOCOL.md"
AUDIT=ROOT/"warning.json.gz"
PRACTICE=("earlier","next")
DEV=("reuse","later")
LATER=("successor",)
WINDOWS=(4,live.K,12)


def prepare(files):
    files.update([PLAN,Path(__file__),Path(live.__file__)])
    return prior.ingredients(files)


def stream(panel,files,cuts=False):
    assert panel in (*PRACTICE,*DEV,*LATER)
    if panel in LATER:
        assert (ROOT/"lock.json").is_file()
        with patch.dict(prior.PANELS,successor=("cl2095_rally_continuation","carry")):
            yield from prior.streams(panel,files,cuts=cuts)
    else:
        yield from prior.streams(panel,files,cuts=cuts)


def sample(body,s,obs):
    t=eye.label(body,s["x"],s["q"])
    views=[live.read(body,s,k) for k in WINDOWS]
    speed=code=None
    if t is not None:
        speed=live.outgoing(obs,t["contact"])
        code=live.observed(t,s)
    return t,views,speed,code


def audit():
    files=set()
    body=prepare(files)
    banks=[eye.Map() for k in WINDOWS]
    rows=[]
    for panel in PRACTICE+DEV:
        if panel=="reuse":
            saved=deepcopy(banks)
        elif panel=="later":
            banks=saved
        total=[]
        for m,s,_,_,obs in stream(panel,files):
            t,views,speed,code=sample(body,s,obs)
            readings=[]
            for view,bank in zip(views,banks,strict=True):
                pred=None
                if view is not None and len(bank.keys)>=100:
                    risk,f=live.pulse(body,bank,view)
                    pred=dict(error=risk,f=f,raw=view["g"],front=live.lateral(view,f)[1])
                live.observe(body,bank,view,t)
                readings.append(pred)
            if t is not None and m["actual"] is not None:
                m["actual"]["gap"]=t["frame"][:2]@m["actual"]["relative"]
            total.append(dict(**m,speed=speed,target=t,code=code,views=views,readings=readings))
        rows.extend(total)
        print(panel,len(total),len(banks[1].keys),sum(r["speed"] is not None for r in total),history.cpu(),flush=True)
    stats={}
    for pan in ("next","transfer"):
        cohort=[r for r in rows if (r["index"][0]==pan or (pan=="transfer" and r["index"][0] in DEV))]
        summary={}
        for j,k in enumerate(WINDOWS):
            measured=[r for r in cohort if r["readings"][j] and r["actual"] and r["target"]]
            discrepancy=lambda r: np.linalg.norm(r["readings"][j]["error"]-r["actual"]["gap"])
            movement=[r for r in cohort if r["readings"][j] and np.linalg.norm(r["readings"][j]["error"])>.075]
            offsets=lambda r,p: abs((r["readings"][j][p]-r["target"]["f"])[:3])
            summary[k]=dict(size=len(measured),error=np.percentile([discrepancy(r) for r in measured],[50,90]),
                before=np.median([offsets(r,"raw") for r in measured],0),
                after=np.median([offsets(r,"f") for r in measured],0),
                active=len(movement),losses=sum(not r["won"] for r in movement),
                missed=sum(not r["hit"] for r in movement))
        stats[pan]=summary
        print(pan,summary)
    save(AUDIT,files,rows=rows,stats=stats)


if __name__=="__main__":
    audit()
