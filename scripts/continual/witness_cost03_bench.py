"""CL2103. Exact uncached replays of the same archived controls."""
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import os
import sys

from . import witness_cost03 as trial, witness_cost03_batch as batch

base = trial.base


@contextmanager
def monitor(a, capture):
    history, images, results = sha256(),sha256(),sha256()
    active, plan = a._contacts,a.partner._plan
    from .rival_speed74_bench import encode

    def state(*args):
        d = a.data
        for value in (d.qpos,d.qvel,d.qacc,d.ctrl,d.xfrc_applied):
            history.update(value.tobytes())
        return active(*args)

    def overhead():
        rgb = capture()
        images.update(rgb.tobytes())
        return rgb

    def opponent(*args,**kwargs):
        out = plan(*args,**kwargs)
        p = a.partner
        results.update(json.dumps((out,p.qualified,p.target,p.requests[-1]),
                         allow_nan=False,sort_keys=True,default=encode).encode())
        return out
    with patch.object(a,"_contacts",state),patch.object(a.partner,"_plan",opponent):
        yield overhead,lambda:[v.hexdigest() for v in (history,images,results)]


def run():
    if not __debug__ or os.sched_getaffinity(0) not in ({2},{4}) or os.nice(0)<15:
        raise ValueError("Expected dedicated low-priority worker")
    sys.setrecursionlimit(7800)
    start = perf_counter()
    from . import rival_field77 as app, rival_speed74_bench as signature
    files = {trial.PLAN,Path(__file__),Path(base.__file__),Path(trial.__file__),
             batch.SOURCE,Path(batch.__file__),Path(signature.__file__)}
    rows = trial.archive(app,2,files)
    records = []
    expected = []
    with trial.court(app,rows[0]["ready"],files) as (w,arena,capture,checks):
        setup = base.cpu()
        t = base.cpu()
        batch.build()
        built = base.cpu()-t
        print("setup",setup,built,flush=True)
        for name,fast,audit in (("audit_stock",False,True),("audit_batch",True,True),
                                ("stock1",False,False),("batch1",True,False),
                                ("batch2",True,False),("stock2",False,False)):
            games = []
            with batch.enabled(audit=audit) if fast else nullcontext() as counters:
                for i,row in enumerate(rows):
                    camera = monitor(arena,capture) if audit else nullcontext((capture,None))
                    with camera as (lens,stamp):
                        t = perf_counter()
                        before = base.cpu()
                        result = app.proof.witness.repeat(w,arena,row["game"],lens)
                        durations = dict(cpu=base.cpu()-before,wall=perf_counter()-t)
                    proof = trial.verified(app,i,result,checks)
                    checks.clear()
                    signed = stamp() if audit else None
                    if name=="audit_stock":
                        expected.append(signed)
                    elif audit and expected[i]!=signed:
                        raise ValueError("Active states, pixels or partner calculations changed")
                    games.append(dict(i=i,proof=proof,signed=signed,**durations))
                    print(name,i,round(durations["cpu"],3),counters,flush=True)
            records.append(dict(name=name,fast=fast,audit=audit,rows=games,counters=counters))
    return dict(pins=app.job.pins(files),records=records,cpu=base.cpu(),
                setup=setup,build=built,wall=perf_counter()-start)


if __name__=="__main__":
    data = run()
    with (trial.ROOT/"compare.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
