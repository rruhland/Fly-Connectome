"""Reissue from the public optical, joint and receipt histories. Never feed back a hit."""
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import desk_stress49 as job
from .desk_stress49 import live, previous, delivery, ROOT, ROLES

CLOCK=live.s.stream
PANELS=["proxy-"+k for k in job.CHOICES]+["mjpg-same"]


def reissue(log,learner):
    trace=live.guard.Trace()
    tape=[]
    for frame in log:
        now,q,ref,blade,marks,enabled,ended,reason=frame
        if not tape:
            home=np.asarray(ref)
        else:
            np.testing.assert_array_equal(ref,receipt.issued)
        frames=tuple(CLOCK.Frame(**f) for f in marks)
        for f in frames:
            assert f.stamp<=f.processed<=now
            if f.wrist is not None:
                assert f.wrist_stamp<=f.wrist_processed<=now
        obs=CLOCK.Observation(now,None,tuple(q),tuple(ref),tuple(home),None,blade,frames,
                              False,False,True)
        request,receipt=live.s.issue(learner,obs)
        assert (request.enabled,request.ended,request.reason)==(enabled,ended,reason)
        tape.append(np.rint((receipt.issued-home)/live.s.session.TICK).astype(int).tolist())
        trace.observe(obs,request,receipt)
    return trace.reading(),tape


def verify(d,params,info):
    i=d["i"]
    x,arrivals,ids=info
    assert d["model"]==ids[i] and d["condition"]==x[i].tolist()
    counts=[]
    for k in ROLES:
        data=np.zeros_like(params) if k=="stock" else params
        learner=live.prior.player("curve")
        assert len(d["histories"][k])==8
        for j,h in enumerate(d["histories"][k]):
            r=d["rows"][h["row"]]
            assert (r["i"],r["j"])==(i,j)
            assert h["before"]==learner.save()
            reading,tape=reissue(r["log"],job.agent(learner,data))
            np.testing.assert_array_equal(tape,r["command"])
            assert json.loads(json.dumps(live.records.bank.pack(reading)))==r["reading"]
            job.update(k,learner,reading)
            assert h["after"]==learner.save()
            p,v,t=job.release(arrivals[i,j])
            setting,=job.fitted.parameters(x[i,None],p,v)
            np.testing.assert_allclose(setting,r["params"],rtol=0.,atol=1.e-13)
            assert t==r["delay"]
            counts.append(len(tape))
    return counts


def main():
    info=job.conditions()
    params=np.load(previous.MOTOR)["params"]
    for panel in PANELS:
        path=ROOT/(panel+".json.gz")
        if path.exists():
            delivery.read(path)
            continue
        t=process_time()
        files={Path(__file__),Path(job.__file__),previous.MOTOR}
        n=used=0
        for i in range(job.N):
            source=ROOT/f"{panel}-{i}.json.gz"
            files.add(source)
            d=delivery.read(source)
            assert d["i"]==i and panel==d["mode"]+"-"+d["body"]
            n+=sum(verify(d,params,info))
            used+=len(d["rows"])
            print(panel,i,used,n,round(process_time()-t,2),flush=True)
        delivery.store(path,dict(checks=n,rows=used,offers=len(ROLES)*8*job.N,
                                 pins=delivery.pins(files),cpu=process_time()-t))


if __name__=="__main__":
    main()
