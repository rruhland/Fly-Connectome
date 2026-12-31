"""CL1976. Check the single selected motion in unshifted historical games."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import rival_lattice_pilot as pilot
from .rival_lattice_pilot import history,ROOT,BANK,fit,last,study,policy,train,PILOT

LOCK=ROOT/"TRANSFER.md"
OUT=ROOT/"transfer.json.gz"


def selected(a):
    y=a["legal"]
    totals=y.sum(0)
    natural=y[::6].sum(0)
    cost=np.mean(a["cost"]**2,axis=0)
    pick=np.lexsort((cost,-totals,natural<29))[0]
    assert totals[pick]>totals[0]
    kind,gain=a["options"][pick]
    assert int(kind)==kind
    return int(kind),gain


def run():
    sys.setrecursionlimit(6800)
    t=process_time()
    files={Path(__file__),LOCK,BANK,PILOT,ROOT/"pilot.json",last.OUT,
           *[Path(m.__file__) for m in (pilot,study,fit,policy,train,last,last.timing_motion,
                                       last.capture,last.timing_motion.prior,study.engine)]}
    reader=fit.Readout(dict(np.load(BANK)))
    pilot_run=dict(np.load(PILOT))
    option=selected(pilot_run)
    assert option==(2,3.)
    model=study.model(files)
    output={}
    prior=history.read(last.OUT)
    with study.engine.court(files) as (limits,advance,evaluate):
        for earlier,panel,tracks in [("earlier",914,study.historical(914,files)),
                                     ("recent",1970,last.observed(files))]:
            rows=[]
            for (key,source,s,trial,f),before in zip(tracks,prior[earlier]["rows"],strict=True):
                if panel==914:
                    s,reason,trace=advance(source,s,np.array(trial["prefix"]))
                    assert not reason
                    np.testing.assert_array_equal(trace,trial["history"])
                    q=np.asarray(trace)[-2:,:5]
                else:
                    q=np.array([r[2] for r in trial["p"]["obs"][trial["t"]-1:trial["t"]+1]])
                np.testing.assert_allclose(q,[s["prev"][:5],s["q"][:5]],rtol=0.,atol=1.e-7)
                ref=np.array(trial["ref"])
                code=model.read(f,ref,*last.OPTION)
                u=pilot.motions(reader,f,ref,q,code,limits,[(0,0.),option])
                assert list(key)==before["key"]
                np.testing.assert_array_equal(before["commands"][1],u[0])
                physical=evaluate(s,u,(0.,-1.,1.))
                assert before["physical"][1]==physical[0]
                rows.append(dict(key=key,q=q.tolist(),ref=ref.tolist(),f=f.tolist(),commands=u.tolist(),
                                 physical=physical))
            output[earlier]=dict(rows=rows,motion=last.motion(rows))
            y=np.array([[[z["win"] for z in x["grades"]] for x in row["physical"]] for row in rows])
            print(earlier,y.sum(0),y.all(2).sum(0),flush=True)
    study.save(OUT,dict(**output,cpu=process_time()-t,pins=history.pins(files)))


if __name__=="__main__":
    run()
