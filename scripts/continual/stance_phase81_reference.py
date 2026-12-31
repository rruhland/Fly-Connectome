"""Selected follow-up on the previous posture learner, using the untouched motor."""
from pathlib import Path
import json
from time import process_time

from . import stance_phase81_transfer as run
from .stance_phase81_transfer import app,ROOT,delivery,pilot

PLAN=ROOT/"REFERENCE.md"
ROLES=("first","opposite","legacy","earlier")


def supplement():
    t=process_time()
    source=ROOT/"transfer.json.gz"
    original=delivery.read(source)["controls"]
    data,motor=app.old.weights()
    rows={k:[] for k in ROLES}
    for i in range(run.ROOMS):
        p,camera,kernel=run.setup("transfer",i)
        agents={k:app.old.start(data,k) for k in ROLES}
        for j,v in enumerate(p):
            for k,(stage,ctrl) in agents.items():
                r=app.old.play_offer(stage,ctrl,motor,v,kernel,camera(j))
                r.update(i=i,j=j)
                if not j and k in ("first","opposite"):
                    base=original["earlier"][len(rows[k])]
                    assert r["command"]==base["command"] and r["hits"]==base["hits"]
                rows[k].append(r)
        if i%6==5:
            print(i,{k:sum(r["combined"]>=2 for r in records) for k,records in rows.items()},
                  process_time()-t,flush=True)
    files={Path(__file__),PLAN,source,*run.sources(),*app.sources()}
    receipt=ROOT/"reference.json.gz"
    delivery.store(receipt,dict(groups=rows,cpu=process_time()-t,pins=delivery.pins(files)))
    del rows
    rows=delivery.read(receipt)["groups"]
    reads=pilot.earlier.check({"groups":rows},data,motor)
    full=dict(rows,carry=original["earlier"],frozen=original["earlier_frozen"])
    reports=pilot.earlier.summarize({"groups":full})
    for key,keep in (("before",lambda r:r["j"]<4),("shift",lambda r:r["j"] in (4,5)),
                     ("restored",lambda r:r["j"]>=6),("soft",lambda r:r["i"]<12),
                     ("damped",lambda r:12<=r["i"]<24),("lively",lambda r:r["i"]>=24)):
        groups={k:[r for r in records if keep(r)] for k,records in full.items()}
        reports[key]=dict(data={k:pilot.earlier.stats(v) for k,v in groups.items()},
                          pairs={k:pilot.earlier.compare(groups["carry"],v)
                                 for k,v in groups.items() if k!="carry"})
    print({k:s["combined"] for k,s in reports["all"]["data"].items()},reads,process_time()-t,flush=True)
    with (ROOT/"reference.json").open("x") as f:
        json.dump(dict(checked=reads,summary=reports,cpu=process_time()-t,
                       pins=delivery.pins(files|{receipt})),f,separators=(",",":"),allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    supplement()
