"""CL2060. Verify each learning history by regenerating all issued receipts from public data."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import desk_lessons60_panel as panel, desk_stress49_score as compare
from .desk_lessons60_panel import audit,ROOT,delivery,live
from .desk_stress49_score import prior


def checked(data,inputs):
    readouts={}
    for mode,group in data["groups"].items():
        rows=[]
        for idx,trace in enumerate(group):
            row=data["rows"][trace["index"]]
            i,j=divmod(idx,panel.bank.N)
            assert (row["i"],row["j"])==(i,j)
            if j==0:
                actor=live.prior.player("curve")
            assert trace["before"]==actor.save()
            outcome,tape=audit.reissue(row["log"],panel.player(mode,actor,inputs))
            np.testing.assert_array_equal(tape,row["command"])
            assert json.loads(json.dumps(live.records.bank.pack(outcome)))==row["reading"]
            panel.update(mode,actor,outcome)
            assert trace["after"]==actor.save()
            for k,h in (("combined",.045),("combined50",.050),("small",.025)):
                assert prior.base.score.streak(row["hits"][:len(row["clearance"])],row["clearance"],h)==row[k]
            rows.append(dict(row,before=trace["before"],after=trace["after"]))
        readouts[mode]=rows
        print(mode,len(rows),sum(x["combined"] for x in rows),round(process_time(),2),flush=True)
    return readouts


def counts(rows):
    a=prior.base.grade(rows,True)
    a["small"]=[sum(r["small"]>=i for r in rows) for i in prior.base.REACH]
    return a


def report(groups):
    a={phase:{k:counts([r for r in group if fn(r["j"])]) for k,group in groups.items()}
       for phase,fn in (("all",lambda j:True),("first",lambda j:j==0),("later",lambda j:j>0))}
    b={k:prior.contrast(groups["learned"],rows) for k,rows in groups.items() if k!="learned"}
    gates={k:compare.check(a["all"]["learned"],a["all"][k],c) for k,c in b.items()}
    x,y=[a["all"][k]["combined"] for k in ("learned","ordinary")]
    return dict(grades=a,differences=b,gates=gates,advance=x[1]>=y[1] and (x[2]>y[2] or x[3]>y[3]))


def main():
    t=process_time()
    path=ROOT/"pilot.json.gz"
    files={path,panel.FIT,Path(__file__),*[Path(m.__file__) for m in (
          panel,audit,compare,prior,prior.base,prior.base.score,prior.timing)]}
    inputs=panel.inputs()
    data=delivery.read(path)
    out=report(checked(data,inputs))
    train=json.loads(panel.FIT.read_bytes())
    n=sum(len(h) for h in data["groups"].values())
    out.update(costs=dict(distinct=len(data["rows"]),playback=n,ticks=n*60),
               cpu=train["cpu"]+data["cpu"]+process_time()-t,pins=delivery.pins(files))
    print(out["cpu"],out["advance"])
    with (ROOT/"summary.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
