"""Compare natural and shifted donor transfers without counting additional clock options as more shots."""
from pathlib import Path
import numpy as np
from . import tt660_flight_transfer as T
from .tt4_transfer_trial import _read, _write, _hash


def summarize(rows):
    ok = np.array([v["legal"] for v in rows])
    y = ok[:,3]
    any_five = y|np.any(ok[:,len(T.ROLES):],axis=1)
    return dict(n=len(rows),legal={k:int(a.sum()) for k,a in zip(T.ROLES,ok.T)},
                gains={k:int((a&~ok[:,0]).sum()) for k,a in zip(T.ROLES,ok.T)},
                losses={k:int((~a&ok[:,0]).sum()) for k,a in zip(T.ROLES,ok.T)},
                align_save=int((y&~ok[:,4]).sum()),align_loss=int((~y&ok[:,4]).sum()),
                covered=int(any_five.sum()),recoverable=int((any_five&~ok[:,0]).sum()),
                shifted=sum(v["donors"][2][1]!=0 for v in rows),
                distance=float(np.median([np.sqrt(r["aligned_dist"]) for r in rows])))


def report():
    T.check()
    rows = []
    files = [T.ROOT/f"practice-{i}.json.gz" for i in range(4)]
    for f in files:
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and z["fit"]==_hash(T.ROOT/"fit.json")
        rows.extend(z["rows"])
    assert sorted(v["i"] for v in rows)==list(range(148))
    all_rows = summarize(rows)
    groups = {k:summarize([r for r in rows if (abs(r["speed"])>.5)==val])
              for k,val in [("fast",True),("slower",False)]}
    y = all_rows["legal"]
    assert y["baseline"]==133
    alignment = y["aligned"]>=max(y["wrong_clock"]+8,y["path"]+5)
    history = y["history"]>=max(y["shuffle"],y["aligned"])+5
    promoted = [role for role,test in (("affine",alignment),("history_fit",history))
                if test and y[role]>=y["baseline"]+5 and all_rows["losses"][role]<=4]
    out = dict(overall=all_rows,groups=groups,alignment=alignment,history=history,promoted=promoted,
               cpu=sum(v["cpu"] for v in rows))
    print(out)
    _write(T.ROOT/"summary.json",dict(out,protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),
                                      files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    report()
