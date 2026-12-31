"""CL1984. Recover all starts in the two CL1979 campaigns without aliasing re-serves."""
from pathlib import Path
from unittest.mock import patch
import sys

from . import rival_combined_native as source, offer_capture as cap

ROOT=Path("artifacts/cl1984_rival_rise")
PLAN=ROOT/"PROTOCOL.md"
KINDS=("joint","high")


def points(slot,files):
    role=KINDS[slot]
    files.update({Path(__file__),Path(source.__file__),source.PLAN,PLAN})
    ordinal=0
    for i in range(24):
        f=source.path(role,i)
        files.add(f)
        g=source.read(f)["game"]
        assert g["complete"]
        offset=0
        by={a["t"]:a for a in g["trials"]}
        for p in g["points"]:
            req=[r for r in g["requests"] if offset<=r["tick"]<offset+len(p["obs"])]
            assert len(req)==p["offers"]
            mapping={}
            for j,r in enumerate(req):
                t=r["tick"]-offset
                record=dict(i=i,j=j,p=p["point_index"],offset=offset,r=r)
                if j:
                    k=req[j-1]["recovery"]+8
                    record.update(trial=by[k],start=k-offset)
                    mapping[k-offset]=(-j,record)
                mapping[t]=(j,record)
            if mapping:
                assert len(mapping)==2*len(req)-1
                yield ordinal,p,mapping
            ordinal+=1
            offset+=len(p["obs"])


def cases(slot,files):
    seen={}
    with patch.multiple(cap,ROOT=ROOT,points=points):
        for s,p,t,j,meta,h in cap.cases(slot,files):
            if j<0:
                seen[meta["i"],meta["p"],-j]=s
            if j>0:
                yield seen.pop((meta["i"],meta["p"],j)),s,p,t,meta,h
    assert not seen


def collect(slot):
    sys.setrecursionlimit(7400)
    assert not (ROOT/f"cuts-{slot}.npz").exists()
    with patch.multiple(cap,ROOT=ROOT,points=points):
        cap.capture(slot)


if __name__=="__main__":
    collect(int(sys.argv[1]))
