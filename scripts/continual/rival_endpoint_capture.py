"""CL1973. Native replay with paired cue and recovery states from CL1970."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import offer_capture as cap, rival_games_native as study

ROOT = Path("artifacts/cl1973_rival_endpoint")
PLAN = ROOT/"PROTOCOL.md"


def points(slot,files):
    assert slot==0
    files.update({Path(__file__),Path(study.__file__),study.ROOT/"PROJECTION.md"})
    for i in range(24):
        f = study.ROOT/f"early-{i}.json.gz"
        files.add(f)
        g = study.read(f)["game"]
        assert g["complete"]
        offset = 0
        for p in g["points"]:
            if not p["offers"]:
                offset += len(p["obs"])
                continue
            requests = [r for r in g["requests"] if offset<=r["tick"]<offset+len(p["obs"])]
            assert len(requests)==p["offers"]
            turns = {t["t"]:t for t in g["trials"]}
            mapping = {}
            for j,r in enumerate(requests):
                tick = r["tick"]-offset
                record = dict(i=i,j=j,offset=offset,r=r)
                if j>0:
                    t = requests[j-1]["recovery"]
                    record.update(start=t+4-offset,trial=turns[t+8])
                    mapping[t+4-offset] = (-j,record)
                mapping[tick] = (j,record)
            assert len(mapping)==len(requests)*2-1
            yield i,p,mapping
            offset += len(p["obs"])


def cases(files):
    seen = {}
    with patch.multiple(cap,ROOT=ROOT,points=points):
        for state,p,t,j,meta,h in cap.cases(0,files):
            if j<0:
                seen[meta["i"],-j]=state
            elif j>0:
                yield seen.pop((meta["i"],j)),state,p,t,meta,h
    assert not seen


if __name__=="__main__":
    sys.setrecursionlimit(7000)
    assert not (ROOT/"cuts-0.npz").exists()
    with patch.multiple(cap,ROOT=ROOT,points=points):
        cap.capture(0)
