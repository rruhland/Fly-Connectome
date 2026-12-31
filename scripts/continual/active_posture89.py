"""CL2089. Mechanical sensitivity using fixed historical objective and expiry."""
import json
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import joint_clock87_panel as previous
from .joint_clock87_panel import rig,delivery,play,app,c

ROOT=Path("artifacts/cl2089_active_posture")
PLAN=ROOT/"PROTOCOL.md"
OUT=ROOT/"summary.json"
TAPE=ROOT/"motion.npz"
LEVELS=np.arange(-16,17,4)
MODES=("prepared","active","pitch")
FIELDS=("run","secondary","approach_s","first_velocity","lateral","elevation",
        "tilt","clearance","offset","rise","second_vertical","second_radius")


def targets(row,mode):
    base=np.asarray(row["command"])
    n=len(LEVELS)
    positions=LEVELS[:,None]*np.array([0.,1.,1.])
    origin=positions.copy() if mode=="prepared" else np.zeros_like(positions)
    u=np.zeros((n,len(base),5))
    rate=ref=np.zeros_like(positions)
    if mode not in MODES:
        raise ValueError(mode)
    for j in range(row["start"],row["end"]):
        request=base[j,1:4]+positions
        if mode=="pitch":
            # For the diagnostic only, saturate toward the indicated sign.
            request=np.where((LEVELS!=0)[:,None],34.*np.sign(LEVELS[:,None]),request)
        rate=rig.stance.rates.bound(request-ref-origin,origin+ref,rate)
        ref=ref+rate
        u[:,j,1:4]=ref
    if row["end"]:
        u[:,row["end"]:]=u[:,row["end"]-1:row["end"]]
    np.testing.assert_array_equal(u[len(u)//2],base)
    return origin,u


def stats(world,u,r):
    dense=world.advance(u[None],dense=True)
    samples=dense[0,:r["end"]].reshape(-1,26)
    result=np.full(len(FIELDS),np.nan)
    result[:2]=0.
    hits=c.contacts(samples)
    if not len(hits):
        return result
    first=samples[np.flatnonzero(samples[:,c.CLOSING]>0)[0]]
    heights=play.lift.common_heights(samples,c)
    result[0]=play.lift.streak(hits,heights,.045)
    result[1]=int(len(hits)>1)
    result[2:10]=[first[0]-r["start"]/30.,first[c.LIFT],first[16],first[17],
                   np.rad2deg(np.arcsin(first[10])),heights[0][1],first[c.RADIUS],hits[0,1]]
    if len(hits)>1:
        result[10:]=hits[1,[0,2]]
    return result


def run(name):
    t=process_time()
    cfg=previous.settings(name)
    src=previous.ROOT/f"{name}.json.gz"
    saved=delivery.read(src)
    assert delivery.pins(map(Path,saved["pins"]))==saved["pins"]
    results=np.full((len(MODES),64,len(LEVELS),len(FIELDS)),np.nan)
    for i in range(8):
        params,_,kernel=app.setup("desk",i)
        for j,p in enumerate(params):
            r=saved["groups"]["legacy"][8*i+j]
            for m,mode in enumerate(MODES):
                q,u=targets(r,mode)
                for a in range(len(u)):
                    if mode=="pitch" and a not in (0,4,8):
                        continue
                    w=rig.Court(p,kernel,q[a],**cfg)
                    y=results[m,i*8+j,a]=stats(w,u[a],r)
                    if a==4:
                        assert y[0]==r["combined"] and y[1]==int(len(r["clearance"])>1)
        print(name,i,round(process_time()-t,1),flush=True)
    files=rig.sources()|{PLAN,Path(__file__),Path(previous.__file__),Path(app.__file__),src}
    with (ROOT/(name+".npz")).open("xb") as f:
        np.savez_compressed(f,values=results,cpu=process_time()-t,pins=json.dumps(delivery.pins(files)))


if __name__=="__main__":
    for name in sys.argv[1:]:
        run(name)
