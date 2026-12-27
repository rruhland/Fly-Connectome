"""CL1880. Reissue causally and grade movement, including radius on disk misses."""
from pathlib import Path
import numpy as np

from . import rim_authority as actor, rim_authority_setup as setup
from .rim_authority_setup import ROOT, BANK, pair, prior, sessions, films
from .cycle_feedback import heights

RESULT = ROOT/"results.json.gz"
ROLES = actor.ROLES


def inputs():
    return [ROOT/"PROTOCOL.md",BANK,Path(__file__),Path(actor.__file__),Path(setup.__file__),
            *(Path(m.__file__) for m in (prior,prior.verifier,prior.verifier.quality,
                                         prior.verifier.quality.motion_quality,prior.verifier.quality.motor))]


def evaluate(e,row,x,play,sim,learning="carry"):
    p, = e["p"]
    states = np.repeat(e["state"][None],len(x),axis=0)
    u,q = play(p,e,x,states,learning=learning)
    pair.common.validate(e,u)
    h = sim(p,u,e["setup"])
    n,high = pair.common.grade(sim,e,u)
    rise = heights(h,e["deadline"])
    slots = []
    for j in range(len(x)):
        changed = np.flatnonzero((u[j]!=e["tape"]).any(1))
        start = int(changed[0]) if len(changed) else None
        skim = h[j,:,:5]
        assert n[6,j]==pair.run.fit.prev.count(h[j:j+1],e["deadline"])[0]
        motion = prior.verifier.quality.movement(u[j],q[j],e["r"]["start"],e["stop"],row)
        slots.append(dict(first=None if start is None else start+1,n=n[6,j],high=high[6,j],
                          floor=n[:,j].min(),strong=high[:,j].min(),rises=rise[j],shifts=n[:,j],
                          hits=h[j,skim[:,2]>0],motion=motion))
    return u,q,slots


def stats(rows,role):
    series = [d[role] for d in rows]
    n = np.array([r["n"] for r in series])
    d = n-np.array([r["base"]["n"] for r in rows])
    groups = {}
    for r,a in zip(rows,d,strict=True):
        key = r["panel"]+str(r["i"]//(6 if r["panel"]=="original" else 4))
        groups[key] = groups.get(key,0)+a
    a = np.array([r["base"]["n"] for r in rows])
    past = [x["motion"]["tail"] for x in series if x["motion"] and x["motion"]["tail_frames"]==15]
    return dict(**{k:sum(r[k] for r in series) for k in ("n","floor","high","strong","rises")},
                reach=(n[:,None]>=np.arange(1,9)).sum(0),median=np.median(n),
                gains=sum(d.clip(min=0)),losses=sum(-d.clip(max=0)),groups=groups,omit=d.sum()-max(groups.values()),
                saved=[np.sum((n>=j)&(a<j)) for j in (1,2,4)],
                displaced=[np.sum((n<j)&(a>=j)) for j in (1,2,4)],
                modified=sum(s["first"] is not None for s in series),
                tail=[len(past),np.mean(past) if past else None],motion=prior.verifier.continuity(series,"motion"))


def main():
    rows = []
    with pair.runtime() as (play,sim):
        for d,e,row in setup.batch():
            fired,x = actor.control(e["x"],e["frames"],e["switch"],e["cycle"])
            u,q,slots = evaluate(e,row,x,play,sim)
            np.testing.assert_array_equal(e["tape"],u[0])
            np.testing.assert_allclose(q[0],[t["measured"][1:4] for t in row["trace"][16:]],rtol=0,atol=1.e-8)
            onset = e["r"]["start"]
            warning = {k:[j+onset+1,y] for k,(j,y) in fired.items()}
            for j,s in enumerate(slots):
                if s["first"] is not None:
                    assert s["first"]>=onset+1+np.flatnonzero(np.any(x[j]!=x[0],axis=1))[0]
            rows.append(dict(seed=d["seed"],i=d["i"],panel=d["name"],entry=d["entry"],
                             warning=warning,**dict(zip(ROLES,slots,strict=True))))
            if len(rows)%12==0:
                print(len(rows),pair.cpu(),flush=True)
    assert len(rows)==120
    data = {panel:{k:stats(items,k) for k in ROLES} for panel,items in
            (("development",rows[:96]),("repeat",rows[96:]),("all",rows))}
    sessions.base.write(RESULT,dict(rows=rows,stats=data,pins=films.src.pins(inputs()),cpu=pair.cpu()))


if __name__=="__main__":
    main()
