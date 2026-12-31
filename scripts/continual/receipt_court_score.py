"""CL2019. Score training transfer, repeated contacts and the movement through expiry."""
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import receipt_court_panel as study
from .receipt_court_panel import active,fit,ROOT,read,pins

OUT = ROOT/"summary.json"


def state(r, key):
    if key=="measured":
        return np.asarray(r["q"])
    u = np.array(r["command"])[:,1:4]
    return np.vstack([np.zeros((1,3)),u,np.tile(u[-1],(15,1))])


def body(rows,key):
    s = active.s
    joints = np.array([state(r,key) for r in rows])
    assert joints.shape[1:]==(76,3)
    k = np.array([r["end"] for r in rows])
    after = joints[np.arange(len(rows))[:,None],k[:,None]+np.arange(16)]
    motion = np.array([s.audit.motion(joints[:,:61,j:j+1]).mean(0) for j in range(3)])
    start = np.array([r["start"] for r in rows])
    use = k-start>=15
    ids = np.flatnonzero(use)
    early = joints[ids[:,None],start[ids,None]+np.arange(16)]
    return dict(by_axis=motion.tolist(),full=s.audit.motion(joints[:,:61]).mean(0).tolist(),
                past_stop_counts=abs(np.diff(after,axis=1)).sum(1).mean(0).tolist(),
                control_n=len(ids),control=s.audit.motion(early).mean(0).tolist() if len(ids) else None)


def grade(rows):
    power = np.array([r["power"] for r in rows])
    strict = np.array([r["strict"] for r in rows])
    assert (strict<=power).all()
    return dict(n=len(power),active=sum(r["active"] for r in rows),powers=int(power.sum()),
                peak=int(power.max()),median=float(np.median(power)),strict=int(strict.sum()),
                runs=[int((power>=i).sum()) for i in range(1,6)],
                strict_runs=[int((strict>=i).sum()) for i in range(1,6)],
                learned=sum(r["before"]!=r["after"] for r in rows),
                positive_start=sum(any(np.array(r["command"])[r["start"],1:4]>0) for r in rows if r["active"]),
                issued=body(rows,"issued"), measured=body(rows,"measured"))


def contrast(policy,other):
    a = np.array([r["power"] for r in policy])
    b = np.array([r["power"] for r in other])
    saved = []
    lost = []
    for i in range(1,5):
        saved.append(np.flatnonzero((a>=i)&(b<i)).tolist())
        lost.append(np.flatnonzero((a<i)&(b>=i)).tolist())
    return dict(delta=int(a.sum()-b.sum()),gained=saved,lost=lost,
        changed=sum(u["command"]!=v["command"] for u,v in zip(policy,other,strict=True)))


def results(games):
    group = [g["group"] for g in games]
    table = {}
    allrows = {k:[row for g in games for row in g["histories"][k]]
               for k in games[0]["histories"]}
    for name,rows in allrows.items():
        labels = np.repeat(group,4)
        history = [[] for _ in range(4)]
        for i,r in enumerate(rows):
            history[i%4].append(r)
        d = table[name] = dict(total=grade(rows),first=grade(history[0]),later=grade(
            [r for i,r in enumerate(rows) if i%4]),visits=[grade(v)["powers"] for v in history],
            groups={k:grade([r for r,x in zip(rows,labels) if x==k]) for k in study.GROUPS},
            ordered=[[r["power"] for r in rows[i:i+4]] for i in range(0,len(rows),4)])
        if name.endswith("carry"):
            d["vs_frozen"] = contrast(rows,allrows[name.replace("_carry","_frozen")])
        if not name.startswith("same"):
            d["vs_nominal"] = contrast(rows,allrows["same_"+name.rsplit("_",1)[1]]
                                       if not name.endswith("change") else allrows["same_carry"])
        if name.endswith("change"):
            after = lambda v:[r for j,r in enumerate(v) if j%4>=2]
            d["after_vs_prior_exposure"] = contrast(after(rows),after(allrows[name.replace("change","carry")]))
    return table


def run():
    t0 = process_time()
    files = {Path(__file__),fit.FIT}
    fitdata = read(fit.FIT)
    games = []
    for i in range(8):
        p = ROOT/f"desk-{i}.json.gz"
        g = read(p)
        files.add(p)
        files.update(map(Path,g["pins"]))
        assert i==g["i"]
        np.testing.assert_array_equal(g["params"],study.environment(i).p)
        games.append(g)
    table = results(games)
    for name,d in table.items():
        a = d["total"]
        print(name,a["powers"],a["runs"],a["strict"],a["active"],d["visits"],a["learned"],
              np.round(a["measured"]["full"],3))
    files.update(map(Path,fitdata["pins"]))
    cost = sum(g["cpu"] for g in games)+fitdata["cpu"]+process_time()-t0
    with OUT.open("x") as f:
        json.dump(dict(policies=table,body=fitdata["stats"],cpu=cost,pins=pins(files),
                       public=fitdata["public"]),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
