"""CL1966. Matched legal awards and movement, including all practice decisions."""
from pathlib import Path
from time import process_time
import numpy as np

from . import rival_reach_transfer as comparison, rival_reach_expand as expand, timing_motion as timing
from .rival_reach_transfer import OUT,ROOT,history,native,wide,save


def diff(a,b):
    return dict(n=len(a),total=int(a.sum()),gained=int((a&~b).sum()),lost=int((b&~a).sum()))


def grade(a,b):
    return dict(heights=a.sum(0).tolist(),nominal=diff(a[:,0],b[:,0]),
                stable=diff(a.all(1),b.all(1)))


def legal(trial,role):
    if trial["reason"]:
        return [False]*3
    return [g["win"] for g in trial[role]["grades"]]


def tune(rows,lateral):
    base = np.array([x["nominal"] for x in rows])
    ordinary,early = (np.array([legal(x,r) for x in rows]) for r in ("previous","urgent"))
    index = {(x["i"],x["j"]):i for i,x in enumerate(rows)}
    mask = np.array([bool(comparison.choice(x["pred"])) for x in rows])
    summary = {}
    for lag,j in zip((.5,1.,1.5),range(3)):
        y = early.copy()
        for x in lateral:
            y[index[x["i"],x["j"]]] = [g["win"] for g in x["results"][j]["grades"]]
        summary[str(lag)] = grade(y,base)
    selected = np.where(mask[:,None],y,base)
    return dict(old=grade(base,base),withdrawal=grade(ordinary,base),early=grade(early,base),
                wider=summary,n=int(mask.sum()),chosen=grade(selected,base))


def trial(x,label):
    return x["trials"][str(x["signs"][label] if label else 0)]


def windows(x,y):
    qa,qb = [np.vstack((r["history"],r["actual"]["q"][1:])) for r in (x,y)]
    n = min(len(qa),len(qb),len(x["prefix"])+len(x["tape"])+1)
    for q,r in ((qa,x),(qb,y)):
        u = np.vstack((r["prefix"],r["tape"]))[:n-1]
        assert len(u)==n-1
        yield dict(points=[dict(obs=[[None,None,qq] for qq in q[:n]],actions=u.tolist())])


def evaluation(rows,label):
    base = np.array([x["nominal"] for x in rows])
    selected = [trial(x,label) for x in rows]
    active = np.array([x["signs"][label]!=0 for x in rows])
    actual,no_extra = (np.array([legal(x,k) for x in selected]) for k in ("actual","ablation"))
    report={}
    for k in ("low","wide","rejoin","base"):
        ii = [i for i,r in enumerate(selected) if r.get("kind")==k]
        report[k] = grade(actual[ii],base[ii])
    paired = [tuple(windows(trial(x,None),trial(x,label))) for x in rows
              if x["signs"][label] and not trial(x,label)["reason"]]
    metrics = {}
    for name,games in zip(("original","new"),zip(*paired,strict=True),strict=True):
        measure = timing.motion(games)
        u = np.vstack([g["points"][0]["actions"] for g in games])
        measure["saturation"] = (np.abs(u)>=.8-1.e-10).mean(0).tolist()
        metrics[name] = measure
    return dict(n=int(active.sum()),failures=sum(bool(r["reason"]) for r in selected),
                by_kind=report,actual=grade(actual,base),no_wider=grade(no_extra,base),
                movement=metrics)


def assess():
    t0 = process_time()
    inputs = [native.TRAIN,expand.WIDER,OUT]
    practice,added,panel = [history.read(path) for path in inputs]
    assert all(history.digest(k)==v for data in (practice,added,panel) for k,v in data["pins"].items())
    cpu = [practice["cpu"],float(np.load(wide.BANK)["cpu"]),added["cpu"],panel["cpu"]]
    train = tune(practice["rows"],added["rows"])
    rows = panel["rows"]
    base = np.array([x["nominal"] for x in rows])
    assert all(legal(trial(x,None),"actual")==x["nominal"] for x in rows)
    results = {k:evaluation(rows,k) for k in ("rgb","ball")}
    benefit = results["rgb"]["actual"]
    promote = all(benefit[k]["gained"]>benefit[k]["lost"] for k in ("nominal","stable"))
    inputs += [Path(m.__file__) for m in (comparison,expand,timing,timing.prior)]
    inputs += [wide.BANK,Path(__file__)]
    return dict(practice=train,transfer=results,old=grade(base,base),pilot=promote,
                cpu=cpu+[process_time()-t0],pins=history.pins(inputs))


if __name__=="__main__":
    data = assess()
    save(ROOT/"results.json.gz",data)
    print(data["cpu"],data["practice"])
    for k,r in data["transfer"].items():
        print(k,r)
