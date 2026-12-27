"""CL1933. Compare travel first, then lift margin and movement costs separately."""
import numpy as np
from scipy.stats import rankdata
from .movement_contrast_score import model, pair, io, ROOT, RESULT, ROLES


def margin(r,j):
    if len(r["hits"])<=j or r["hits"][j][3]>=r["deadline"]:
        return -1.
    v,h = r["hits"][j][:2]
    return np.clip(min((v-.05)/.15,(h-.045)/.025),-1.,1.)


def rank(x,y):
    a,b = np.sign(x),np.sign(y)
    different = b!=0
    rho = None
    if np.ptp(x) and np.ptp(y):
        rho = np.corrcoef(rankdata(x),rankdata(y))[0,1]
    return dict(n=len(x),rho=rho,changed=different.sum(),same=((a==b)&different).sum(),
                opposite=(a*b<0).sum(),tied=((a==0)&different).sum())


def ok(a,b):
    timing = all(np.all(np.array(a[k])<=b[k]) for k in ("shifts","upper"))
    def smooth(k):
        x,y = [r["motion"][k] for r in (a,b)]
        u,v = [m["axes"]["arm"] for m in (x,y)]
        return (x["rapid"]>=y["rapid"] and u["jerk_per_speed"]>=v["jerk_per_speed"]
                and .95<=v["speed"]/u["speed"]<=1.05)
    tail = None not in (a["complete"],b["complete"]) and a["complete"]>=b["complete"]
    return [timing,smooth("issued"),smooth("measured"),tail]


def total(y):
    n = np.array([r["n"] for r in y])
    return [n.sum(),*((n>=j).sum() for j in (1,2,3)),
            *(sum(r[k] for r in y) for k in ("high","floor","strong"))]


def choose(rows,vote):
    a = [r["actors"]["rehearsal"] for r in rows]
    b = [r["actors"]["mixed" if v>0 else "rehearsal"] for r,v in zip(rows,vote,strict=True)]
    d = np.array([y["n"]-x["n"] for x,y in zip(a,b,strict=True)])
    gain = d>0
    gates = np.array([ok(x,y) for x,y in zip(a,b,strict=True)])
    losses = [sum(x["n"]>=j>y["n"] for x,y in zip(a,b,strict=True)) for j in (1,2,3)]
    return dict(mixed=int((vote>0).sum()),total=total(b),wins=gain.sum(),losses=(d<0).sum(),
                lost=losses,gates=gates[gain].sum(0),pass_all=gates[gain].all(1).sum(),
                delta=d.sum())


def report(rows):
    y = np.array([r["actual"] for r in rows])
    metrics = {}
    actors = [[r["actors"][k] for k in ROLES] for r in rows]
    effect = np.array([[margin(b,1)-margin(a,1),margin(b,2)-margin(a,2),b["n"]-a["n"]]
                       for a,b in actors]).T
    for k in (*model.MODELS,"truth"):
        x = y if k=="truth" else np.array([r["forecast"]["models"][k]["travel"] for r in rows])
        metrics[k] = dict(mae=np.abs(y-x).mean(0),
                travel=[rank(u,v) for u,v in zip(x.T,y.T,strict=True)])
        for key,v in (("up",x[:,0]),("down",-x[:,-1])):
            metrics[k][key] = dict(zip(("first","next","powers"),
                                        [rank(v,z) for z in effect],strict=True),vote=choose(rows,v))
    return dict(n=len(rows),fixed={k:total([r["actors"][k] for r in rows]) for k in ROLES},
                metrics=metrics)


def main():
    rows = pair.read(RESULT)["rows"]
    assert all(r["actual"] and not (r["late"] or r["expired"] or r["after"]) for r in rows)
    lead = [r["lead"] for r in rows]
    later = [r for r in rows if r["i"]%6]
    out = dict(all=report(rows),later=report(later),first=report([r for r in rows if not r["i"]%6]),
               lead_ms=[min(lead),np.median(lead),max(lead)],
               fewer_than_two=sum(t<2e3/30.-1e-8 for t in lead),
               absent=[[sum(len(r["actors"][k]["hits"])<=j for r in rows) for k in ROLES] for j in (1,2)],
               expired=[[sum(any(h[3]>=r["actors"][k]["deadline"] for h in r["actors"][k]["hits"][j:j+1])
                      for r in rows) for k in ROLES] for j in (1,2)])
    for law in ("constant","speed"):
        out[law] = report([r for r in rows if r["law"]==law])
    for g in range(4):
        out[f"omit{g}"] = report([r for r in rows if r["i"]//6!=g])
        out[f"omit_later{g}"] = report([r for r in later if r["i"]//6!=g])
    io.save(ROOT/"summary.json",out)
    print(pair.cpu())


if __name__=="__main__":
    main()
