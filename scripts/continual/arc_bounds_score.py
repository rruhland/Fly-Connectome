"""CL1865. Keep old policy and all available observations identical across fits."""
from pathlib import Path
import numpy as np

from . import arc_bounds as rule, arc_choice_score as score
from .arc_choice_score import practice, policy, reader

ROOT = Path("artifacts/cl1865_arc_bounds")
FITS = ("original", "resolved", "zero", "complete")


def labels(files):
    raw = list(practice.data(files))
    training = reader.read(practice.CUES)["first"]
    counts = []
    for name,(size,width) in reader.SIZE.items():
        for g in range(size):
            y = []
            for i in range(g*width,(g+1)*width):
                paths = reader.paths(name,i)
                right = paths["cyclic"]
                if name=="original" and training[i] is None:
                    right = paths["ordinary"].with_name(f"prior-{i%24}.json.gz")
                left = paths["ordinary"]
                assert left in files and right in files
                a,b = (reader.grade(reader.read(p)[0]) for p in (left,right))
                y.append((a["seed"],b["n"]-a["n"]))
            counts.append(y)
    examples = []
    for history,grades in zip(raw,counts,strict=True):
        for action in policy.MOTORS:
            bank = []
            for (key, readings),(seed, grade) in zip(history,grades,strict=True):
                z = {k:v["balance"] for k,v in readings.items()}
                j = policy.retrieve(bank,key)
                if j is not None and all(obs.measured for obs in z.values()):
                    bounds = [rule.interval(z[k]) for k in policy.MOTORS]
                    examples.append(dict(seed=seed, x=policy.vector(key,bank,j), grade=grade,
                                 previous=action, paired=bounds, resolved=rule.target(z),
                                 original=bounds[1][0]-bounds[0][0], complete=all(l==h for l,h in bounds)))
                bank.append((key,action,z[action]))
    return examples


def train(samples, method):
    a, b, actual = [], [], []
    for r in samples:
        if method=="resolved" and r["resolved"] is None:
            continue
        if method=="complete" and not r["complete"]:
            continue
        target = r["original"] if method=="original" else (r["resolved"] or 0)
        a.append(r["x"])
        b.append(target)
        actual.append(r["grade"])
    y, ref = np.asarray(b),np.asarray(actual)
    audit = dict(n=len(a), nonzero=(y!=0).sum(), correct=(ref*y>0).sum(), false=((ref==0)&(y!=0)).sum(),
                 wrong=(ref*y<0).sum(), missed=((ref!=0)&(y==0)).sum(), mae=abs(y-ref).mean())
    return (np.asarray(a),y),audit


def compare(rows, model):
    bank = []
    decisions = []
    for i,r in enumerate(rows):
        offers = {k:policy.Lesson(**r[k]["readout"]["balance"]) for k in policy.MOTORS}
        bank.append((np.asarray(r["key"]),lambda k,items=offers:items[k]))
        if (i+1)%4==0:
            decisions.extend(policy.history(model,bank,"learn"))
            bank = []
    return decisions


def main():
    files = [ROOT/"PROTOCOL.md",Path(__file__),Path(rule.__file__),Path(score.__file__),
             *practice.inputs(),score.FREEZE,score.RESULT,practice.FIT]
    samples = labels(files)
    original = score.models()["balance"]
    data = reader.read(score.RESULT)
    rows = data["rows"]
    audit, stats = {}, {}
    for method in FITS:
        model, audit[method] = train(samples,method)
        decisions = compare(rows,model)
        if method=="original":
            for x,y in zip(model,original,strict=True):
                np.testing.assert_array_equal(x,y)
        for r,d in zip(rows,decisions,strict=True):
            if method=="original":
                assert d==r["choice"]["learn"]
            r["choice"][method] = d
    for r in rows:
        both = r["governed"]["n"]>r["landing"]["n"]
        for name,ok in (("oracle",True),("eligible",r["choice"]["learn"]["source"] is not None)):
            r["choice"][name] = dict(action=policy.MOTORS[int(ok and both)])
    for k in (*FITS,*policy.MOTORS,"oracle","eligible"):
        stats[k] = score.aggregate(rows,k)
    assert stats["original"]["n"]==data["stats"]["learn"]["n"]
    reader.write(ROOT/"results.json.gz",files,examples=samples,audit=audit,stats=stats,
                 choices=[dict(seed=r["seed"],choice=r["choice"]) for r in rows])


if __name__=="__main__":
    main()
