"""CL1923. Evaluate delayed recognition under changes in action and material."""
from pathlib import Path
import numpy as np
from . import contrast_filter as model, recognize_motion_report as score
from hashlib import sha256
from time import process_time
import gzip
import json

LAWS, ROLES = score.SERIES[:2], score.ROLES
OLD = Path("artifacts/cl1902_repeat_damping")
WEAK = Path("artifacts/cl1909_motion_return")
ROOT = Path("artifacts/cl1923_contrast_filter")
RESULT = ROOT/"results.json.gz"
MODES = ("raw","context","last","reverse","lagged_truth","truth")


def run(offers,name,signature,models):
    memory = model.Filter()
    out = []
    for idx,row in enumerate(offers):
        if name=="truth":
            action = int(row["panel"]=="speed")
        elif name=="lagged_truth":
            action = int(idx>0 and offers[idx-1]["panel"]=="speed")
        else:
            action = int(memory.predict()>.5)
        chosen = row[ROLES[action]]
        observation = signature(row,action)
        before = memory.predict()
        l = model.evidence(models["raw" if name=="raw" else "context"],observation)
        if name=="last":
            memory.probability = .5
        after = memory.update(-l if name=="reverse" else l)
        out.append(dict(i=row["i"],j=action,n=chosen["n"],floor=chosen["floor"],prior=before,
                        update=after,evidence=l))
    return out


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def main():
    files = [Path(__file__),ROOT/"PROTOCOL.md",score.RESULT,*(Path(m.__file__) for m in
             (model,model.arc,model.prior,model.prior.arc_balance,score))]
    def read(p):
        files.append(p)
        r, = load(p)
        return model.observe(r["detections"])
    practice = [[read(OLD/law/f'active-{i}.json.gz') for law in LAWS] for i in range(24)]
    models = {k:model.train(practice,n) for k,n in (("context",6),("raw",1))}
    corpus = {k:[[read(score.ROOT/k/law/f'active-{i}.json.gz') for law in LAWS] for i in range(24)] for k in ROLES}
    other = {k:[[read(WEAK/k/f'active-{i}.json.gz')] for i in range(24)] for k in ('base','recent','rehearsal')}
    def signature(row,j):
        return corpus[ROLES[j]][row["i"]][LAWS.index(row["panel"])]
    accuracy = {}
    for key,obs in dict(**corpus,**{"weak_"+k:v for k,v in other.items()}).items():
        accuracy[key] = dict(observed=sum(q is not None for row in obs for q in row))
        for k,v in models.items():
            matrix = np.array([[model.evidence(v,q) for q in row] for row in obs])
            success = (matrix>0)==np.arange(matrix.shape[1])
            accuracy[key][k] = dict(evidence=matrix,correct=success.sum(0),
                                    by_group=success.reshape(4,-1).sum(1))
    lookup = {(r["panel"],r["i"]):r for r in load(score.RESULT)["rows"]}
    report, paths = {},{}
    for series in score.SERIES:
        seq = [int(series.startswith("speed"))^int(series.endswith("first") and i%6 in (2,3))
               for i in range(24)]
        offers = [lookup[LAWS[j],i] for i,j in enumerate(seq)]
        report[series],paths[series] = {},{}
        for name in (*MODES,*ROLES,"carry","latest","oracle"):
            trace = []
            for i in range(0,24,6):
                group = offers[i:i+6]
                trace.extend(run(group,name,signature,models) if name in MODES else score.run(group,name))
            paths[series][name] = trace
            v = score.summarize(offers,trace)
            right = np.array([s["j"] for s in trace])==seq
            v.update(correct=right.sum(),accuracy=right.reshape(4,6).sum(0))
            if name in MODES:
                v["after"] = ((np.array([t["update"] for t in trace])>.5)==seq).sum()
            report[series][name] = v
    out = dict(report=report,paths=paths,models=models,accuracy=accuracy,
                        practice=practice,corpus=corpus,other=other,pins={str(p):sha256(p.read_bytes()).hexdigest() for p in files},
               cpu=process_time())
    with RESULT.open("xb") as f:
        f.write(gzip.compress(json.dumps(out,default=lambda v:v.tolist(),allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    main()
