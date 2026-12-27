"""CL1931. Sensitivity of the same two-action experiment to ordering."""
from hashlib import sha256
import itertools
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import first_material_score as study

ROOT = study.ROOT
OUT = ROOT/"ordering.json"
ORDERS = ("steady","weak_first","strong_first","free")


def paths(rows,order):
    low = [r for r in rows if r["level"]<.58]
    high = [r for r in rows if r["level"]>=.58]
    if order=="free":
        for p in itertools.permutations(rows):
            yield [p]
        return
    for a,b in itertools.product(itertools.permutations(low),itertools.permutations(high)):
        if order=="steady":
            yield [a,b]
        elif order=="weak_first":
            yield [a+b]
        elif order=="strong_first":
            yield [b+a]
        else:
            raise ValueError(order)


def main():
    data = study.pair.read(study.OUT)["paths"]
    metadata = study.pair.read(study.exp.RESULT)["rows"]
    records = [dict(level=r["level"],rehearsal=data["rehearsal"][i],mixed=data["broad"][i])
               for i,r in enumerate(metadata)]
    report = {}
    for group in range(4):
        batch = records[6*group:6*group+6]
        for name in study.NAMES:
            path = study.run(batch,name)
            assert [dict(s,i=s['i']+6*group) for s in path]==data[name][group*6:group*6+6]
        for order in ORDERS:
            stack = []
            for blocks in paths(batch,order):
                scores = []
                for name in study.NAMES:
                    hits = [r for part in blocks for r in study.run(part,name)]
                    scores.append([sum(r["n"] for r in hits),sum(r["n"]>0 for r in hits),
                                   sum(r["n"]>1 for r in hits),sum(r["floor"] for r in hits)])
                stack.append(scores)
            stats = np.asarray(stack)
            report.setdefault(order,[]).append(dict(count=len(stack),first=stats[0],mean=stats.mean(0),
                                                    low=stats.min(0),high=stats.max(0)))
    paths_used = [study.OUT,study.exp.RESULT,Path(study.__file__),Path(__file__),ROOT/"ORDER.md"]
    result = dict(roles=study.NAMES,scores=report,cpu=process_time(),
                  pins={str(p):sha256(p.read_bytes()).hexdigest() for p in paths_used})
    with OUT.open("x") as f:
        json.dump(result,f,default=lambda v:v.tolist(),allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
