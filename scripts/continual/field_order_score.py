"""CL1977. Evaluate separate, stationary, all-offer releases with measured movement."""
from contextlib import nullcontext
from unittest.mock import patch
from pathlib import Path
from hashlib import sha256
from time import process_time
import numpy as np
import gzip
import json

from . import field_budget_score as budget
from . import field_order_train as practice
from .field_order_train import ROOT, MODES, c, d, motor, train, audit, prior, movement

OUT = ROOT/"test.json.gz"
SEED = 197731


def evaluate(drops,name):
    if name in prior.GROUPS:
        return budget.evaluate(drops,np.load(prior.path(name))["weights"],name)
    w = np.load(ROOT/f"{name}.npz")["weights"]
    with practice.using(name),patch.object(prior,"use",lambda _: nullcontext()):
        rows = budget.evaluate(drops,w,"pulse")
    if name.startswith("raised"):
        assert not any(any(r["new_position"]) or any(r["new_sign"]) for r in rows)
    return rows


def run():
    start=process_time()
    reports={}; summaries={}
    for j,condition in enumerate(("desk","soft","broad","quick")):
        drops=d.draw(np.random.default_rng(SEED+j),384 if not j else 128,60,condition)
        rows=reports[condition]={};scores=summaries[condition]={}
        for name in ("same","gentle","pulse",*MODES):
            rows[name]=evaluate(drops,name)
            scores[name]=a=budget.summarize(rows[name])
            print(condition,name,a["runs"],a["strict"],a["powers"],a["peak"],a["positive"],a["past8"],
                  np.round(a["measured"],2),round(a["coast"],2),flush=True)
    sources = [Path(__file__),practice.PLAN,d.OLD,d.CURVES,c.CPP,c.CPP.with_name("sliding_impact.inc"),
               c.CPP.with_name("fast_impact.cpp"),*[ROOT/f"{name}.npz" for name in MODES],
               *[prior.path(name) for name in ("same","gentle","pulse")],
               *[Path(m.__file__) for m in (practice,prior,movement,movement.field_budget,movement.rates,
                                            d,c,motor,train,audit,budget)]]
    pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sources}
    result=dict(rows=reports,summary=summaries,pins=pins,cpu=process_time()-start)
    with OUT.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    print(result["cpu"])


if __name__=="__main__":
    run()
