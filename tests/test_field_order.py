from hashlib import sha256
from pathlib import Path
import gzip
import json
import numpy as np

from scripts.continual import field_order_score as job


def test_rates_do_not_require_a_dip():
    rng=np.random.default_rng(197795)
    n=132
    ref,rate=np.zeros((2,n,3))
    negative,positive,change=job.movement.BUDGET
    for t in range(120):
        w=rng.normal(0.,7.,(n,job.motor.DIM)) if t<115 else np.zeros((n,job.motor.DIM))
        step=job.movement.action(w,ref,rate,ref,rate,rng.normal(.09,.03,n),rng.normal(0,.6,n),True)
        assert (step<=positive).all() and (step>=-negative).all() and (abs(step-rate)<=change).all()
        ref+=step
        assert (ref>=-34).all() and (ref<=0.).all()
        rate=step
    assert not rate.any()


def test_measured_motion_matters_even_for_constant_commands():
    ref=np.zeros((4,13,3))
    q=ref.copy()
    q[1:,6,0]=[1.,3.,6.]
    q[3,7,0]=-6.
    costs=job.practice.penalty(q,ref)
    assert costs[0]==0. and np.all(np.diff(costs)>0.)


def test_actual_receipts():
    d=json.loads(gzip.decompress(job.OUT.read_bytes()))
    assert all(sha256(Path(p).read_bytes()).hexdigest()==h for p,h in d["pins"].items())
    for family,rows in d["rows"].items():
        for name,r in rows.items():
            assert len(r)==(384 if family=="desk" else 128)
            summary=d["summary"][family][name]
            assert summary==job.budget.summarize(r)
            if name.startswith("raised"):
                assert summary["dip"]==summary["positive"]==0
    scores=d["summary"]["desk"]
    assert [scores[k]["runs"][1] for k in job.MODES]==[63,20,34,0]
