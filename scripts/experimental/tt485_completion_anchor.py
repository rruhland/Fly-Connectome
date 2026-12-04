"""Matched untrained action-history control at the same physical late handoff."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt485_completion_fade as exp
from .tt4_transfer_trial import _hash, _read, _write

PLAN=exp.ROOT/"anchor.protocol.json"


def seal():
    e=exp.enroll()
    p=dict(main_plan=_hash(exp.PLAN),actor_sha256=_hash(Path(__file__)),cards=e["assisted"],
           treatment="The same physical TT480 late-cut assisted policy and clocks. On the direct tail "
                     "issue only .58 times the previous actual signed rate plus .42 times the current "
                     "inherited TT480 feedback, with normal actuator rails. No fitted output.")
    if PLAN.exists():
        assert _read(PLAN)==p
    else:
        _write(PLAN,p)
    return p


def run(core):
    p=seal();plan=exp.enroll();exp.source.worker([core],"teacher")
    def anchor(model,k,u,ref,stride,lo,hi):
        return np.clip(np.r_[u,0.],np.maximum(-.8,(lo-ref)/stride),np.minimum(.8,(hi-ref)/stride))
    fmodel=exp.ROOT/"completion-1.npz"
    for c in p["cards"]:
        f=exp.ROOT/f"assisted-{c['id']}-anchor.json.gz"
        if f.exists():
            r=_read(f);assert r["anchor_protocol"]==_hash(PLAN) and r["card"]==c
            continue
        with patch.object(exp,"correct",anchor):
            a=exp.native(c,plan["shots"][str(c["id"])],fmodel,"late")
        _write(f,dict(a,anchor_protocol=_hash(PLAN)))
        s=a["summary"]
        print("TT485 anchor",c["id"],s["legal"],s["teacher_ticks"],s["tail_legal"],round(s["cpu_s"],2),flush=True)


if __name__=="__main__":
    import os
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","run"));p.add_argument("--core",type=int,default=1)
    a=p.parse_args();os.sched_setaffinity(0,{a.core})
    if a.mode=="seal":seal()
    else:run(a.core)
