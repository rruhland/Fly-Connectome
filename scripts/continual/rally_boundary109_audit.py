"""Resumable CL2109 independent replay and offline cuts on variable-length rosters.

The registered game driver, witness, public reissue and scoring are unchanged.
Only independent per-game outputs may be reused. Live play cannot read them.
"""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch
import numpy as np

from . import rival_guarded_witness as archive,rally_boundary109 as app
from .rally_boundary109 import ROOT,ROLES,job,proof,pressure,batch,match,N

study=app.declared()
PLAN=ROOT/"PROTOCOL.md"


def src():
    from scripts.experimental import tt1432_long_cut as long,tt462_streak_witness as oracle
    from . import intercept_games as native
    return {PLAN,Path(__file__),study.declaration,study.manifest,Path(batch.__file__).with_suffix(".cpp"),
            *(Path(m.__file__) for m in (app,batch,native,archive,job,proof,proof.witness,
           proof.witness.check,pressure,pressure.clearance,oracle,long,long.P.cache,long.P.T,
           long.P.V,proof.witness.cameras,proof.witness.cameras.capture,
           proof.witness.cameras.capture.rival_rgb,match,match.feed,match.native,match.referee))}


def verify(role,n=N):
    from scripts.experimental import tt1432_long_cut as long
    if role not in ROLES or not 0<n<=N:
        raise ValueError("invalid role or length")
    start=process_time()
    cache=Path.home()/".cache"/"fly-connectome"/"court-proofs"/ROOT.name/role
    keep=pressure.monitor
    native=proof.witness.repeat
    files=src()
    notes=[]
    added=[]
    taken=[]
    all_counts=Counter()
    limits=long.P.T.motor("prior")

    @contextmanager
    def monitor(evidence):
        with keep(files) as checks:
            evidence.update(files)
            def observe(w,a,g,capture):
                i=len(notes)
                path=ROOT/f"{role}-{i}.json.gz"
                assert i<n and job.read(path)["i"]==i
                def fresh():
                    call,done=archive.tap(a,g,i,limits,long)
                    t=process_time()
                    initial=len(checks)
                    prior=counts.copy()
                    with patch.object(a,"exchange",call):
                        report=native(w,a,g,capture)
                    chunk=checks[initial:]
                    del checks[initial:]
                    added.append(process_time()-t)
                    return report,dict(rows=chunk,batch=dict(counts-prior)),added[-1],done()
                row,cuts=archive.checkpoint(cache,files|{path},fresh)
                evidence_=row["coverage"]
                assert [p["scored"] for p in evidence_["rows"]]==[p["closing_count"] for p in g["points"]]
                assert len(cuts["index"])>0 and (cuts["index"][:,0]==i).all()
                proof.witness.check.check_points(g,row["proof"])
                checks.extend(evidence_["rows"])
                all_counts.update(evidence_["batch"])
                notes.append(row)
                taken.append(cuts)
                return row["proof"]
            with patch.object(proof.witness,"repeat",observe):
                yield checks
    with batch.enabled() as counts:
        if n<N:
            with study.court(role),TemporaryDirectory() as tmp,monitor(set()):
                paths=[job.path(role,i) for i in range(n)]
                proof.witness.verify(paths,study.manifest,Path(tmp)/"partial.json")
            assert len(notes)==n
            return
        with patch.object(pressure,"monitor",monitor):
            report=study.verify(role)
    assert len(notes)==N and len(taken)==N
    assert all_counts["samples"]>0
    target=ROOT/f"cuts-{role}.npz"
    joined={k:np.concatenate([x[k] for x in taken]) for k in taken[0]}
    with target.open("xb") as f:
        np.savez_compressed(f,**joined)
    files.update({target,ROOT/f"{role}.json",ROOT/f"clearance-{role}.json"})
    pins=job.pins(files)
    match.write_once(target.with_suffix(".json"),dict(saved=len(joined["index"]),pins=pins))
    prior_seconds=sum(r["cpu"] for r in notes)
    local=process_time()-start
    result=dict(**report,batch=all_counts,uncached=counts,witness_cpu=prior_seconds,local=local,cpu=local+prior_seconds-sum(added),pins=pins)
    match.write_once(ROOT/f"panel-{role}.json",result)
    print(role,report["median"],report["totals"],all_counts,flush=True)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    verify(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else N)
