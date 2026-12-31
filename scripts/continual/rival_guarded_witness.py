"""CL2017. Save independent game proofs separately so a witness can resume."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import rival_guarded as study
from .rival_guarded import pressure,proof,job


def tap(a,game,index,limits,long):
    """Only observe the same three decision points as CL1986, externally."""
    mask={tick:(p,(index,k,j,tick-offset)) for p,k,j,m,offset,trial,ticks in proof.windows(game)
          for tick in ticks}
    assert len(mask)==sum(len(r[-1]) for r in proof.windows(game))
    rows=[]
    orig=a.exchange
    prev=None
    t=0
    def action(*args,**kwargs):
        nonlocal t,prev
        if t in mask:
            p,key=mask.pop(t)
            assert prev is not None and key[-1]>0
            q=a.joints.copy()
            ref=a.data.ctrl[a._arm_ids[1][2]].copy()
            args0=np.zeros_like(limits.actor.gain),q,prev,ref,limits.limits[0]
            observed=long.P.cache._Cut.capture(a,args0)
            obs=p["obs"][key[-1]]
            np.testing.assert_array_equal(q[:5],obs[2])
            np.testing.assert_allclose(ref[:5],obs[3],atol=1.e-10,rtol=0.)
            rows.append(dict(index=key,state=observed.state,received=observed.received,q=q,
                 prev=prev,ref=ref,latch=long.P.V.table_contact(p["events"],key[-1])))
        prev=a.joints.copy()
        t+=1
        return orig(*args,**kwargs)
    def finish():
        assert not mask and t==sum(len(p["obs"]) for p in game["points"])
        return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    return action,finish


def pinset(files):
    return sha256(json.dumps(job.pins(files),sort_keys=True).encode()).hexdigest()


def checkpoint(path,inputs,create):
    key=pinset(inputs)
    dest=path/(key+".npz")
    if not dest.exists():
        proof_row,coverage,seconds,cuts=create()
        payload=json.dumps(dict(proof=proof_row,coverage=coverage,cpu=seconds,key=key),
                           allow_nan=False,separators=(",",":")).encode()
        path.mkdir(exist_ok=True,parents=True)
        tmp=dest.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f,meta=np.frombuffer(payload,dtype=np.uint8),**cuts)
        tmp.replace(dest)
        dest.with_suffix(".sha256").write_text(sha256(dest.read_bytes()).hexdigest())
    if sha256(dest.read_bytes()).hexdigest()!=dest.with_suffix(".sha256").read_text():
        raise ValueError("Incomplete native proof checkpoint")
    with np.load(dest,allow_pickle=False) as d:
        meta=json.loads(d["meta"].tobytes())
        assert meta["key"]==key
        return meta,{k:d[k] for k in d.files if k!="meta"}


def dump(path,record):
    data=json.dumps(record,allow_nan=False,separators=(",",":"))+"\n"
    if path.exists():
        assert json.loads(path.read_bytes())==json.loads(data)
        return
    tmp=path.with_suffix(".new")
    with tmp.open("w") as f:
        f.write(data)
    tmp.replace(path)


def verify(panel,app=study):
    from scripts.experimental import tt1432_long_cut as long,tt462_streak_witness as oracle
    from . import intercept_games as native
    start=process_time()
    inputs={Path(__file__),Path(app.__file__),app.PLAN,Path(native.__file__)}
    inputs.update(Path(m.__file__) for m in (job,proof,proof.witness,proof.witness.check,
         pressure,pressure.clearance,oracle,long,long.P.cache,long.P.T,long.P.V,proof.witness.cameras,
         proof.witness.cameras.capture,proof.witness.cameras.capture.rival_rgb))
    notes=[]
    columns=[]
    cache=Path.home()/".cache"/"fly-connectome"/"court-proofs"/app.ROOT.name/panel
    with app.court(panel),pressure.monitor(inputs) as checks:
        paths,out,cuts=proof.inputs(panel)
        inputs.add(job.DECK)
        before=process_time()
        limits=long.P.T.motor("prior")
        native_witness=proof.witness.repeat
        def resume(w,a,g,capture):
            i=len(notes)
            source=paths[i]
            assert job.read(source)["i"]==i
            def create():
                action,finish=tap(a,g,i,limits,long)
                t=process_time()
                assert not checks
                with patch.object(a,"exchange",action):
                    result=native_witness(w,a,g,capture)
                shadow=checks[:]
                checks.clear()
                return result,shadow,process_time()-t,finish()
            row,arrays=checkpoint(cache,inputs|{source},create)
            assert row["coverage"][-1]["scored"]==g["returns"] and (arrays["index"][:,0]==i).all()
            proof.witness.check.check_points(g,row["proof"])
            notes.append(row)
            columns.append(arrays)
            return row["proof"]
        # All serves, order and complete score records are checked even on a
        # resumed run. Each uncached game uses the full stock independent path.
        cache.mkdir(parents=True,exist_ok=True)
        report=cache/"assembled.json"
        if report.exists():
            report.unlink()
        with patch.object(proof.witness,"repeat",resume):
            proof.witness.verify(paths,job.DECK,report)
        assert len(columns)==len(paths)==24 and not checks
    data=json.loads(report.read_bytes())
    assert job.pins(map(Path,data["pins"]))==data["pins"]
    all_files=inputs|set(map(Path,data["pins"]))
    assert all(entry["points"]==n["proof"] for entry,n in zip(data["rows"],notes,strict=True))
    data["pins"]=job.pins(all_files)
    # Report independent work for every game including resumed games once.
    data["cpu"]=sum(x["cpu"] for x in notes)+before-start
    if out.exists():
        data["cpu"]=json.loads(out.read_bytes())["cpu"]
    dump(out,data)
    joined={k:np.concatenate([x[k] for x in columns]) for k in columns[0]}
    if not cuts.exists():
        tmp=cuts.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**joined)
        tmp.replace(cuts)
    with np.load(cuts,allow_pickle=False) as d:
        for k,v in joined.items():
            np.testing.assert_array_equal(v,d[k])
    dump(cuts.with_suffix(".json"),dict(saved=len(joined["index"]),pins=job.pins(inputs|{out,cuts})))
    rows=[dict(i=i,points=x["coverage"]) for i,x in enumerate(notes)]
    dump(app.ROOT/f"clearance-{panel}.json",dict(rows=rows,pins=job.pins(inputs|{out,cuts})))


if __name__=="__main__":
    sys.setrecursionlimit(7600)
    verify(sys.argv[1])
