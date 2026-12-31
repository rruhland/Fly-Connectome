"""CL1986. Independently witness games and keep diagnostics outside the actor."""
from pathlib import Path
from unittest.mock import patch
import json
import sys

import numpy as np

from . import rival_games_witness as witness
from .rival_random import ROOT, path, read, DECK, earlier, pins, ROLES


def windows(g):
    """Translate global public ticks to the correct serve, including replacement serves."""
    offset = 0
    by = {t["t"]:t for t in g["trials"]}
    assert len(by)==len(g["trials"])
    for k,p in enumerate(g["points"]):
        assert k==p["point_index"]
        end = offset + len(p["obs"])
        requests = [m for m in g["requests"] if offset<=m["tick"]<end]
        assert len(requests)==p["offers"]
        for j,m in enumerate(requests):
            t = m["tick"]
            ticks = [t]
            trial = None
            if j:
                start = requests[j-1]["recovery"]
                assert offset<start+4<start+8<t
                ticks = [start+4,start+8,t]
                trial = by[start+8]
            yield p,k,j,m,offset,trial,ticks
        offset = end


def archive(paths,deck,output,cuts):
    """Read-only snapshot tap. The witness still controls and audits every exchange."""
    from scripts.experimental import tt1432_long_cut as long
    repeat = witness.repeat
    i = 0
    rows = []
    assert not cuts.exists() and not cuts.with_suffix(".json").exists() and not output.exists()

    def save(w,a,g,capture):
        nonlocal i
        motor = long.P.T.motor("prior")
        lookup = {tick:(p, (i,k,j,tick-offset)) for p,k,j,m,offset,trial,ticks in windows(g)
                  for tick in ticks}
        assert len(lookup)==sum(len(r[-1]) for r in windows(g))
        orig = a.exchange
        t = 0
        last = None

        def tap(*args,**kwargs):
            nonlocal t,last
            if t in lookup:
                p,index = lookup.pop(t)
                assert last is not None and index[-1]>0
                q = a.joints.copy()
                ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                params = (np.zeros_like(motor.actor.gain), q, last, ref, motor.limits[0])
                cut = long.P.cache._Cut.capture(a,params)
                obs = p["obs"][index[-1]]
                np.testing.assert_array_equal(q[:5],obs[2])
                np.testing.assert_allclose(ref[:5],obs[3],atol=1.e-10,rtol=0.)
                latch = long.P.V.table_contact(p["events"],index[-1])
                rows.append(dict(index=index,state=cut.state,received=cut.received,
                                 q=q,prev=last,ref=ref,latch=latch))
            last = a.joints.copy()
            t += 1
            return orig(*args,**kwargs)

        with patch.object(a,"exchange",tap):
            result = repeat(w,a,g,capture)
        assert not lookup and t==sum(len(p["obs"]) for p in g["points"])
        i += 1
        return result

    with patch.object(witness,"repeat",save):
        witness.verify(paths,deck,output)
    assert i==len(paths)
    np.savez_compressed(cuts,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files = {output,cuts,Path(__file__),*[Path(m.__file__) for m in (long,long.P.cache,long.P.V,long.P.T)]}
    with cuts.with_suffix(".json").open("x") as f:
        json.dump(dict(saved=len(rows),pins=pins(files)),f)
        f.write("\n")


def examples(paths,output,cuts,files):
    """Return offsets +4, +8, cue and context for analysis after verification."""
    for source in (cuts.with_suffix(".json"),output):
        record = json.loads(source.read_bytes())
        assert all(earlier.digest(k)==v for k,v in record["pins"].items())
        files.update((source,*map(Path,record["pins"])))
    with np.load(cuts,allow_pickle=False) as z:
        bank = {tuple(r["index"]):r for r in
                [dict(zip(z.files,x,strict=True)) for x in zip(*[z[k] for k in z.files],strict=True)]}
    for i,f in enumerate(paths):
        g = read(f)["game"]
        for p,k,j,m,offset,trial,ticks in windows(g):
            t = m["tick"]-offset
            *prep,s = [bank.pop((i,k,j,a-offset)) for a in ticks]
            _,x,q,ref = p["obs"][t]
            meta = dict(i=i,j=j,p=k,offset=offset,r=m,trial=trial,start=ticks[-2]-offset if j else None)
            yield (*prep,s) if prep else (None,None,s),p,t,meta,dict(x=x,q=q,ref=ref)
    assert not bank


def inputs(role):
    if role not in ROLES:
        raise ValueError(role)
    return [path(role,i) for i in range(24)],ROOT/f"{role}.json",ROOT/f"cuts-{role}.npz"


def cases(role,files):
    yield from examples(*inputs(role),files)


if __name__=="__main__":
    sys.setrecursionlimit(7500)
    ps,out,cuts = inputs(sys.argv[1])
    archive(ps,DECK,out,cuts)
