"""CL1559. Matched local removal of the late edit and substitution of the earlier gain."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import crossing_cause as study, crossing_transfer as transfer
from .crossing_cause import ROOT
from .crossing_transfer import edit, baseline, archive, split, local_drive


def verify(p,r,j,u,q,n):
    tick = r['tick']
    n = min(n,len(p['actions'])-tick,r.get('recovery',tick+n)-tick)
    assert n>4
    np.testing.assert_allclose(u[:n],np.array(p['actions'][tick:tick+n])[:,:5],
                               atol=1.e-11,rtol=0.)
    np.testing.assert_allclose(q[:n],np.array([v[2] for v in p['obs'][tick:tick+n]]),
                               atol=1.e-10,rtol=0.)
    return n


def compare(t,job,env,cut,settings,key,tapes,dz,actual):
    actors = [edit.Actor(settings,key[:6],tape,s) for tape in tapes for s in (0.,1.)]
    source = t.A.shifted(env[2],cut,dz) if dz else cut
    out,u,q,n = job.fork.evaluate(*env,source,actors)
    assert np.all(q[:,:5]==q[:1,:5]) and np.all(u[:,:4]==u[:1,:4])
    k = actors[0].start
    for j in range(0,len(actors),2):
        assert np.all(u[j,:k]==u[j+1,:k]) and np.all(q[j,:k+1]==q[j+1,:k+1])
    hits = (out['approach'][:,18]==1).tolist()
    verified = []
    if not dz:
        side = job.engine.half_table.outcome(out['legal'],out['landing'])
        for i,p,r,j in actual:
            job.engine.check(p,j,dict(side=int(side[i]),hit=hits[i]))
            verified.append(verify(p,r,j,u[i],q[i],n[i]))
    return dict(dz=dz,steps=n,hit=hits,legal=out['legal'].astype(bool).tolist(),checked=verified,
                rates=u.tolist(),q=q.tolist(),cuts=[a.cut for a in actors[::2]])


def run():
    start = baseline.cpu()
    sys.setrecursionlimit(6500)
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    from . import braking_credit as job
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    inputs = archive.read(transfer.ROOT/'trials.json.gz')
    assert all(archive.digest(k)==v for k,v in inputs['pins'].items())
    practice,_,limits,pose,shift,_,sources = split.reverse_split()
    response,_,_ = local_drive.acquire(practice,limits)
    settings = response,pose,shift,limits
    files = {ROOT/'PROTOCOL.md',Path(__file__),transfer.ROOT/'trials.json.gz',
             Path(transfer.__file__),*sources,*map(Path,inputs['pins'])}
    left,right = study.load(files)
    cues = [study.first_decision(a,b) for a,b in zip(left,right,strict=True)]
    train = job.worker.training(files)
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for s,p,tick,j,r,h in study.cases(files):
                assert not s['received'] and not s['latch']
                i = int(s['index'][0])
                key = np.r_[r['choice']['f'],r['choice']['key']]
                k = edit.model.start(key)
                assert k>4 and k+16<=46
                origin = cues[i] is not None and cues[i][0]==j
                gains = [r['revision']['gain']]
                actual = [(1,p,r,j)]
                if origin:
                    earlier = left[i]['requests'][j]
                    gains.append(earlier['revision']['gain'])
                    actual.append((2,left[i]['points'][0],earlier,j))
                packets = [v[1] for v in p['obs'][tick:tick+5]]
                tapes = [transfer.from_prefix(job.cuts,train,key,r['revision']['length'],gain,packets)
                         for gain in gains]
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                trials = [compare(t,job,(long,sim,arena),cut,settings,key,tapes,dz,actual)
                          for dz in (0.,-.001,.001)]
                rows.append(dict(game=i,id=p['card']['id'],leg=j,gains=gains,first=origin,
                                 relative=cues[i][1] if origin else None,key=key.tolist(),trials=trials))
                if origin:
                    print(i,j,[v['legal'] for v in trials],flush=True)
    finally:
        arena.close()
        stock.close()
    assert len(rows)==31 and sum(r['first'] for r in rows)==7
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(rows=rows,pins=pins,cpu=baseline.cpu()-start)
    raw = json.dumps(result,separators=(',',':'),allow_nan=False).encode()
    with (ROOT/'trials.json.gz').open('xb') as f:
        f.write(gzip.compress(raw,mtime=0))


if __name__=='__main__':
    run()
