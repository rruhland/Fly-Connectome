"""CL1771. Can both releases be recovered from the first different observations?"""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import paired_departure as study, steering_room as room
from .paired_departure import ROOT, SIGNS, old, trial
from .drive_choice_score import check, common, films, archive, train, run, src

cpu = trial.base.gap.job.base.cpu
fit = train.fit
BASE = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])


def probe():
    """Write lateral offset at disk crossing and outgoing velocity to spare output."""
    source = fit.motor.source()
    for key,value in (('hits[7*count+2]=r;', '{ hits[7*count+2]=r; hits[7*count+5]=off[1]; }'),
                      ('hit[5]=-approach; hit[6]=apparent;', 'hit[5]=off[1]; hit[6]=v[1];')):
        assert source.count(key)==1
        source = source.replace(key,value)
    return source


@contextmanager
def runtime():
    with (patch.object(fit.law,'source',lambda _:probe()),run.runtime() as play,
          fit.law.runtime(fit.fork) as sim):
        yield play,sim


def example(i,r,p,mode='prior'):
    f = films.film(trial.group(i),p,r,mode,archive.sim)
    e = train.films.film.example(f,r,'recent',BASE)
    return dict(e,p=[p],setup=fit.law.calibration('constant',p[109],2.,0.))


def metrics(e,p,u,q,sim):
    common.validate(e,u)
    h = np.stack([sim(fit.timing.desynchronize(p,j),u,e['setup']) for j in (0,-6,6)])
    n,high = (np.stack([run.fit.prev.count(a,e['deadline'],mm) for a in h]) for mm in (45,50))
    if e['r']['start'] is not None:
        turns,issued,tail = common.base.motion.motion(e,q,u)[1:]
    else:
        turns,issued,tail = [np.zeros(len(u))]*3
    quiet = (turns<=turns[0]) & (issued<=issued[0]) & (tail<=tail[0]+.2)
    return dict(hits=n[0],high=high[0],floor=n.min(0),strong=high.min(0),turns=turns,
                issued=issued,tail=tail,quiet=quiet,contact=h[0,:,1:4,:],
                across=np.stack((n,high)))


def measure(i,sign,files,constants,play,sim):
    with study.pair(sign):
        r,proof,_,state = old.verify(i,'prior',files)
        p = old.mechanics(i,r,constants)
    e = example(i,r,p)
    cues = room.cues(e['frames'])
    x = room.proposals(fit.baseline(e),cues)
    u,q = play(p,e,x,np.repeat(state[None],len(x),axis=0))
    f = e['r']
    np.testing.assert_array_equal(u[0],e['tape'])
    np.testing.assert_allclose(q[0],[t['measured'][1:4] for t in r['trace'][16:]],atol=1.e-8,rtol=0)
    at = f['start'] or 0
    for j,kind in enumerate(room.KINDS):
        mask = [k for k,m in enumerate(room.MENU,1) if m[0]==kind]
        assert np.all(u[mask,:at+cues[j]]==u[0,:at+cues[j]])
    stats = metrics(e,p,u,q,sim)
    actual = sim(p,u[:1],e['setup'])[0]
    np.testing.assert_allclose(actual[actual[:,3]>0,:5],np.array(f['expected']).reshape(-1,5),
                               rtol=0,atol=1.e-7)
    for j,mm in enumerate((45,50)):
        assert check.count(r,mm)==stats['across'][j,0,0]
    if len(r['contacts'])>1:
        np.testing.assert_allclose(actual[1,6],r['contacts'][1]['outgoing'][1],rtol=0,atol=1.e-7)
    stamps = [e['frames'][k]['obs']['now'] if k<len(e['frames']) else None for k in cues]
    public = [at+k+16 if k<len(e['frames']) else None for k in cues]
    return dict(seed=r['seed'],sign=sign,proof=proof,film=f,start=at,cues=cues,
                stamps=stamps,public=public,**stats),r


def compare(i,files,constants,play,sim):
    data,a = measure(i,'minus',files,constants,play,sim)
    other,b = measure(i,'plus',files,constants,play,sim)
    assert all(a[k]==b[k] for k in ('warm','idle','prefix','level','local_body'))
    p,q = (np.array(row['film']['params']) for row in (data,other))
    np.testing.assert_array_equal(np.flatnonzero(p!=q),[len(p)-4])
    assert q[-4]==-p[-4] and p[-4]<0
    def first(key):
        return next((k for k,(x,y) in enumerate(zip(a['trace'],b['trace'],strict=True))
                    if x[key]!=y[key]),None)
    obs,cmd = first('obs'),first('issued')
    assert cmd is None or obs is not None and cmd>=obs
    return dict(index=i,obs=obs,cmd=cmd,rows=[data,other])


def summary(cases):
    rows = [r for c in cases for r in c['rows']]
    def take(key):
        return np.array([r[key] for r in rows])
    totals = {k:take(k)[:,0].sum() for k in ('hits','high','floor','strong','turns','issued')}
    base = take('hits')[:,0]
    totals.update(reach=[sum(base>=n) for n in (1,2,3,4,8)])
    scores = {}
    for j,name in enumerate(room.KINDS):
        inds = [0]+[k for k,m in enumerate(room.MENU,1) if m[0]==name]
        available = np.array([r['public'][j] is not None for r in rows])
        by = dict(available=int(available.sum()))
        for k in ('hits','high','strong'):
            for quiet in (False,True):
                wins = take(k)[:,inds]>=2
                if quiet:
                    wins &= take('quiet')[:,inds]
                wins[:,1:] &= available[:,None]
                w = wins.reshape(len(cases),2,-1)
                shared = w.all(1).any(1)
                separate = w.any(2).all(1)
                by[k+('_quiet' if quiet else '')] = dict(
                    counts=[int(w[:,:,0].all(1).sum()),int(shared.sum()),int(separate.sum())],
                    individual=[int(w[:,:,0].sum()),int(w.any(2).sum())],
                    require=np.flatnonzero(separate&~shared))
        scores[name]=by
    return dict(totals=totals,paired=scores)


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def main(a,b):
    inputs = [*study.inputs(),Path(__file__),Path(room.__file__),Path(fit.law.__file__)]
    constants = archive.sim.constants()
    cases = []
    with runtime() as (play,sim):
        for i in range(a,b):
            cases.append(compare(i,inputs,constants,play,sim))
            print(i,cpu(),flush=True)
    data = dict(cases=cases,stats=summary(cases),menu=room.MENU,pins=src.pins(inputs),
                cpu=cpu()+sum(r['proof']['cpu'] for c in cases for r in c['rows']))
    with (ROOT/f'check-{a}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False,default=lambda v:v.tolist()).encode(),mtime=0))


if __name__=='__main__':
    main(*map(int,sys.argv[1:]))
