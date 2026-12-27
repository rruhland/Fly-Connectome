"""CL1773. One-pass recall of the last available public optical ratio."""
import json
from pathlib import Path

import numpy as np

from . import rebound_memory as study
from .rebound_memory import ROOT, common, base

ROLES = ('prior','late','recall','opposite','short','long','oracle')


def programs(e,x,b,bank,memory,now):
    offered = study.apply(x,b,bank)
    choose = [0,0,0 if memory is None else 1+memory,0 if memory is None else 2-memory,
              1,2,0 if now is None else 1+now]
    a = offered[choose]
    if now is not None:
        j = e['cut']-e['r']['start']
        a[1:,j:] = offered[1+now,j:]
    return a


def measure(sample,bank,memory,play,sim):
    e,state,x,b,old,now = sample
    p, = e['p']
    a = programs(e,x,b,bank,memory,now)
    u,q = play(p,e,a,np.repeat(state[None],len(a),axis=0))
    common.validate(e,u)
    np.testing.assert_array_equal(u[0,:,1:4],old['active']['pitch'][0])
    np.testing.assert_array_equal(u[0,:e['cut']],u[1,:e['cut']])
    if memory is None:
        assert np.array_equal(u[1],u[2]) and np.array_equal(u[1],u[3])
    if now is not None:
        assert np.array_equal(u[4+now],u[6])
    n,h = common.grade(sim,e,u)
    if len(x):
        turns,issued,tail = base.motion.motion(e,q,u)[1:]
    else:
        turns,issued,tail = [np.zeros(len(u))]*3
    f = e['r']
    return dict(seed=f['seed'],offer=f['offer'],group=f['group'],panel=old['panel'],
                past=memory,now=now,cut=e['cut'],pitch=u[:,:,1:4].astype(int),
                hits=n[6],high=h[6],floor=n.min(0),strong=h.min(0),phases=n,high_phases=h,
                turns=turns,issued=issued,tail=tail)


def totals(rows):
    if not rows:
        return dict(n=0)
    n = np.stack([r['hits'] for r in rows])
    d = n-n[:,:1]
    return dict(n=len(rows),lost=((n==0)&(n[:,:1]>0)).sum(0),pairs=(n>=2).sum(0),
                triples=(n>=3).sum(0),opening=(n>=1).sum(0),gains=d.clip(min=0).sum(0),
                losses=(-d).clip(min=0).sum(0),peak=np.max([r['tail'] for r in rows],0),
                **{k:np.sum([r[k] for r in rows],0)
                   for k in ('hits','high','floor','strong','turns','issued')})


def main():
    path = ROOT/'fit.json'
    files = [*study.inputs(),path,Path(__file__)]
    d = json.loads(path.read_bytes())
    assert base.src.pins(list(map(Path,d['pins']))) == d['pins']
    bank = np.stack([np.zeros(study.SHAPE)]+[m['w'] for m in d['models']])
    rows = []
    with base.fit.runtime() as (play,sim):
        memory = key = None
        for sample in study.cases(files,False):
            f,old = sample[0]['r'],sample[4]
            group = (old['panel'],f['group'])
            if not f['offer']:
                memory = None
                key = group
            assert key==group
            r = measure(sample,bank,memory,play,sim)
            rows.append(r)
            if r['now'] is not None:
                memory = r['now']
    pairs = [r for r in rows if None not in (r['past'],r['now'])]
    stats = {k:totals(g) for k,g in [('all',rows),('first',[r for r in rows if not r['offer']]),
            ('repeat',[r for r in pairs if r['past']==r['now']]),
            ('switch',[r for r in pairs if r['past']!=r['now']]),
            ('short',[r for r in rows if r['now']==0]),('long',[r for r in rows if r['now']==1])]}
    common.write(ROOT,dict(rows=rows,stats=stats,actors=ROLES),files)


if __name__=='__main__':
    main()
