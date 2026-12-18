"""CL510. Recover the native prefixes of the rolling player at two times."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import live_revision as live, offer_capture as recorder, late_axis as worker
from .live_revision import digest,revise

ROOT = Path('artifacts/cl510_rolling_cuts')
LEAD = 8


def points(slot,files):
    paths = [live.ROOT/'online'/k for k in ('live-0.json.gz','replay-0.json')]
    files.update(paths+[Path(__file__),Path(live.__file__),Path(revise.__file__)])
    d,w = [worker._read(p) for p in paths]
    assert all(digest(k)==v for z in (d,w) for k,v in z['pins'].items())
    assert d['role']=='online'
    for i,(game,proof) in enumerate(zip(d['games'],w['proofs'],strict=True)):
        if i%4!=slot:
            continue
        p, = game['points']
        record, = proof
        assert game['complete'] and game['returns']==record['count']['closing']
        save = {r['tick']-lag:(j,r) for j,r in enumerate(game['requests']) for lag in (LEAD,0)}
        assert len(save)==2*p['offers']==2*(game['returns']+1) and min(save)>0
        yield i,p,dict(sorted(save.items()))


def cases(slot,files,lead=0):
    assert lead in (0,LEAD)
    with patch.multiple(recorder,points=points,ROOT=ROOT):
        for row in recorder.cases(slot,files):
            if row[2]+lead==row[4]['tick']:
                yield row


def command(train,p,t,r):
    c,change = r['choice'],r['revision']
    q = np.r_[c['f'],c['key']]
    assert r['clock']==q[2]*60 and t==r['tick']
    u = worker.base.motor.recall(*train,q,'small')
    if change['length']<=4:
        delta,weight = revise.change(p['obs'][t][1],p['obs'][t+revise.K][1])
        np.testing.assert_array_equal(delta,change['delta'])
        assert weight==change['weight']
        revised = revise.revise(train,q,u,delta,weight*change['gain'])
        assert change['changed']==bool((u!=revised).any())
        u = revised
    n = min(len(u),len(p['actions'])-t,r.get('recovery',t+46)-t)
    assert n>0
    np.testing.assert_array_equal(np.asarray(p['actions'][t:t+n])[:,:5],u[:n])
    return u


def report():
    files = {Path(__file__)}
    train = worker.training(files)
    rows = []
    cpu = 0.
    for slot in range(4):
        cpu += worker._read(ROOT/f'cuts-{slot}.json')['cpu']
        for early,now in zip(cases(slot,files,LEAD),cases(slot,files),strict=True):
            s,p,t,j,r,h = now
            assert early[2]+LEAD==t and early[3]==j and early[4]==r
            command(train,p,t,r)
            rows.append(dict(slot=slot,game=int(s['index'][0]),id=p['card']['id'],leg=j,t=t,
                won=j<p['offers']-1,changed=r['revision']['changed'],packets=r['revision']['length']))
    assert len(rows)==93 and len({r['id'] for r in rows})==24 and sum(r['won'] for r in rows)==69
    result = dict(rows=rows,cpu=cpu,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    worker._write(ROOT/'results.json',result)
    print(len(rows),sum(r['changed'] for r in rows),cpu)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    if len(sys.argv)==1:
        report()
    else:
        with patch.multiple(recorder,ROOT=ROOT,points=points):
            recorder.capture(int(sys.argv[1]))
