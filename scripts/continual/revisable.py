"""CL467. Native evaluator states at every scored CL463 opportunity."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import reply_value as live,offer_capture as cuts
from .reply_value import base,digest,_read,_write

ROOT = Path('artifacts/cl467_revisable')


def points(slot,files):
    k = slot//2
    folder = live.ROOT/live.ROLES[k]
    path = folder/f'live-{k}.json.gz'
    proof = folder/f'replay-{k}.json'
    files.update((Path(__file__),path,proof,Path(live.__file__)))
    d,w = _read(path),_read(proof)
    for src in d,w:
        assert all(digest(f)==v for f,v in src['pins'].items())
    assert d['role']==live.ROLES[k]
    for i,(g,records) in enumerate(zip(d['games'],w['proofs'],strict=True)):
        if i%2!=slot%2:
            continue
        p, = g['points']
        record, = records
        assert g['complete'] and record['count']['closing']==g['returns']
        save = {r['tick']:(j,r) for j,r in enumerate(g['requests'])}
        assert len(save)==p['offers']==g['returns']+1
        yield i,p,save


def command(train,p,t,r):
    c = r['choice']
    f = np.asarray(c['f'])
    assert f[2]*60==r['clock']
    u = base.motor.recall(*train,np.r_[f,c['key']],'small')
    n = min(46,len(p['actions'])-t,r.get('recovery',t+46)-t)
    assert n>0
    np.testing.assert_array_equal(u[:n],np.array(p['actions'][t:t+n])[:,:5])
    return u


def cases(slot,files):
    with patch.multiple(cuts,ROOT=ROOT,points=points):
        yield from cuts.cases(slot,files)


def report():
    files = {Path(__file__),Path(base.motor.__file__),Path(base.fit.__file__)}
    ids,keys,values = base.fit.load(files)
    rows = []
    seconds = 0.
    for slot in range(4):
        seconds += _read(ROOT/f'cuts-{slot}.json')['cpu']
        for s,p,t,j,r,h in cases(slot,files):
            assert p['card']['id'] not in ids[:,0]
            command((keys[::16],values[::16]),p,t,r)
            rows.append(dict(slot=slot,i=int(s['index'][0]),id=p['card']['id'],j=j,t=t,
                             success=bool(p['placements']['delivered'][j]['near_landed'])))
    counts = []
    for k in (0,1):
        group = [r for r in rows if r['slot']//2==k]
        counts.append([len(group),sum(r['success'] for r in group)])
    assert counts==[[77,53],[84,60]]
    _write(ROOT/'results.json',dict(rows=rows,cpu=seconds,
           pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))
    print(counts,seconds)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    if len(sys.argv)==1:
        report()
    else:
        with patch.multiple(cuts,ROOT=ROOT,points=points):
            cuts.capture(int(sys.argv[1]))
