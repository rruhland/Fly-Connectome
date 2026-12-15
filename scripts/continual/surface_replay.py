"""CL263. Native alternatives on the same first earned prefixes and scored actions."""
from pathlib import Path
from copy import deepcopy
from time import process_time
import os
import sys
from unittest.mock import patch
import numpy as np
from . import surface_repeat as session
from .surface_repeat import comparison as job,ROOT,MODES,test,motor,digest,_read,_write,LEVELS
from .surface_controls import native

EXTRA = ('restart','freeze')


def cases(files):
    states = {}
    for i in range(4):
        meta = test.ROOT/f'cuts-{i}.json'
        assert all(digest(f)==h for f,h in _read(meta)['pins'].items())
        data = meta.with_suffix('.npz')
        files.update([data,meta])
        with np.load(data) as f:
            d = dict(f)
        for k,idx in enumerate(d['index']):
            states[tuple(idx)] = {name:x[k] for name,x in d.items()}
    assert len(states)==29
    return states


def decisions(player,arm,files,modes=MODES):
    carry = job.Histories()
    for mode in modes:
        src = ROOT/f'{mode}.json'
        files.add(src)
        d = _read(src)
        assert all(digest(f)==h for f,h in d['pins'].items())
        restart,freeze = job.Histories(),deepcopy(carry)
        for (key,p),r in zip(session.games(files),d['rows'],strict=True):
            assert p['card']['id']==r['launch']
            tick,h = session.cap.index(p,1)
            assert tick==r['cue'] and h['x']==r['h']['x']
            np.testing.assert_allclose(np.r_[h['q'],h['ref']],np.r_[r['h']['q'],r['h']['ref']],rtol=0.,atol=1.e-10)
            h = r['h']
            alt,label = job.verify(player,arm,carry,r)
            if mode=='regular':
                alt['restart'] = restart.propose(player,arm,h)['online']
                alt['freeze'] = freeze.propose(player,arm,h)['online']
                restart.update(player,h,label,r['won'])
            u = np.stack([v[0] for v in alt.values()])
            unique,inv = np.unique(u,axis=0,return_inverse=True)
            err = np.stack([v[2] for v in alt.values()])-label[1] if label is not None else None
            record = dict(launch=r['launch'],active=[bool(v[3]) for v in alt.values()],choice=inv.ravel().tolist(),
                          source=[int(v[1]) for v in alt.values()],error=None if err is None else err.tolist())
            yield mode,key,p,r,record,unique


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as bodymap
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,bodymap.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (test,session,session.session,job,job.policy,native,native.source,
                 motor,motor.prior,motor.cam,motor.path,native.trial,native.trial.stand,t,t.A,long,
                 native.advance,native.advance.a,bodymap))
    cuts = cases(files)
    setup = t.L.setup
    core = sorted(os.sched_getaffinity(0))[1]
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = native.trial.stand.setup(t)
    groups = {mode:[] for mode in MODES}
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for mode,key,p,r,row,u in decisions(motor.Motor(False),bodymap.Arm(),files):
            s = cuts[key]
            np.testing.assert_allclose(np.r_[s['q'],s['ref']],np.r_[r['h']['q'],r['h']['ref']],atol=1.e-10,rtol=0.)
            with native.source.surface(a,sim,LEVELS[mode]):
                out = native.branch(t,long,a,sim,body,s,14,u)
            y = out['award'][row['choice']]
            hit = out['approach'][row['choice'],18]==1
            assert hit[0]==r['hit'] and y[0,0]==r['won'],(mode,key,hit[0],r['hit'],y[0,0],r['won'])
            if mode=='regular':
                assert y[1,0]==p['credit'][1]['legal']
            row.update(award=y.tolist(),hit=hit.tolist(),branches=len(u)+2*int(out['award'][:,0].sum()))
            groups[mode].append(row)
    a.close()
    stock.close()
    assert all(len(v)==12 for v in groups.values())
    _write(ROOT/'paired.json',dict(roles=job.ROLES,regular_extra=EXTRA,groups=groups,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
