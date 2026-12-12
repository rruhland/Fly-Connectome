"""Verify each dropout anticipation and subsequent scored swing."""
from pathlib import Path
import numpy as np
from unittest.mock import patch
from . import tt1425_visual_ready as L, tt1397_block_witness as W
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1426_ready_audit')


def audit(g):
    visits = []
    for j,pt in enumerate(g['points']):
        for k,w in enumerate(pt['windows']):
            r = w.get('anticipate')
            if not r:
                continue
            assert L.cue(r['last'],r['now'])
            t = r['start']
            assert [t-1,r['last']] in w['outgoing']
            n = len(r['prior'])
            assert 1<=n<=3
            u = np.array(r['prior'])
            u[:,0],u[:,3] = .8,-.8
            np.testing.assert_array_equal(u,pt['actions'][t:t+n])
            available = k+1<len(pt['windows'])
            delta = pt['windows'][k+1]['t']-t if available else None
            if delta and delta<=14:
                assert pt['windows'][k+1]['pre'][-delta]['x'] is None
            visits.append(dict(i=g['index'],j=j,k=k,t=t,delay=delta,y=r['last'][1],
                          paid=pt['credit'][k+1]['legal'] if available else None))
    return visits


def run():
    ROOT.mkdir(exist_ok=True)
    with patch.multiple(W,ROOT=ROOT,ROLES={'fixed':L}):
        W.witness('fixed')
        rows = []
        for i,g,f in W.roster('fixed'):
            base = L.F.ROOT/f'fixed-{i:02}.json.gz'
            a = _read(base)
            visits = audit(g)
            if not visits:
                assert [p['events'] for p in a['points']]==[p['events'] for p in g['points']]
            else:
                j,t = (visits[0][k] for k in ('j','t'))
                p,q = a['points'][j],g['points'][j]
                assert p['actions'][:t]==q['actions'][:t]
                assert p['actions'][t]!=q['actions'][t]
            rows.append(dict(i=i,prior=_hash(base),fixed=_hash(f),visits=visits,
                             scores=[a['returns'],g['returns']]))
    _write(ROOT/'summary.json',dict(protocol=_hash(L.PLAN),rows=rows,replay=_hash(ROOT/'fixed.json'),
                                     checker=_hash(Path(__file__))))
    print([(r['i'],r['scores']) for r in rows])


if __name__=='__main__':
    run()
