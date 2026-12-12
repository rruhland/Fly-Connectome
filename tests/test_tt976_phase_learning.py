from pathlib import Path

import numpy as np

from scripts.experimental import so101_phase as R
from scripts.experimental import tt977_all_arrivals as A
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_phase_credit_is_delayed_local_and_restorable():
    x = R.query(np.array([6.,.1,1.,0.,-4.,1.]),np.zeros(15))
    s = R.record(x,np.arange(1,6))
    bank = R.Library(R.decode(R.encode([s]*8,True)))
    mem = R.PhaseMemory(bank)
    u = np.array([.79,.6,.3,-.7,-.2,.1])
    fb = np.zeros(5)
    assert mem.command(x,fb,u) is u
    mem.learn([],False)
    assert not mem.log
    mem.learn([R.record(x+5,np.zeros(5))],False)
    assert mem.command(x,fb,u) is u
    mem.learn([R.record(x,np.zeros(5))],False)
    out = mem.command(x,fb,u)
    assert np.all(out[:5]>u[:5]) and np.max(out[:5])<=.8 and out[5]==u[5]
    assert mem.command(None,fb,u) is u
    np.testing.assert_allclose(R.PhaseMemory(bank,mem.log).command(x,fb,u),out)
    assert R.query([0]*6,np.zeros(15)) is None


def test_games_and_all_arrivals():
    T = A.T
    b = _read(T.ROOT/'bank.json')
    assert b['digest']==_hash(T.BANK) and b['protocol']==_hash(T.PLAN)
    with np.load(T.BANK) as f:
        rows = f['rows']
        assert rows.shape==(sum(b['counts']),R.DIM+6)
        assert rows[:,-1].sum()==51220==b['wins']
    s = _read(T.ROOT/'phase.json')
    assert s['stats']['total']==70 and s['stats']['median']==5.5
    p = _read(T.PLAN)
    state = p['start']
    for i,h in zip(p['indices'],s['files'],strict=True):
        f = T.ROOT/f'phase-{i:02}.json.gz'
        g = _read(f)
        assert _hash(f)==h and g['start']==state and g['complete']
        log = list(state['phase'])
        for pt in g['points']:
            for c in pt['credit']:
                e = c['eligibility']
                if e and e.get('samples'):
                    log.append(R.encode(e['samples'],c['legal']))
        assert log==g['end']['phase']
        state = g['end']
    audit = _read(A.ROOT/'summary.json')
    assert audit['protocol']==_hash(A.PLAN)
    assert all(_hash(Path(f))==h for f,h in _read(A.PLAN)['pins'].items())
    rows = []
    for i,h in enumerate(audit['files']):
        assert _hash(A.path(i))==h
        rows.extend(_read(A.path(i))['rows'])
    assert len(rows)==65 and sum(r['old'] for r in rows)==53
    assert sum(not r['old'] and r['replay']['legal'] for r in rows)==3
    assert sum(r['old'] and not r['replay']['legal'] for r in rows)==2
