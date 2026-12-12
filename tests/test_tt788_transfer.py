from pathlib import Path

from scripts.experimental import tt788_audit as A, tt789_extended_reach as E
from scripts.experimental import tt790_memory_audit as H, tt791_revisit as V
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_component_transfer_uses_both_preexisting_clocks():
    m = A.M
    s = _read(m.ROOT/'summary.json')
    p = _read(m.PLAN)
    assert s['protocol']==_hash(m.PLAN) and s['audit']==_hash(Path(A.__file__))
    assert s['promote'] and s['net']==5 and s['lateral']['median']==13.5
    for name in m.ROSTERS:
        result = s['results'][name]
        state = p['starts'][name]
        for i,h in enumerate(result['files']):
            f = m.path(name,i)
            z = _read(f)
            assert _hash(f)==h and z['start']==state and z['complete']
            state = z['end']
        assert state['n']==result['end']
        assert result['compact']['scores']==result['baseline']['compact']['scores']


def test_extended_reach_spoils_an_opening_but_brake_spares_all_controls():
    r = _read(E.ROOT/'summary.json')
    assert r['protocol']==_hash(E.PLAN)
    assert all(_hash(E.ROOT/f)==h for f,h in r['files'].items())
    a,b = (r['stats'][k] for k in ('reach','brake'))
    assert a['opening']['lost'][1]==1 and not a['advance']
    assert b['advance'] and b['legal']==[12,15,11] and b['lost'][1]==0


def test_improved_clock_and_frozen_motor_retention_are_distinct():
    a = _read(H.ROOT/'summary.json')
    assert a['protocol']==_hash(H.PLAN) and a['stable'] and a['faster'] and a['both']
    assert a['files']==_read(H.M.ROOT/'summary.json')['results']['carry']['files']
    assert not a['scores']['cold']['changes'] and not a['scores']['locked']['changes']
    for name in A.M.ROSTERS:
        r = _read(V.ROOT/f'{name}.json')
        assert r['protocol']==_hash(V.PLAN) and r['stable']
        assert r['earlier']['median']==r['later']['median']
        for role in ('earlier','later'):
            assert len(r[role]['sources'])==24
            assert all(_hash(Path(x['file']))==x['sha256'] for x in r[role]['sources'])
