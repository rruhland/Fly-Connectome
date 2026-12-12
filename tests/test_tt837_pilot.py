from pathlib import Path

from scripts.experimental import tt837_flight_envelope as E, tt844_stroke_discovery as S, tt845_ready_state as R
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_pilot_and_two_witnesses():
    s = _read(E.ROOT/'pilot.json')
    assert s['protocol']==_hash(E.PLAN)
    assert not s['advance'] and s['net']==4 and len(s['changes'])==28
    assert E.stats(s['new']['scores'])==s['new']
    assert s['new']['median']==16 and s['counts']['answers']==1897
    for n,runs in enumerate(([305],[39,156])):
        w = _read(E.ROOT/f'witness-{n}-00.json.gz')
        assert all(_hash(Path(k))==h for k,h in w['pins'].items())
        assert w['stretches']==runs and w['returns']==sum(runs)==s['new']['scores'][12*n]
        assert w['historical'] and w['replies']==sum(runs)-n
        assert w['nearest']>.011 and w['terminal']>0.
        assert w['end']==[w['start'][0]+1,w['start'][1]+sum(runs)]
        assert all(p['clearance']['clear'] and not p['clearance']['penetration_samples'] for p in w['points'])


def test_opening_search_uses_actual_award():
    s = _read(S.E.ROOT/'summary.json')
    assert s['transfer']=={'1':[3]} and not s['shared']
    for r in s['rows']:
        f = S.E.path(r['i'])
        assert _hash(f)==r['digest']
        for key,z in _read(f)['results'].items():
            assert [v['idx'] for v in z['runs'] if v['legal']]==r['arms'][key]['legal']
    t = _read(S.ROOT/'summary.json')
    assert not t['advance'] and t['scores']==[0,0]
    for f,h in t['files'].items():
        assert _hash(S.ROOT/f)==h
        rows = _read(S.ROOT/f)['rows']
        assert len(rows)==8 and all(not z['replay']['legal'] for z in rows)


def test_ready_goal_excludes_same_game():
    s = _read(R.ROOT/'summary.json')
    assert s['protocol']==_hash(R.PLAN)
    assert s['stats']==R.stats(s['rows']) and not s['advance']
    paid = {tuple(r['idx']) for r in s['rows'] if r['paid']}
    for r in s['rows']:
        assert len(r['neighbors'])==5
        assert all(i[:2]!=r['idx'][:2] and tuple(i) in paid for i in r['neighbors'])
