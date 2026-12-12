import numpy as np

from scripts.experimental import tt1841_drift_audit as A
from scripts.experimental import tt1843_latest_audit as B
from scripts.experimental.tt4_transfer_trial import _read

L,X = A.L,B.X


def test_fresh_matched_commands_and_first_apex():
    out = A.analyze()
    assert out==_read(L.ROOT/'summary.json')
    fresh = [r for r in out['rows'] if not r['prior_release']]
    assert len(fresh)==4
    assert {r['seed'] for r in fresh}.isdisjoint(L.ARCHIVE)
    assert {r['seed'] for r in fresh}.isdisjoint(_read(L.P.PLAN)['seeds'])
    for row in out['rows']:
        assert row['first_award_step']<=row['first_different_action_index']
        assert row['drift']['rise_mm'][0]==row['span_free']['rise_mm'][0]
        for a in ('drift','span_free'):
            assert row[a]['count']==row[a]['score']
            assert row[a]['censored']==(row[a]['ticks']==L.CAP)
        prev = 0.
        for event in row['drift']['updates']:
            prev = float(np.clip(.9*prev-.16*event['error']/(8*L.P.S.W.RISE),-.022,.022))
            assert prev==event['correction']


def test_correction_is_lost_on_reset():
    seed = next(iter(L.ARCHIVE))
    z = _read(L.ROOT/f'{seed}-drift.json.gz')
    player = L.Drift(np.array(z['limits']),L.P.S.W.CENTER,L.P.S.W.RISE)
    player.e = z['state']['bounce']['e']
    for packet in z['history']:
        player.step(*(np.array(x) if x is not None else None for x in packet))
    assert player.updates and player.correction!=0.
    player.reset()
    assert player.updates==[] and player.correction==0.
    assert player.state()==z['state']['bounce']


def test_latest_flight_ablation():
    out = B.analyze()
    assert out==_read(X.ROOT/'summary.json')
    for row in out['rows']:
        for event in row['latest']['updates']:
            assert event['correction']==np.clip(-.16*event['error']/(8*L.P.S.W.RISE),-.022,.022)
