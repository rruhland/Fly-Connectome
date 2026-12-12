from pathlib import Path
from scripts.experimental import tt889_transfer_games as H
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_pilot_assignment_and_scores():
    p = _read(H.PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    s = _read(H.ROOT/'pilot.json')
    assert s['protocol'] == _hash(H.PLAN)
    assert [r['i'] for r in s['rows']] == H.INDICES
    assert sum(r['new'] == 30 for r in s['rows']) == s['reached'] == 7
    assert sum(r['prior'] == 30 for r in s['rows']) == 5
    assert (s['total'], s['prior'], s['replies'], s['due']) == (241,219,234,234)
    assert s['advance']


def test_every_capped_point():
    p = _read(H.PLAN)
    s = _read(H.ROOT/'summary.json')
    assert s['protocol'] == _hash(H.PLAN)
    assert sorted(r['i'] for r in s['rows']) == list(range(24))
    decks = _read(H.R.X.PLAN)['decks']
    old = _read(H.R.ROOT/'summary.json')['scores']
    for b,r in enumerate(s['rows']):
        i = r['i']
        if b%3 == 0:
            state = p['start']
        assert _hash(H.path(i)) == r['file']
        g = _read(H.path(i))
        assert g['protocol'] == s['protocol'] and g['start'] == state
        assert r['prior'] == min(old[i],30)
        count = replies = 0
        for j,pt in enumerate(g['points']):
            assert (pt['card'],pt['shot']) == H.S.match.serve(decks[i//12],i%12,j)
            assert pt['start'] == state and pt['opening_count'] == count
            tally = H.S.match.PointCounter(count)
            tally.observe(pt['events'])
            state = pt['end']
            count = tally.count
            assert pt['closing_count'] == count
            assert pt['reason'] == ('reached' if count == 30 else tally.finish()['reason'])
            replies += sum(q['powered'] for q in H.E.M.P.rally_outcomes(pt['events']))
        assert pt['reason'] in ('reached','arm_fault')
        assert count == r['new'] == g['returns'] and replies == r['replies']
        assert state == g['end']
    assert sum(r['new'] == 30 for r in s['rows']) == s['reached']
    assert sum(r['new'] for r in s['rows']) == s['total']
    assert sum(r['replies'] for r in s['rows']) == s['replies']
    assert s['total']-s['reached'] == s['due']
    assert s['advance'] == (s['reached']>=14 and s['total']>s['prior'] and
                             s['replies']>=.99*s['due'] and not s['lost'])
