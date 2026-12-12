from pathlib import Path
import numpy as np

from scripts.experimental import tt792_width_transfer as D, tt793_matched_lessons as J
from scripts.experimental import tt794_protected_cues as H, tt795_rescue_transfer as G
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_combined_results_keep_all_compact_games_and_original_clock():
    p = _read(D.PLAN)
    s = _read(D.ROOT/'summary.json')
    assert s['protocol']==_hash(D.PLAN) and s['combined'] and not s['extend']
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    original = _read(D.F.ROOT/'summary.json')['results']['carry']
    with D.context():
        for role in D.NAMES:
            result = s['results'][role]
            assert result['baseline']['all']['scores']==original['scores']
            state = p['starts'][role]
            for i,h in enumerate(result['files']):
                assert h==_hash(D.M.path(role,i))
                z,g = D.M.resolve(role,i)
                assert state==z['start'] and z['returns']==g['returns']
                state = z['end']
    a = s['results']['combined']
    assert a['all']['median']==22.5 and a['all']['total']==878 and a['net']==3
    assert a['compact']['scores']==original['split']['compact']['scores']


def test_teacher_pairs_are_disjoint_and_include_earlier_successes():
    s = _read(J.ROOT/'summary.json')
    assert s['protocol']==_hash(J.PLAN) and s['advance']
    cases = []
    for i,h in enumerate(s['files']):
        f = J.ROOT/f'lesson-{i:02}.json.gz'
        assert _hash(f)==h
        v = _read(f)
        assert v['replay']['legal'] and v['case']['paid']==bool(i%2)
        cases.append(v['case'])
    assert len({v['arrival'] for v in cases})==18
    for a,b in zip(cases[::2],cases[1::2]):
        assert a['parent']==b['parent']
        assert (a['point'],a['leg'])>(b['point'],b['leg'])


def test_hull_gate_protects_wins_and_saturates_at_rescue():
    wins = np.array([[0.,0.],[0.,1.],[1.,0.]])
    rescue = np.array([1.,1.])
    axis,b,gap = H.margin(wins,rescue)
    model = axis[None],np.array([b]),np.array([gap]),rescue[None]
    assert all(H.choose(x,*model) is None for x in wins)
    assert H.choose(np.array([.5,.5]),*model) is None
    assert np.isclose(H.choose(np.array([.75,.75]),*model)[1],.5)
    assert H.choose(2*rescue,*model)==(0,1.)
    assert H.margin(wins,np.array([.25,.25])) is None


def test_historical_protection_is_not_future_protection():
    s = _read(G.ROOT/'summary.json')
    p = _read(G.PLAN)
    assert all(str(v)!=k for k,v in p['shuffle'].items())
    assert s['protocol']==_hash(G.PLAN) and not s['advance']
    assert s['all']['n']==201 and s['all']['loss'][1]==11
    assert s['all']['wins']==[180,179,169]
