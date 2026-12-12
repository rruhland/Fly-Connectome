import sys
_previous_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(4000,_previous_limit))
from pathlib import Path
import numpy as np
from scripts.experimental import tt1740_refresh as R
from scripts.experimental import tt1741_servo_practice as S, tt1742_refresh_audit as A
from scripts.experimental import tt1743_reward_patterns as W, tt1744_first_impulse as E
from scripts.experimental.tt4_transfer_trial import _hash,_read
sys.setrecursionlimit(_previous_limit)


def checked(mod):
    s = _read(mod.ROOT/'summary.json')
    assert s['protocol']==_hash(mod.PLAN)
    assert all(_hash(Path(f))==h for f,h in _read(mod.PLAN)['pins'].items())
    if 'data' in s:
        assert _hash(mod.DATA)==s['data']
    return s


def test_original_and_intervention():
    s = checked(R)
    assert len(s['rows'])==8 and s['passed']
    assert all(R.passed(r) and r['optics']==0 for r in s['rows'])
    v, = [r for r in s['rows'] if r['live']!=r['tape']]
    assert v['launch']==7346 and v['live'] and v['servo']
    t = _read(A.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in t['pins'].items())
    assert len(t['rows'])==85
    assert {r['prefix'] for r in t['rows'] if r['checks']}=={r['prefix'] for r in s['rows']}
    errors = [c for r in t['rows'] for c in r['checks']]
    assert sum(c['n'] for c in errors)==138
    assert max(c['error'] for c in errors)<1.e-7
    assert sum(r['short'] for r in t['rows'])==4 and sum(r['early'] for r in t['rows'])==3


def test_servo_paired_reconstruction():
    s = checked(S)
    with np.load(S.DATA) as d:
        assert d['legal'].shape==(85,18)
        assert np.array_equal(d['legal'][:,0],d['old'][:,0])
        for k,v in S.report(d['old'],d['servo'],d['legal']).items():
            assert v==s[k]
    assert s['support'] and not s['passed']
    assert s['original']['saved'][4]==7 and s['refreshed']['saved'][4]==2
    t = _read(A.ROOT/'summary.json')
    assert [r['prefix'] for r in s['rows']]==[r['prefix'] for r in t['rows']]


def test_only_chosen_feedback_affects_decisions():
    s = checked(W)
    rows = checked(S)['rows']
    with np.load(S.DATA) as d:
        y = d['legal']
    expected = W.report(rows,y)
    for k,v in expected.items():
        assert v==s[k]
    choices = [v['picks'][1] for v in s['full']['rows']]
    # Invert every held label except the online learner's own chosen awards.
    alt = y.copy()
    alt[46:] = ~alt[46:]
    ix = np.arange(46,len(y))
    alt[ix,choices] = y[ix,choices]
    assert choices==[r['picks'][1] for r in W.compare(rows,alt)['rows']]
    assert not s['passed']


def test_identical_joint_changes_at_two_times():
    s = checked(E)
    refs = _read(S.ROOT/'summary.json')['rows']
    with np.load(S.DATA) as prev,np.load(E.DATA) as d:
        index = {r['prefix']:y for r,y in zip(refs,prev['legal'])}
        np.testing.assert_array_equal(d['legal'][:,:2],[index[r['prefix']][[0,4]] for r in s['rows']])
        result = E.report(s['rows'],d)
        assert s['stats']==result['stats'] and not result['passed']
        assert d['legal'].shape==(60,22)
        assert s['stats']['wide']['early']['cover']==9
        assert s['stats']['wide']['late']['cover']==7
        assert d['legal'][:,[0,9,15]].sum(0).tolist()==[22,26,25]
        assert not (~d['legal'][:,[9,15]]&d['legal'][:,:1]).any()
    edit = E.edits([.3,-.8,1.,0.,-5.,.3])
    np.testing.assert_array_equal(edit[2:12,:4],edit[12:,6:10])
    np.testing.assert_array_equal(edit[9,:4,2],np.full(4,-.32))
    np.testing.assert_array_equal(edit[15,6:10,3],np.full(4,.32))
    assert not edit[12:,:6].any() and not edit[2:12,4:].any()


def test_new_games_and_continuation():
    from scripts.experimental import tt1746_impulse_audit as J
    s = _read(J.ROOT/'summary.json')
    assert s==J.report()
    assert not any(s['passed'].values())
    assert [s['summary'][k]['stats']['total'] for k in J.L.ROLES]==[25,26,29]
    assert all(t['stats']['median']==2 and t['stats']['zeros']==0 for t in s['summary'].values())
    assert all(t['answered']==t['stats']['total']-1 for t in s['summary'].values())
    for k in J.L.ROLES:
        info = _read(J.L.ROOT/k/'protocol.json')
        assert all(_hash(Path(f))==h for f,h in info['pins'].items())
        file = J.L.ROOT/k/(J.L.name(k)+'-03.json.gz')
        g = _read(file)
        assert g['returns']==2 and g['complete']
        a,b = g['points']
        assert a['closing_count']==b['opening_count']==1 and a['reason']=='opponent_miss'
        assert b['closing_count']==2 and b['reason']=='arm_fault'
