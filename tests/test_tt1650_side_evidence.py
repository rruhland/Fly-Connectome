from pathlib import Path
import numpy as np
from scripts.experimental import tt1653_stroke_audit as R
from scripts.experimental.tt4_transfer_trial import _hash,_read

L,C,S = R.L,R.L.C,R.L.C.S


def checked(module):
    s = _read(module.ROOT/'summary.json')
    assert s['protocol']==_hash(module.PLAN)
    assert all(_hash(Path(f))==h for f,h in _read(module.PLAN)['pins'].items())
    for k,v in module.report(s['rows']).items():
        assert s[k]==v
    return s


def test_same_wing():
    s = checked(S)
    assert not s['passed'] and not s['other_gain']
    assert s['stats']['all']['coverage']==[25,24,22,15]
    for k,launch,changes in [('1543',11157,[17,17]),('1605',4987,[17,0])]:
        r, = [r for r in s['out'][k] if r['launch']==launch and r['picks'][1]==17]
        assert [r['picks'][i] for i in (1,3)]==changes
        assert r['paid'][3] and r['paid'][1]==(k=='1543')


def test_shared_training():
    s = checked(C)
    assert s['learned']['train']['union']==19
    assert s['learned']['held']['union']==s['random']['held']['union']==9
    assert s['learned']['policy']['legal']==[28,30,26,26,27,29]
    assert not s['coverage_pass'] and not s['policy_pass']
    assert len({r['launch'] for r in s['rows'][:97]})==23
    for i,r in enumerate(s['rows']):
        assert r['fault']==int(not r['legal'][0])
        assert r['prefix']==_prefix[i]


_prefix = [r['prefix'] for r in _read(S.ROOT/'summary.json')['rows']]


def test_issued_equilibrium_matches_practice():
    prev = _read(C.ROOT/'summary.json')
    hist = _read(C.E.ROOT/'summary.json')['rows'][:82]
    with np.load(L.BANK) as bank,np.load(S.U.T.DATA) as fixture:
        limits = fixture['limits']
        np.testing.assert_array_equal(bank['y'],np.array([r['legal'] for r in prev['rows'][:97]])[:,[0,6,7,8,9]])
        for r in _read(S.B.ROOT/'summary.json')['rows']:
            pt = S.D.read(Path(r['f']))['points'][r['point']]
            ticks = pt['windows'][r['leg']]['ticks'][:7]
            sign = C.E.A.A.side(ticks[0]['x'])
            q = C.E.A.key(ticks,bank['center'])[1]
            goal = C.E.readout(hist,q,sign,bank['center'])[3]
            goals = C.H.options(goal,sign,np.array(prev['offsets'][5:]))
            reference = C.E.drive(ticks[6]['ref'],goals,limits)
            for k,u in enumerate(reference,1):
                v = L.gesture(ticks,limits,bank,k)
                np.testing.assert_array_equal(v,u)
                assert np.max(np.abs(v))<=.8


def test_live_reissues_and_memory():
    saved = _read(R.ROOT/'summary.json')
    assert R.report()==saved and not saved['passed']
    panels = saved['summary']
    assert [panels[k]['stats']['total'] for k in L.MODES]==[28,28,28,24]
    assert saved['net']['prior']==saved['net']['frozen']==0
    for k in L.MODES:
        protocol = _read(L.ROOT/k/'protocol.json')
        assert len(protocol['indices'])==12
        assert all(_hash(Path(f))==h for f,h in protocol['pins'].items())
        assert protocol['deck']==_read(L.ROOT/'online/protocol.json')['deck']
        assert panels[k]['rate']==1.
        assert panels[k]['answered']==panels[k]['stats']['total']


def test_new_opportunity_counts():
    from scripts.experimental import tt1654_rapid_options as Q
    d = _read(Q.ROOT/'options.json')
    s = _read(Q.ROOT/'summary.json')
    assert d['source']==_hash(Q.ROOT/'summary.json')
    assert not s['errors'] and s['fixture']==_hash(Q.DATA) and s['protocol']==_hash(Q.PLAN)
    assert Q.stats(d['rows'])==d['stats']
    assert len(d['rows'])==28
    assert len(s['rows'])==28
    assert not set(_prefix)&{r['prefix'] for r in d['rows']}
    for a,b in zip(d['rows'],s['rows'],strict=True):
        assert a['prefix']==b['prefix'] and a['legal'][0]==a['bounce']['paid']==b['paid']


def test_missed_choice_classification():
    from scripts.experimental import tt1655_missed_choices as T
    result = T.report()
    assert result==_read(T.ROOT/'summary.json')
    assert result['counts']==dict(prior_win=17,uncovered=7,saved=0,ranking=2,incumbent=2,margin=0)
    assert [r['launch'] for r in result['rows'] if r['pick']]==[15447,10209,2822]
    assert all(r['category']=='uncovered' for r in result['rows'] if r['pick'])
