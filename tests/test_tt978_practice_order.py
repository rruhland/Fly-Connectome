from pathlib import Path

import numpy as np
from scripts.experimental import tt981_fast_teacher as J
from scripts.experimental.tt4_transfer_trial import _read,_hash

F,H,R = J.F,J.F.H,J.F.H.R


def test_orders_and_expected_cost():
    p = _read(R.PLAN)
    train = [r for i in range(len(_read(R.T.PLAN)['jobs'])) for r in _read(R.T.path(i))['rows']]
    for kind,order in p['orders'].items():
        assert R.sequence(train,kind)==order
    rows = [r for i in range(len(p['jobs'])) for r in _read(R.path(i))['rows']]
    s = _read(R.ROOT/'summary.json')['all']
    assert sum(r['prior']==r['c']['paid'] for r in rows)==s['agree']==len(rows)==28
    assert sum(1+next((j for j,i in enumerate(p['orders']['both'])
                    if (r['previous']+r['random'])[i]),4)
                    for r in rows if not r['prior'])==43==s['both']['cost']
    assert 48.42<s['cold']['cost']<48.43 and s['wins']==15
    alone = [dict(prior=0,previous=[1]+7*[0],random=8*[0],c=dict(paid=False))]
    assert R.stats(alone,{})['cold']['solved']==.25


def test_feedback_and_absolute_reference_transfer():
    x = np.arange(10.).reshape(5,2)
    np.testing.assert_array_equal(F.transfer(x,0),x)
    np.testing.assert_array_equal(F.transfer(x,.5)[:-1],x[:-1]+1.)
    fit = _read(H.ROOT/'fit.json.gz')
    assert len(fit['history'])==8 and not any(np.any(h['legal']) for h in fit['history'])
    z = _read(F.ROOT/'summary.json')
    assert sum(any(r['paid']) and not r['old'] for r in z['rows'])==z['repairable']==1


def test_protocol_inputs():
    for m in (R,H,F,J):
        p = _read(m.PLAN)
        assert all(_hash(Path(f))==v for f,v in p['pins'].items())
        report = _read(m.ROOT/'summary.json')
        assert report['protocol']==_hash(m.PLAN)
        for i,v in enumerate(report.get('files',[])):
            assert _hash(m.path(i))==v


def test_anticipation_precedes_target_and_uses_history():
    from scripts.experimental import tt982_anticipation as L
    p = _read(L.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    s = _read(L.ROOT/'summary.json')
    f = L.ROOT/'readings.json.gz'
    assert _hash(f)==s['readings'] and _hash(L.PLAN)==s['protocol']
    cases = [r for r in _read(f) if r['i']>=48]
    assert len(cases)==416 and all(r['lead'] is None or r['lead']>0 for r in cases)
    assert L.stats(cases,'carry')==s['groups']['mixed']['carry']
    assert s['captured']==4
    short = [r for r in cases if r['i']<60]
    assert L.stats(short,'carry')['mae'][1]<.6*L.stats(short,'empty')['mae'][1]
