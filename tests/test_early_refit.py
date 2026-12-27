"""CL1696. Causality of the first movement, native checks and paired scoring."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import early_refit as model, early_refit_native as run
from scripts.continual import early_refit_score as score


@pytest.fixture(scope='module')
def trials():
    return score.read(score.TRIALS)


@pytest.fixture(scope='module')
def report():
    return json.loads(score.OUT.read_bytes())


def test_sources_and_protocol(trials, report):
    assert run.digest(run.ARCHIVE)==run.HASH
    assert run.digest(model.ROOT/'PROTOCOL.md')==model.LOCK
    for data in (trials,report):
        assert all(run.digest(k)==v for k,v in data['pins'].items())


def test_causal_rebuild(trials, report):
    errors = list(score.predictions(set(),trials['rows']))
    assert errors==[r['error'] for r in report['rows']]
    assert errors[0][1]==errors[0][3]
    assert any(e[1]!=e[3] for e in errors)
    assert all(r['prior']==159+i for i,r in enumerate(report['rows']))


def test_first_action_does_not_use_later_clock():
    limits = np.array([[.08]*5, [-1.]*5, [1.]*5])
    q = np.array([0.,.99,0.,0.,0.])
    rate = np.array([.04,.038,-.1,0.,-.01])
    first = model.pace.pace.begin(rate,1,q,limits)[0]
    before,ref,v = model.pace.pace.begin(rate,19,q,limits)
    np.testing.assert_array_equal(first,before[:1])
    np.testing.assert_allclose(ref,q+limits[0]*before.sum(0))
    assert v[1]==0 and ref[1]==1.


def test_stable_is_same_tape(trials):
    r = deepcopy(next(x for x in trials['rows'] if x['fits'] and x['checked']))
    i = r['checked'][0]
    r['checks'][0][0], r['checks'][1][0] = True, False
    r['stable'][i] = False
    score.checked(r)
    r['stable'][i] = True
    with pytest.raises(AssertionError):
        score.checked(r)


def test_unchanged_prefix_and_checked_controls(trials):
    old = score.read(run.ARCHIVE)['rows']
    for r,prev in zip(trials['rows'],old):
        score.checked(r)
        assert r['legal'][:3]==[prev['wins'][0][i] for i in model.OLD]
        assert r['stable'][:3]==np.array(prev['wins'])[:,model.OLD].all(0).tolist()
        if not r['fits']:
            continue
        rates = np.array(r['rates'])
        k = r['lead']
        assert rates.shape==(16,72,5) and np.max(abs(rates))<=.8
        for i in range(4):
            j = 4+3*i
            assert np.all(rates[j:j+3,:k]==rates[i,:k])
            assert not np.any(rates[0,:k])
        for i,idx in enumerate(model.OLD):
            assert r['q'][i]==prev['q'][idx][:prev['steps'][idx]]


def test_measured_scores_and_coverage(trials,report):
    rows = report['rows']
    assert len(rows)==228
    assert all(r['panel']==914 for r in rows[:113])
    assert all(r['panel']==1102 for r in rows[113:])
    assert report['native']==sum(len(r['native'])+2*len(r['checked']) for r in trials['rows'])
    for r,v in zip(trials['rows'],rows,strict=True):
        assert score.detail(r,v['error'])==v
    for name,group in (('914',rows[:113]),('1102',rows[113:]),('all',rows)):
        assert score.summary(group)==report['stats'][name]
    roles = report['stats']['all']['roles']
    assert roles['wait']['total']['legal']==180
    assert roles['frozen']['total']['legal']==183
    for role in model.ROLES:
        for k in score.MEASURES:
            assert roles[role+'_any']['total'][k]>=roles[role+'_fit']['total'][k]


def test_complete_miss_chart(trials, report):
    from scripts.continual import early_refit_plot as plot
    from xml.etree import ElementTree
    records = [r for r in trials['rows'] if not r['hit'][0]]
    assert len(records)==28 and sum(any(r['hit']) for r in records)==14
    assert {r['id'] for r in records if any(r['stable'])}=={11580,4708,10669}
    assert all(not any(r['legal'][4:7]+r['legal'][10:13]) for r in records)
    roles = report['stats']['all']['roles']
    assert roles['carry_fit']['miss']['stable']==2
    assert roles['frozen_fit']['miss']['stable']==1
    assert not report['advance']
    svg = plot.chart(trials['rows'])
    ElementTree.fromstring(svg)
    assert svg==plot.OUT.read_text()
