"""Regenerate both earlier-reference comparisons and check the receipt boundary."""
from collections import Counter
import json

import pytest

from scripts.continual import support_regression_score as run


@pytest.fixture(scope='module')
def rows():
    return run.load()[0]


def test_reproduce_all_earlier_results(rows):
    saved = json.loads((run.ref.ROOT/'results.json').read_bytes())
    for name,base in [('original',162400),('changed',162600)]:
        cases = [r for r in rows if base<=r['previous']['seed']<base+8
                 and r['previous']['kind'] in run.ref.KINDS]
        assert len(cases)==32
        cases.sort(key=lambda r: (r['previous']['seed']%4,r['previous']['seed'],
                                 run.ref.KINDS.index(r['previous']['kind'])))
        for mode,stats in saved['stats'][name].items():
            assert run.ref.compare(cases,mode)==stats


def test_complete_panel(rows):
    assert len(rows)==160
    cases = Counter(r['previous']['kind'] for r in rows)
    assert cases=={k:16 if k in run.sim.panel.KINDS else 8 for k in run.sim.fresh.KINDS}
    saved = json.loads((run.ROOT/'results.json').read_bytes())
    assert run.score(rows)==saved['stats']


def test_controls_and_constraints(rows):
    for case in rows:
        p,e = case['previous'],case['earlier']
        for k in ('research','ready','motion','fixed'):
            assert p['times'][k]==e['times'][k]
        for before,after in zip(p['observations'],e['observations'],strict=True):
            assert before['read']==after['read'] and before['stamp']==after['stamp']
            assert after['support']['appearance_age']>before['support']['age']
            assert after['support']['d']==before['support']['d']
        for a in (p,e):
            t = a['times']
            if t['both'] is not None:
                assert t['both']==t['full'] and t['both']>=t['ready']
            if t['coincident'] is not None:
                assert t['coincident']==max(t['both'],t['research'])
                assert abs(t['both']-t['research'])<=.080


def test_application_order():
    z = dict(research=.100,history=[])
    assert run.epoch.together(z,.05)==.100
    assert run.epoch.together(z,.181) is None
    z['history'].append(dict(lock=True,gate=dict(read=.112)))
    assert run.epoch.together(z,.111)==.111
    assert run.epoch.together(z,.112) is None


def test_no_promotion(rows):
    scores = run.score(rows)
    b = scores['all']['both']
    assert b['previous']['n']==[27,0,9,124]
    assert b['earlier']['n']==[31,1,8,120]
    assert b['earlier']['remaining']==[18,6]
    assert all(d['previous']!='timely' for _,_,d in b['changed'])
    assert Counter(k for _,k in b['earlier']['errors'])==dict(swap30=7,near=1)
    for role in ('previous','earlier'):
        assert scores['all']['coincident'][role]['n']==[12,3,5,140]
