import json

import numpy as np

from scripts.continual import timing_motion as study


def test_stationary_windows_and_derivatives():
    p = dict(obs=[[False,None,[0.]*5]]*12,actions=[[0.]*5]*12)
    a = study.motion([study.clip(p,(2,10))])
    assert a['measured']['ticks']==7 and a['issued']['ticks']==8
    for t in a.values():
        assert t['jerk'] is None and t['absolute']==0.
    p['actions'] = [[i*i]*5 for i in range(12)]
    q = study.motion([study.clip(p,(2,10))])
    np.testing.assert_allclose(q['issued']['absolute'],7200.)


def test_intervals_end_at_first_contact_without_using_later_scores():
    def point(n):
        return dict(actions=[0]*100,placements=dict(delivered=[dict(near_contact=dict(step=n))]))
    m = study.intervals(point(70),point(71),15,0)
    assert m==dict(stroke=(15,70),onset=(13,23))


def test_pairs_and_effort():
    d = json.loads((study.ROOT/'results.json').read_bytes())
    assert all(study.prior.digest(k)==v for k,v in d['pins'].items())
    assert len(d['original']['rows'])==27 and len(d['fixed']['rows'])==9
    fixed = d['fixed']
    assert all(r['compare']['matched'] and not r['compare']['direct'] for r in fixed['rows'])
    assert sum(r['compare']['delta'] for r in fixed['rows'] if not r['right'])==6
    for k,improves in [('fixed',False),('original',True)]:
        m = d[k]['pooled']['stroke']
        assert m[k]['measured']['ticks']==m['update']['measured']['ticks']
        assert (m['update']['measured']['absolute']<m[k]['measured']['absolute'])==improves
