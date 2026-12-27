"""Public evidence, interval algebra, online order and hindsight restrictions for CL1695."""
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import pytest

from scripts.continual import drift_evidence as m, drift_evidence_score as grade
from scripts.continual.drift_evidence_revision import available, bound, partition


def sample():
    gaps = [10., 3., 2., 4., 5., 3., 2., 3.]
    frames = [m.Frame(i, 32.*i-8, 32.*i, g, True, False) for i,g in enumerate(gaps)]
    return m.Series(frames,[0., .1, .2, .5, .8, .9, 1.4, 1.6])


@pytest.mark.parametrize('stage', [1,2])
def test_interval_and_projection(stage):
    series = sample()
    memory = m.Adapt()
    def read(x):
        return m.forecast(m.Series(series.frames,x),memory,stage)
    p = read(series.x)
    shear = read([v + .24*f.gap - 3 for f,v in zip(series.frames,series.x)])
    assert p['features']==pytest.approx(shear['features'])
    assert p['forecasts']['raw']!=pytest.approx(shear['forecasts']['raw'])
    corners = []
    for errors in product((.10, -.10), repeat=3):
        x = series.x.copy()
        for i,err in zip(p['slots'], errors):
            x[i] += err
        corners.append(read(x)['forecasts']['fall'])
    center = p['forecasts']['fall']
    assert min(corners)==pytest.approx(center-p['width'])
    assert max(corners)==pytest.approx(center+p['width'])
    assert p['stable']==(min(corners)*max(corners)>0)


def test_confirmed_history_only_and_ridge():
    series = sample()
    memories = [m.Adapt(),m.Adapt()]
    p = m.stream(m.Series(series.frames[:-1],series.x[:-1]), memories)
    assert p['target'] is None and all(s.n==0 for s in memories)
    first = m.stream(series, memories)
    second = m.stream(series, memories)
    for key in ('one','two'):
        assert p[key]==first[key]
        a,b = first[key],second[key]
        assert a['n']==0 and b['n']==1
        x,z = a['features']
        response = first['target']['drift']-x
        w = response/(4.+x*x+z*z)
        assert b['weights']==pytest.approx((x*w,z*w))
        assert a['forecasts']['adapt']==x
        assert b['forecasts']['adapt']+b['forecasts']['reverse']==pytest.approx(2*x)
        assert b['forecasts']['mean']==pytest.approx(1.2)


def test_rejected_data_does_not_enter_memory():
    series = sample()
    series.frames[-2] = replace(series.frames[-2],kept=False)
    a,b = [m.Adapt(),m.Adapt()],[m.Adapt(),m.Adapt()]
    first = m.stream(series,a)
    series.x[-2] += 8.
    other = m.stream(series,b)
    assert first['target']!=other['target']
    assert first['accepted']==other['accepted'] and a==b
    assert first['one']==other['one']
    series.frames[0] = replace(series.frames[0],kept=False)
    assert m.forecast(series,a[0],1) is None
    with pytest.raises(ValueError):
        m.Series([replace(series.frames[0],stamp=5.)],[0.])


def test_access_and_no_displacement():
    obs = m.forecast(sample(),m.Adapt(),1)
    assert available(obs,obs['read']-.1) is None
    assert available(obs,obs['read'])['lead']==0.
    assert partition('stable',dict(stable=False,fall=1.),1) is None
    rows = [dict(seed=2,floor=[1,2,1],n=[1,2,1]),dict(seed=4,floor=[1,1,2],n=[2,1,2])]
    assert bound(rows,[1,1])==dict(robust=3,nominal=3,robustGains=[4])
    assert bound(rows,[1,2])==dict(robust=4,nominal=4,robustGains=[2,4])
    assert bound(rows,[None,None])['robust']==2


def test_evidence_and_pins():
    study = json.loads((grade.ROOT/'results.json').read_bytes())
    follow = json.loads((grade.ROOT/'revision.json').read_bytes())
    pins = {}
    assert list(grade.run_group(0,grade.desk(pins)))[0]['one']['read']==study['rows']['desk'][0]['one']['read']
    for path, digest in follow['pins'].items():
        assert (pins[path] if ':' in path else grade.digest(Path(path).read_bytes()))==digest
    assert sum(study['summary'][p]['one']['all']['clearSigns']['fall'] for p in grade.PANELS)==45
    assert follow['limits']['one']['any']['robustGains']==[169306,169332]
    assert follow['limits']['two']['stableIndependent']==follow['base']


def test_order():
    from scripts.continual.drift_evidence_order import choose, check
    assert choose({'one': {'stable':True}})=='one'
    assert choose({'one': {'stable':False}, 'two': {'stable':True}})=='two'
    assert choose({'one':None,'two':None}) is None
    study = json.loads((grade.ROOT/'results.json').read_bytes())
    evidence = json.loads((grade.ROOT/'order.json').read_bytes())
    assert {k:check(v) for k,v in study['rows'].items()}==evidence['panels']
