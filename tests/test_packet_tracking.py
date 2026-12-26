import math
import numpy as np

from scripts.continual import packet_tracking as track
from scripts.continual.packet_tracking import archive, rule, EXTRA


def test_immediate_positive_width_and_error_before_fit():
    model = track.Tracker()
    x = (np.zeros(6), np.ones(14))
    y = track.cal.SCALE*1.1
    assert track.decide(model,y,x)['use']
    assert not track.decide(model,y,None)['ready']
    model.observe(x,None)
    assert model.radius()==1. and model.fit.n==0
    model.observe(x,y)
    assert math.isclose(model.radius(),math.exp(.09))
    assert rule.distance(model.fit.predict(x),y)<1.
    model.observe(x,y)
    assert math.isclose(model.radius(),math.exp(.08))


def test_only_native_pairs_selected_and_all_immediate_eligible():
    d = archive.read(track.ROOT/'results.json')
    assert all(archive.digest(k)==v for k,v in d['pins'].items())
    cases = {(r['panel'],r['game'],r['leg']):r for r in archive.read(rule.ROOT/'results.json')['rows']}
    for r in d['rows']:
        raw = cases.pop((r['panel'],r['game'],r['leg']))
        for k,c in r['decisions'].items():
            assert k.startswith('rank_') or c['ready']
            assert r['wins'][k]==[w[2 if c['use'] else 0] for w in raw['wins']]
        if r['leg']==0:
            assert r['decisions']['reset']==r['decisions']['unit']
    assert not cases
    for k,transfer in [('development',False),('transfer',True)]:
        rows = [r for r in d['rows'] if (r['panel'] in EXTRA)==transfer]
        assert track.summarize(rows)==d['stats'][k]
        c = d['stats'][k]['carry']
        assert c['available']==len(rows)
        assert c['nominal']-d['stats'][k]['reset']['nominal']==(0 if transfer else 2)
