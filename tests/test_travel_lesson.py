from pathlib import Path

import numpy as np

from scripts.continual import travel_lesson as study


def test_small_leaves_are_rejected_and_reversal_is_local():
    k = np.arange(1.,13.)[:,None]
    y = np.ones((12,2))
    y[:5,0] += 1
    y[5:,1] += 1
    r = study.fit_rule(k,y)
    assert r['threshold']==6.5
    assert study.select([0.],r)==[0]*4
    assert study.select([4.],r)==[0,0,1,1]
    assert study.select([9.],r)==[0,1,1,0]


def test_neutral_change_and_timing_invariance():
    x = np.ones((8,35))
    b = study.design([dict(choice=dict(originalH=7.))]+[{}]*7)
    w = np.zeros((2,len(study.KNOTS)))
    w[1] = -1.
    z = study.apply(x,b,w)
    assert np.array_equal(z[0],x)
    assert np.array_equal(z[1,:,:2],x[:,:2])
    assert np.all(z[1,:,2::11]<1.)


def test_training_examples_and_later_rollouts_are_separate():
    d = study.pair.read(study.ROOT/'results.json.gz')
    assert study.src.pins(list(map(Path,d['pins'])))==d['pins']
    earlier = set(d['sources'])|{r['seed'] for r in d['archive']}
    assert len(d['sources'])==7 and 174919==d['sources'][4]
    assert len(d['rows'])==40
    for r in d['rows']:
        assert r['seed'] not in earlier and r['quiet'][-1]
        assert r['choice']==study.select(r['key'],d['rule'])
        assert r['pitch'][0]==r['pitch'][2]
    assert d['stats']['all']['power']==[49,47,49,50,48,47,58]
