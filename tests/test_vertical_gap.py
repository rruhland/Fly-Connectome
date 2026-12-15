import numpy as np
from scripts.continual import vertical_gap as g


def test_clock_alignment_and_gap():
    flight = lambda x: np.array([.1,1.,x])
    a,b = g.predict([14/60,13/60,10/60],flight)
    np.testing.assert_allclose(a,[.1,1.,10/15])
    np.testing.assert_allclose(b,[.1,1.,12/15])
    parts = g.decompose(a,[0.,1.1,11/15],np.arange(12)*.06,np.arange(12)*.08)
    np.testing.assert_allclose(parts,[100,200,-80,220,440])


def test_replay_before_credit():
    d = g._read(g.ROOT/'results.json')
    r = d['rows']
    a = g.replay(r)
    r[41]['paid'] = not r[41]['paid']
    r[41]['seen'][1] += .1
    b = g.replay(r)
    assert a[0]==b[0] and a[1]['frozen']==b[1]['frozen']
    assert a[1]['carry']!=b[1]['carry']


def test_two_panels_against_native():
    d = g._read(g.ROOT/'results.json')
    assert all(g.digest(f)==h for f,h in d['pins'].items())
    assert all(d[k]==v for k,v in g.score(d['rows']).items())
    assert max(r['check_m'] for r in d['rows'][41:])<1.e-8
    assert d['parts']['miss']['sign_match']==13
    for key in ('native','public'):
        errors = d[key]
        for name in ('carry','median'):
            for panel in ('cl087','cl088'):
                assert errors[name][panel]['mean'][1]<.8*errors['single'][panel]['mean'][1]
            assert errors[name]['all']['median'][1]<errors['single']['all']['median'][1]
            assert errors[name]['excluding']['mean'][1]<errors['single']['excluding']['mean'][1]
        assert errors['carry']['cl087']['mean'][1]>errors['frozen']['cl087']['mean'][1]
