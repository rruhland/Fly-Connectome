"""CL1691 offline replay invariants and the directional comparison in the report."""
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import rise_authority as a, rise_authority_score as s


def data():
    return json.loads(gzip.decompress(a.DATA.read_bytes()))


def test_prefix_and_pulse():
    rec = a.optical.read(a.film.PANELS['shared'].ROOT/'tree-0.json.gz')[0]
    trace = rec['trace']
    for stage,i in a.cuts(trace).items():
        before = [t for t in trace if t['i']<=i]
        assert a.features(before,i)==a.features(trace,i)
        assert abs(before[-1]['obs']['now']-i/30)<1.e-8
        if stage!='early':
            assert a.optical.observe(before)[0][stage]==i
    x,index = a.branches(np.zeros((1,6,35)),{'positive':6},4)
    assert index['positive']==list(range(33))
    assert (x[s.REVERSE]==-x).all()
    assert (x[:,:2]==0).all() and (x[:,4:]==0).all()
    assert (x[31,2:4,2::11]==-20).all()
    assert np.count_nonzero(x[31])==6


def test_sensitivity_requires_all_shifts_and_expiry():
    y = np.zeros((3,5,5))
    y[...,3] = .4
    y[...,1] = .045
    y[:,1:,1] = .049
    y[1,2,1] = .047
    y[2,3,3] = .6
    n = np.ones((3,5),int)
    n[1,4] = 0
    assert a.robust(y,n,.6).tolist()==[False,True,False,False,False]


def test_unlabelled_query():
    blocks = [r['stages']['revision'] for r in data()['rows'] if r['times']]
    practice = blocks[:23]
    stripped = [{k:b[k] for k in ['clock','posture']} for b in blocks[23:]]
    for model in s.MODELS:
        assert np.array_equal(s.predict(practice,stripped,model),
                              s.predict(practice,blocks[23:],model))
    assert not s.select(np.full((10,33),.5)).any()


def test_directional_probe():
    active = [r for r in data()['rows'] if r['times']]
    assert len(active)==46 and a.MENU[31]==('all',2,-20)
    weak = [r for r in active if r['level']<.7]
    for key,immediate,velocity,totals in zip(a.STAGES,[22,1,0,23],[24.50,0.,4.51,7.81],
            [[23,23,19],[22,22,15],[22,22,15],[22,22,15]],strict=True):
        e = [r['stages'][key] for r in weak]
        assert sum(t['first'][31]==0 for t in e)==immediate
        assert np.sum([np.asarray(t['hits'])[:,31] for t in e],0).tolist()==totals
        z = np.array([t['outcome'][0] for t in e])
        assert (z[:,[0,31],3]>0).all()
        assert round(np.median((z[:,31,0]-z[:,0,0])*1000),2)==velocity
    assert sum(r['stages']['early']['hits'][0][31] for r in active)==57


def test_report():
    d = data()
    result = json.loads(s.OUT.read_bytes())
    for pins in [d['pins'],result.pop('pins')]:
        assert a.src.pins(list(map(Path,pins)))==pins
    assert len(d['rows'])==48
    assert result==s.evaluate(d['rows'])


def test_two_point_opportunities_require_waiting_one_read():
    cases = [r['stages']['energy'] for r in data()['rows'] if r['times']]
    good = [b['first'][i] for b in cases for i,ok in enumerate(b['eligible']) if ok]
    assert good==[1]*62
