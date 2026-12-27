"""Mechanical and data invariants for CL1672."""
import json
from pathlib import Path
import numpy as np
import pytest
from scripts.continual import normal_window as motor, normal_window_audit as audit
from scripts.continual.normal_window_score import read, radius, ROOT, pins
from scripts.continual.normal_window_tight import tight


def test_timing_radius_requires_contiguous_both_sides():
    a = np.ones((1,1,37,3))
    a[0,0,18,0] = a[0,0,15,1] = 0.
    np.testing.assert_array_equal(radius(a,np.array([1])), [[[-1,2,18]]])


@pytest.mark.parametrize('name,match', [('choices',motor.discrepancies), ('tight',tight)])
def test_motion_endpoints_and_contact_matches(name,match):
    cases = {(r['player'], r['seed']): r for r in motor.cases()}
    rows = read(name+'.json.gz')
    assert len(cases)==48 and len(rows)==128
    for a in rows:
        u = audit.tapes(cases[a['mode'],a['seed']],a)
        w = np.array(a['window'])
        np.testing.assert_allclose(w[:,0],.04,atol=1.e-10,rtol=0)
        np.testing.assert_allclose(np.sqrt(w[:,1]/.04),a['speed'])
        c = motor.effort(u,a['cut'],a['last'])
        assert np.all(np.maximum(c[1],c[2])<=np.minimum(c[1],c[2])*[1.1,1.15]+1.e-10)
        x = np.array(a['features'])
        assert motor.discrepancies(x,x[0]).max()<=1 and match(x[3],x[4])<=1


@pytest.mark.parametrize('name', ['audit','tight_audit'])
def test_original_timing_grid(name):
    original = {(r['mode'],r['seed']):r['n'] for r in read('../cl1671_drop_timing/results.json.gz')}
    for a in read(name+'.json.gz'):
        h = np.array(a['hits'])
        np.testing.assert_array_equal(h[0,:,0],original[a['mode'],a['seed']])
        assert a['same'][0][18]
        assert (h[0,18]>=min(a['score'],a['i'])).all()


def test_exchange_conclusion_and_provenance():
    for name in ('summary','summary_tight','landing','exchange'):
        obj = json.loads((ROOT/(name+'.json')).read_text())
        assert pins(map(Path,obj['pins']))==obj['pins']
    for x in obj['data']['166823']['powered']:
        assert x==[0,37,0]
    for x in obj['data']['166824']['powered']:
        assert x[0]==37 and x[1]<x[0]
