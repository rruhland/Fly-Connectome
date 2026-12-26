import json
import subprocess

import numpy as np
import pytest

from scripts.continual import apparent_bounce as estimate, relay_train as fit, uncertain_fit
from scripts.continual import pair_window as window


def test_apparent_bounce_corrects_for_moving_plane():
    gap = 11.3
    z = lambda t:.1*t
    incoming = (2*estimate.G*(.2-.006))**.5
    # Moving at constant speed, the relative velocity changes only under gravity.
    low = 100.
    high = low+2000*.57*(incoming+.1)/estimate.G
    pair = dict(first_ms=low,second_ms=high)
    v = estimate.observe([gap-1.,gap],pair,z)
    assert v['center']==pytest.approx(.57)
    assert v['valid']==81 and v['minimum']<.57<v['maximum']
    assert v['fixed']!=pytest.approx(v['center'])
    assert estimate.observe([],pair,z) is None
    assert estimate.observe([gap],None,z) is None
    assert estimate.estimate(gap,high,low,z) is None


def test_relay_matches_training_and_retains_active_prefix():
    w = np.array(json.loads(fit.MODEL.read_text())['weights'])[None]
    samples,expected = [],[]
    for r in fit.rows(json.loads(window.DATA.read_text())):
        u = fit.actions(r,w)[0]
        start = r['start']
        np.testing.assert_array_equal(u[:start],r['commands'][0][:start])
        o = np.array(r['params'][111:114])
        pos = u[:,1:4]-o
        v = np.diff(pos,axis=0,prepend=np.zeros((1,3)))
        assert abs(v).max()<=8 and abs(pos).max()<=34 and abs(u).max()<=34
        # A saturated joint or a required hold can stop an eight-count
        # increment immediately. Unsaturated demands turn by at most seven.
        assert abs(np.diff(v[start-1:],axis=0)).max()<=8
        assert np.all(u[r['length']:]==u[r['length']-1])
        for i in range(start,r['length']):
            h = r['time']-i
            if h< -9:
                break
            p,d = pos[i-1],v[i-1]
            samples.append([w[0].tolist(),h,r['ratio'],p.tolist(),d.tolist()])
            desired = fit.change(w,h,r['ratio'],p[None],d[None])[0]
            assert abs(desired-d).max()<=7
            np.testing.assert_array_equal(pos[i],np.clip(p+desired,np.maximum(-34,-34-o),np.minimum(34,34-o)))
            expected.append(desired)
    script = """const {change}=require('./scripts/continual/relay_lift.cjs');
    const samples=JSON.parse(require('fs').readFileSync(0,'utf8'));
    process.stdout.write(JSON.stringify(samples.map(s=>change(...s))))"""
    result = json.loads(subprocess.check_output(['node','-e',script],input=json.dumps(samples),text=True))
    np.testing.assert_array_equal(result,expected)


def test_shock_keeps_second_impact_and_changes_ball_flight():
    r = json.loads(window.DATA.read_text())['rows'][0]
    with window.ExitStack() as stack:
        tests = window.shocks(stack)
        hits = [f(r['params'],r['commands'][:1])[0] for f in tests]
    base,down,up = hits
    for altered in (down,up):
        np.testing.assert_array_equal(base[0],altered[0])
        np.testing.assert_array_equal(base[1,[0,2,3,4]],altered[1,[0,2,3,4]])
    assert down[1,1]<base[1,1]<up[1,1]


def test_practice_uncertainty_leaves_source_immutable():
    row = json.loads(window.DATA.read_text())['rows'][0]
    before = json.dumps(row)
    rng = np.random.default_rng(1)
    examples = [uncertain_fit.draw(row,rng) for _ in range(20)]
    assert json.dumps(row)==before
    assert all(.46<=r['params'][109]<=.64 for r,_ in examples)
    assert any(abs(r['params'][109]-o['ratio'])>.05 for r,o in examples)
