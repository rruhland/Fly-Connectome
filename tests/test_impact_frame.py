import json
import numpy as np
import pytest
from scripts.continual import impact_frame as frame,shaft_impulse,ready_normal,tool_effect
from scripts.continual import pitch_bridge,same_handle,pitch_bridge_score


def test_public_intersection_and_encoder_interpolation():
    gravity = np.array([0,0,-9.81])
    point = np.array([0.,-1.6,1.3])
    history = []
    jump = np.array([.3,6.,1.])
    for j in range(17):
        t = (j-6.3)/60.
        v = np.array([0,-3.,.1])+(jump if t>0 else 0.)
        x = np.r_[point+t*v+.5*t*t*gravity,v+t*gravity]
        history.append((x if j<5 or j>=13 else None,np.full(5,.01*j)))
    result = frame.encounter(history)
    assert result['time']==pytest.approx(6.3) and result['read']==13
    np.testing.assert_allclose(result['v'],jump/np.linalg.norm(jump))
    np.testing.assert_allclose(result['q'][3],.068)
    assert result==frame.encounter(history[:14])
    assert frame.encounter(history[:13]) is None


def test_no_estimate_after_blind_interval():
    sample = (np.array([0,-1.46,1.,0,-3.,0]),np.zeros(5))
    v = (np.array([0,-1.3,1.,0,3.,0]),np.zeros(5))
    assert frame.encounter([sample]+[(None,sample[1])]*21+[v]) is None


def normal(q,phase,theta):
    # Explicitly build a right-handed physical basis using cross products.
    yaw = -q[0]
    lateral = np.array([np.cos(yaw),np.sin(yaw),0.])
    bend = -sum(q[1:4])
    transverse = np.array([np.sin(yaw)*np.sin(bend),-np.cos(yaw)*np.sin(bend),np.cos(bend)])
    back = np.cross(lateral,transverse)
    n = np.cos(q[4]+phase)*lateral+np.sin(q[4]+phase)*transverse
    return np.cos(theta)*n+np.sin(theta)*back


@pytest.mark.parametrize('theta',(-.07,0.,.065))
def test_plane_reversal_and_axial_component(theta):
    key = dict(signs=[-1,-1,1],offset=2,phase=.62)
    q = np.array([.55,-.81,-.74,.84,.11])
    v = normal(q,.72,theta)
    rows = [dict(q=np.tile(q,(5,1)),v=x) for x in (v,-v)]
    np.testing.assert_allclose(frame.estimate(rows,key),.1,atol=1.e-12)
    np.testing.assert_allclose(shaft_impulse.tilt(rows,key),theta,atol=1.e-12)
    flipped = dict(key,phase=key['phase']+np.pi)
    np.testing.assert_allclose(frame.estimate(rows,flipped),.1,atol=1.e-12)
    np.testing.assert_allclose(shaft_impulse.tilt(rows,flipped),-theta,atol=1.e-12)


def test_learn_signs_from_moving_joint_observations():
    rng = np.random.default_rng(995)
    rows = []
    for i in range(45):
        q = rng.normal(size=(5,5))
        rows.append(dict(q=q,v=normal(q[1],.29,0.)*(-1)**i))
    model = frame.fit(rows)
    assert model['offset']==1 and model['signs']==(-1,-1,1)
    assert model['phase']==pytest.approx(.29)


def test_facing_requires_upward_evidence_and_selects_a_single_sign():
    q = np.zeros(5)
    with pytest.raises(ValueError):
        ready_normal.facing(q,dict(signs=[-1,-1,1],phase=.03))
    for s in (1,-1):
        sign,cosine = ready_normal.facing(q,dict(signs=[-1,-1,1],phase=s*np.pi/2))
        assert sign==s and cosine==pytest.approx(s)


def test_only_three_recent_readings():
    assert ready_normal.moments([])==0.
    assert ready_normal.moments([1.,2.,3.,4.])==3.


def test_roll_only_rewrites_a_copy():
    code = np.zeros(11)
    limits = np.stack([np.full(5,a) for a in (.086,-2.,2.)])
    rates = tool_effect.stroke(code,25.,np.zeros(5),limits,.105)
    assert not code.any() and not rates[:,:4].any()
    assert rates[:,4].sum()*.086==pytest.approx(.105)
    assert abs(rates).max()<.8


def test_physical_handle_and_reversed_control():
    for value in ready_normal.ANGLES:
        a,b = same_handle.geometry(value)
        assert a==pytest.approx(b) and a==pytest.approx(np.sin(np.deg2rad(value)))
    g = dict(final=2.8,fixed=3.,first=0.,target=44.)
    assert same_handle.estimates(g)==dict(table=-2.8,sign=-3.,single=0.,reverse=2.8)
    assert pitch_bridge.estimates(g)==dict(table=2.8,sign=3.,single=0.)


def test_trimmed_by_whole_setup():
    a = pitch_bridge_score.compare([[1,0],[3,4],[1,1]],[[0,2],[0,0],[1,0]])
    assert (a['net'],a['without_best'],a['lost_starts'],a['recovered'])==(7,0,1,4)


def test_spin_contrast_changes_exactly_one_axis():
    from scripts.continual import spin_pair
    for g in range(4):
        for j in range(2):
            seed = 142001+9*g+j
            a,u = spin_pair.LAUNCH(seed)
            b,v = spin_pair.launch(seed)
            assert a==b and u[0]!=0
            np.testing.assert_array_equal(u*[-1.,1.,1.],v)


def test_estimates_reconstructed_from_recordings_without_setup_label():
    fitted = json.loads((frame.ROOT/'results.json').read_text())['model']
    bias = json.loads((shaft_impulse.ROOT/'results.json').read_text())['bias']
    d = json.loads((ready_normal.ROOT/'results.json').read_text())
    sign,_ = ready_normal.facing(d['q'],fitted)
    for group in d['groups']:
        readings = []
        for row in group['rows']:
            if row['obs']:
                y = np.degrees(sign*(shaft_impulse.tilt([row['obs']],fitted)[0]-bias))
                assert y==pytest.approx(row['reading'])
                readings.append(y)
            assert row['carry']==pytest.approx(ready_normal.moments(readings))
        assert row['carry']==group['final']
