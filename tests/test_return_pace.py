"""Checks for CL582–587. All camera inputs are synthetic."""
import numpy as np
import pytest
from scripts.continual import return_pace as pace, release_evidence as release
from scripts.continual import partial_rays as partial, view_check, intention_contrast


def test_success_and_miss_change_next_action_in_opposite_directions():
    prior = np.zeros((24,6))
    for dose in (-.5,.5):
        for continuation,sign in ((None,-1),(.8,1)):
            credit = pace.Credit(prior,np.arange(24)%2)
            p = credit.predict(prior[0])
            key = credit.key(prior[0],p)
            assert p==.5 and credit.shift(key)==0.
            credit.write(key,p,dose,continuation)
            assert credit.count==1 and 0<credit.shift(key)*np.sign(dose)*sign<.5
    assert pace.draw(5,8)==pace.draw(5,8) in (-.5,.5)


def bearings(acceleration):
    t = np.arange(8)/60
    eye = np.tile([[0.,0.,0.],[1.,0.,.2]],(4,1))
    position = [.4,1.,.6]+t[:,None]*[.4,0.,-.55]+t[:,None]**2*[0,0,acceleration/2]
    n = position-eye
    return t,np.stack([eye,n/np.linalg.norm(n,axis=1,keepdims=True)],axis=1)


@pytest.mark.parametrize('model,skip',[(release,0),(partial,0),(partial,1)])
def test_distinguish_constant_velocity_and_gravity(model,skip):
    for gravity in (-9.81,0.):
        times,rays = bearings(gravity)
        result = model.fit(times[skip:],rays[skip:])
        assert (release.decision(result,1.)=='falling')==bool(gravity)
        if gravity:
            assert result['gravity']<1.e-8
            assert release.decision(dict(result,drop=0),1.)=='no_descent'
            assert release.decision(dict(result,linear=1.),1.)=='ambiguous'


@pytest.mark.parametrize('model',[release,partial])
def test_only_use_timely_exposures(model):
    t,rays = bearings(-9.81)
    rows = [dict(outside_ns=int(a*1e9),wrist_ns=int(b*1e9)) for a,b in t.reshape(-1,2)]
    samples = [(pair,1,1,None) for pair in rays.reshape(4,2,2,3)]
    def check(tick=3,end=200000000):
        return model.bearings(rows,samples,[end]*4,range(4),tick,200000000,lambda c,s:c)
    assert check(tick=2)['reason']=='short'
    assert check(end=200000001)['reason']=='late'
    assert release.decision(check(),1.)=='falling'
    rows[3]['wrist_ns'] = 300000000
    with pytest.raises(ValueError):
        check()
    rows[3]['wrist_ns'] = 120000000
    samples[0] = (samples[0][0],None,None,None)
    assert check()['reason']=='missing'


def test_held_and_empty_files_are_screened_separately(tmp_path):
    for name in ('held','empty'):
        (tmp_path/name).mkdir()
    x = np.zeros((2,480,640,3),np.uint8)
    np.save(tmp_path/'empty/0.npy',x)
    i,j = np.indices(x.shape[1:3])
    x[:,(i-230)**2+(j-360)**2<130] = [255,135,0]
    np.save(tmp_path/'held/0.npy',x)
    assert view_check.screen(tmp_path)['clean']
    x[1] = 0
    np.save(tmp_path/'held/1.npy',x)
    np.save(tmp_path/'empty/1.npy',x)
    report = view_check.screen(tmp_path)
    assert not report['clean'] and report['held']['wrist_errors']==report['empty']['outside_errors']==1
    assert report['held']['suspect_pairs']==[1]
    (tmp_path/'empty/2.npy').symlink_to(tmp_path/'empty/0.npy')
    with pytest.raises(ValueError):
        view_check.screen(tmp_path)


def test_contrast_drops_common_movement():
    x = np.zeros((3,7))
    x[:,2] = 2
    x[:,-1] = [0.,-1.,1.]
    u = np.arange(10.).reshape(1,2,5)+.3*x[:,None,6:7]
    np.testing.assert_allclose(intention_contrast.slope(x,u),.2)
