import numpy as np

from scripts.continual import rim_target_score as score
from scripts.continual.rim_target_score import ROLES,ROOT,model,archive


def test_joint_clock_and_speed_components():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    q = np.array([-.95,-1.74,-1.69,1.10,-.05])
    f = np.array([.28,.91,.43,.1,-3.5,-.8])
    shift = np.zeros(3)
    data = model.geometry(arm,shift,q,f,0.)
    assert np.linalg.norm(data[0])>.055
    limits = np.array([[.09]*5,[-1.92,-1.75,-1.69,-1.66,-2.74],[1.92,1.75,1.69,1.66,2.84]])
    c = np.zeros(11)
    info = c,q,limits,arm,shift,f,data
    outputs = {k:model.proposed(info,k) for k in ROLES}
    np.testing.assert_array_equal(outputs['coupled'],outputs['pose']+outputs['clock']+outputs['drive'])
    np.testing.assert_array_equal(outputs['unchanged'],outputs['pose']+outputs['clock'])
    assert outputs['fixed'][-1]==0. and np.any(outputs['coupled']!=c)
    small = (*info[:-1],(np.zeros(3),*data[1:]))
    for k in ROLES:
        np.testing.assert_array_equal(model.proposed(small,k),c)


def test_selection_uses_only_previous_paired_wide_examples():
    y = [False,True,False]
    seen = [dict(wide=True,f=np.zeros(6),wins=[y]*3)]
    other = [dict(wide=k,f=np.zeros(6)) for k in (True,False)]
    assert score.choose(seen,other,3)['paired']==[1,0]
    y[0] = True
    assert score.choose(seen,other,3)['paired']==[0,0]


def test_all_ordinary_native_grades_and_support():
    evidence = archive.read(ROOT/'trials.json.gz')
    d = archive.read(ROOT/'results.json')
    for data in (d,evidence):
        assert all(archive.digest(k)==v for k,v in data['pins'].items())
    assert len(evidence['rows'])==len(d['rows'])==351
    for raw,r in zip(evidence['rows'],d['rows'],strict=True):
        assert len(raw['codes'])==(len(ROLES) if r['wide'] else 1)
        np.testing.assert_array_equal(np.broadcast_to(raw['wins'],(3,len(ROLES))),r['wins'])
        assert r['wide']==(raw['radius']>.055)
    assert score.summarize(d['rows'])==d['stats']['all']
    assert score.passed(d['rows'][:d['practice']])==(d['report'] is not None)
