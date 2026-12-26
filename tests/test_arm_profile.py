from io import StringIO
import json
import sys

import numpy as np
import pytest

from scripts.continual import arm_profile as profile

HEADER = ('id,read_ms,cmd_shoulder_deg,cmd_elbow_deg,cmd_wrist_deg,'
          'enc_shoulder_deg,enc_elbow_deg,enc_wrist_deg\n')


def trace(key,scale):
    return ''.join(f'{key},{t*33},{scale if t<3 else 0},0,0,{scale*q},0,0\n'
                   for t,q in enumerate((0,0,.1,.6,.95,.7,.2)))


def test_resume_matches_uninterrupted(tmp_path,monkeypatch):
    def run(text,*args):
        path = tmp_path/'readings.csv'
        path.write_text(HEADER+text)
        monkeypatch.setattr(sys,'argv',['arm_profile',str(path),*map(str,args)])
        profile.main()
    a,b = tmp_path/'before.json',tmp_path/'after.json'
    run(trace(1,.4),'--save',a)
    run(trace(2,-.3),'--resume',a,'--save',b)
    full = profile.Profile()
    profile.review(full,StringIO(HEADER+trace(1,.4)+trace(2,-.3)))
    assert json.loads(b.read_text())==full.save()
    before = a.read_bytes()
    with pytest.raises(SystemExit):
        run(trace(2,-.3),'--save',a)
    assert a.read_bytes()==before
    with pytest.raises(SystemExit):
        run(trace(3,.4),'--resume',a,'--save',tmp_path/'bad.json')
    assert not (tmp_path/'bad.json').exists()


def test_predict_before_new_encoder_and_forget_command_buffer():
    _,t = next(profile.logs.read(StringIO(HEADER+trace(1,.5))))
    m = profile.Profile()
    old = m.save()
    m.follow(t,False)
    assert m.save()==old
    r = profile.Profile(old).follow(t)
    changed = [*t[:3],(99,(0,0,0),(1,1,1)),*t[4:]]
    r2 = m.follow(changed)
    assert r2[2]['prediction']==r[2]['prediction']
    assert r2[3]['prediction']!=r[3]['prediction']
    stopped = [(0,(0,0,0),(0,0,0)),(33,(0,0,0),(0,0,0))]
    assert not any(m.follow(stopped)[0]['prediction'])


def test_corrupt_file_is_rejected():
    saved = profile.Profile().save()
    for patch in (dict(version='other'),dict(updates=-1),dict(activations=['x']),
                  dict(P=(-np.eye(24)).tolist()),dict(mean=[np.nan]*24)):
        with pytest.raises(ValueError):
            profile.Profile(dict(saved,**patch))


def test_inspect_turns_requires_consecutive_material_motion():
    from scripts.continual import profile_turns as turns
    def row(actual,estimate):
        return dict(at=33,held=True,change=[actual,0,0],prediction=[estimate,0,0])
    rows = [row(-.18,0),row(.17,.17),row(0,-.2),row(-.3,0),row(.2,.18)]
    s = turns.summary(list(turns.events('A',rows)))
    assert s['all']['n']==15 and s['held']['eligible']==3
    assert s['all']['correct']==1 and s['all']['false']==1 and s['all']['reversals']==2
    assert s['changed']['mae'] is None
    assert [e['interval'] for e in s['events']]==[1,2,4]
    assert not turns.summary(list(turns.events('B',[row(-.3,-.3)])))['events']


def test_profile_rejects_relabeling_and_signed_zero():
    _,t = next(profile.logs.read(StringIO(HEADER+trace(1,.5))))
    m = profile.Profile()
    m.follow(t)
    with pytest.raises(ValueError,match='Repeated activation'):
        m.follow([(-0.,t[0][1],(0.,-0.,0.)),*t[1:]])


def test_neighbors_never_use_a_pending_or_later_label():
    from scripts.continual import motion_neighbors as trial
    rng = np.random.default_rng(1196)
    q,u = rng.normal(size=(2,16,3))
    inputs = trial.keys(q,u)
    y = np.diff(q,axis=0)
    pred = rng.normal(size=y.shape)
    clock = np.arange(len(inputs))
    def run():
        return trial.apply(trial.keys(q,u),clock,np.diff(q,axis=0),pred,np.array([8]),4)
    result = run()
    q[9:] *= -99
    u[9:] *= -99
    pred[9:] *= -99
    for k,row in run().items():
        np.testing.assert_array_equal(result[k],row)
    np.testing.assert_array_equal(inputs[8,:,:4],y[4:8][::-1].T)
    np.testing.assert_array_equal(inputs[8,:,4],u[8]-u[7])
    # Independent direct lookup of the three closest completed movements.
    d = ((inputs[:8]-inputs[8])**2).sum(axis=(1,2))
    idx = np.argsort(d)[:3]
    weights = 1/(trial.STEP**2+d[idx])
    ref = np.average(y[idx]-pred[idx],axis=0,weights=weights)
    np.testing.assert_allclose(result['residual'][0],pred[8]+ref)
    np.testing.assert_allclose(result['reverse'][0],pred[8]-ref)


def test_neighbor_memory_separates_startup_from_continual_updates():
    from scripts.continual import motion_neighbors as trial
    x = np.arange(6)[:,None].astype(float)
    y = np.array([[0],[0],[0],[1],[1],[1]],dtype=float)
    rows = np.array([3,4,5])
    np.testing.assert_array_equal(trial.retrieve(x,y,rows,stop=3),np.zeros((3,1)))
    np.testing.assert_array_equal(trial.retrieve(x,y,rows,begin=3),[[0],[1],[1]])
