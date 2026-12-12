import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.experimental import tt1217_lateral_transfer as panel

prior = panel.P
mirror = panel.mirror


def report(study):
    f, = Path('artifacts').glob(f'tt{study}_*/summary.json')
    return json.loads(f.read_text())


def test_virtual_face_can_measure_an_untouched_ball():
    arm = prior.model.Arm()
    q = np.array([0., -1.35, -1.4, .5, -1.4])
    pose = arm.pose(q)[0]
    shaft = prior.model.basis(q,*arm.sign)[0,:,9]
    across = np.cross(pose[3:],shaft)
    dt = 3./60
    target = pose[:3]+.13*across-.026*pose[3:]
    velocity = np.array([0., -3., 0.])
    x = np.r_[target-dt*velocity+[0.,0.,4.905*dt*dt],velocity].tolist()
    history = [dict(x=x,q=q)] + [dict(x=None,q=q)]*6
    np.testing.assert_allclose(prior.intercept(arm,history),[0.,130.],atol=1.e-6)
    assert prior.intercept(arm,history[1:]) is None


def test_prediction_inputs_ignore_future_and_mirror_both_sides():
    rng = np.random.default_rng(1215)
    ticks = [dict(x=rng.normal(size=6),q=rng.normal(size=6),ref=rng.normal(size=6)) for _ in range(17)]
    x = prior.feature(ticks,10)
    for v in ticks[11:]:
        v.clear()
    np.testing.assert_array_equal(prior.feature(ticks,10),x)
    y=x.copy()
    y[[0,3,6]] *= -1
    np.testing.assert_allclose(mirror.mirrored(x),-mirror.mirrored(y))


def test_excluded_blocked_shot_and_online_error_controls():
    rows = report(1215)['rows']
    assert len(rows)==77
    excluded = [r for r in rows if r['error'] is None]
    assert len(excluded)==4 and not any(r['slow'] for r in excluded)
    assert (8349,1) in {(r['launch'],r['leg']) for r in excluded}
    follow = report(1216)
    assert len(follow['rows'])==73
    assert not any(r['launch']==8349 and r['leg']==1 for r in follow['rows'])
    for role in ('miss','win'):
        s=follow['stats']['both-slow'][role]
        assert s['mirror_all']<s['frozen']<s['mirror_wins']
    assert follow['aligned']['mirror_all']==[6,6]


def test_historical_mirror_gate_failed_and_release_time_transfer():
    data=report(1217)
    assert data['starts']==[105,104]
    assert data['fitted']==80 and data['stats']['pooled']['checked']==41
    assert all(not data['stats'][name]['passed'] for name in ('recent','older'))
    release=report(1218)
    for label in ('other','rapid'):
        result=release['stats'][label]['results']
        assert result['predicted']['mean'] < 25.
        assert result['predicted']['native_side_mae'] < 7.
    assert release['stats']['rapid']['results']['predicted']['alerts_on_fault']==9
    for i in (1217,1218,1219):
        p,=Path('artifacts').glob(f'tt{i}_*/protocol.json')
        assert report(i)['protocol']==panel.digest(p)
        assert all(panel.digest(Path(f))==h for f,h in json.loads(p.read_text())['pins'].items())


def test_all_signed_motor_tapes_replayed_on_the_same_arrival():
    score = report(1219)
    trigger = report(1218)['rows']
    assert len(score['rows'])==16
    assert [r['row'] for r in score['rows']]==[
        i for i,r in enumerate(trigger) if r['study'] not in (957,969,994)
        and np.linalg.norm(r.get('predicted',[0.,0.]))>76.]
    for r in score['rows']:
        f=Path('artifacts/tt1219_residual_reach')/f"case-{r['row']:03}.json.gz"
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r['hash']
        data=prior.read(f)
        assert data['protocol']==score['protocol']
        assert all(z['replayed'] for z in data['results'])
        assert len({json.dumps(z['tape']) for z in data['results']})==3
        assert r['paid']==r['legal'][0]==r['legal'][1]
        assert [z['legal'] for z in data['results']]==r['legal']
        assert np.max(np.abs(data['delta'])) <= .400001
    assert np.sum([r['legal'] for r in score['rows']],axis=0).tolist()==[2,2,1]
