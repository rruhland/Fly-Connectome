import json
from math import atan
import pytest
from scripts.continual import changed_ball as run,changed_ball_score as score
from scripts.continual import arc_axis as camera, fall_axis as fall
from scripts.continual.optical_recall_kernel import Recall


def test_one_receipt_revises_prediction_and_recalls_earlier_measurements():
    x = Recall(.61,.02,capacity=5)
    x.observe(.63)
    near = x.predict()
    assert .62<near<.63
    x.observe(.82)
    assert x.predict()==pytest.approx(.82,abs=1e-8)
    x.observe(.62)
    assert x.predict()==pytest.approx(.62,abs=1e-8)
    assert x.predict()==pytest.approx(score.replay_prior(list(x.values),'recall'))
    for z in (.66,.64,.65):
        x.observe(z)
    assert list(x.values)==[.82,.62,.66,.64,.65]
    with pytest.raises(ValueError):
        x.observe(float('nan'))
    with pytest.raises(ValueError):
        Recall(1.,0.)


def test_appearance_and_setup_stay_fixed_during_exchange():
    seeds = set()
    for g in range(4):
        items = list(run.offers(g))
        assert len(items)==9 and items[-1][0][1] is None
        base = items[0][0][1]
        assert [item[0][1] for item in items[1:8]]==[run.OTHER[g]]*4+[base]*3
        assert all(x[1:]==items[0][1:] for x in items)
        assert constant_angle(items)
        seeds.update(item[0][0]['seed'] for item in items)
    assert seeds==set(range(112801,112837))


def constant_angle(items):
    return all(x[0][2]==items[0][0][2] for x in items)


def path(tilt=.17):
    return [camera.track.Mark(30*i,30*i,g,tilt*g+.15*i)
            for i,g in enumerate([9.,5.,2.,3.,4.,3.,2.,3.])]


def test_calibration_removes_linear_motion_and_waits_for_confirmation():
    axis = camera.fit.Axis()
    first = camera.Flight(axis,-490.)
    frames = path()
    for m in frames[:-1]:
        first.observe(m)
    assert axis.n==0 and first.target is None
    assert first.prediction['read']==120.
    first.observe(frames[-1])
    assert axis.n==1 and axis.slope==pytest.approx(.17)
    first.observe(frames[-1])
    assert axis.n==1
    next_trial = camera.Flight(axis,-490.)
    assert next_trial.start==pytest.approx(.17)
    with pytest.raises(ValueError):
        next_trial.observe(camera.track.Mark(0,-1,1,0))


def test_streaming_return_is_equivalent_to_historical_replay():
    axis = camera.fit.Axis()
    prior = camera.prior()
    histories = [('first',path()),('second',path(.08)),('third',path(-.1))]
    reference = camera.fit.replay(histories,prior)
    for key,marks in histories:
        trial = camera.Flight(axis,prior)
        for m in marks:
            trial.observe(m)
        expected = reference[key]['pred']
        assert trial.prediction['dx']==pytest.approx(expected['online'])
        assert trial.prediction['read']==expected['read']


def test_rotation_does_not_affect_previous_reads():
    rows = [(i+1,path()) for i in range(8)]
    original = fall.session(rows,0,-490.)
    rotated = fall.session(rows,8,-490.)
    assert all(rotated[i]==original[i] for i in (1,2))
    assert rotated[3]['pred']['past']!=original[3]['pred']['past']
    offset = fall.Offset()
    assert offset.predict(atan(.2))==pytest.approx(.2)
    offset.observe(atan(.2),camera.fit.Axis(n=1,xx=5.,xy=.5))
    assert offset.predict(atan(.2))==pytest.approx(.1)


def test_original_recording_and_simulated_benchmarks_are_separate():
    d = json.loads((camera.fit.ROOT/'results.json').read_text())
    native = d['scores']['0.0']
    assert native['desk']['passed'] and native['desk']['later']['n']==7
    assert native['desk']['later']['online']==pytest.approx(.608,abs=.001)
    assert all(s['checks']['project'] for s in native.values())
    assert not native['1124']['checks']['updated']
    angles = json.loads((fall.ROOT/'results.json').read_text())
    assert angles['checks']==dict(first=True,later=False)
    assert angles['scores']['8']['desk']['scored']==7


def test_rebound_recall_adapts_but_does_not_beat_shared_prior():
    d = json.loads((run.ROOT/'results.json').read_text())
    s = d['statistics']
    known = s['recall']['phases']['changed_known']
    assert known['n']==12 and known['prior_mae']<.02
    assert s['mean']['phases']['changed_known']['prior_mae']>.07
    assert s['recall']['all']['all_active']==32<s['shared']['all']['all_active']
    for k in run.ROLES:
        assert len(d['groups'][k])==32 and len(d['waits'][k])==4
        assert not any(r['allowed'] or r['wrote'] for r in d['waits'][k])
        assert all(len(r['recovery']['blade']['windows'])==13 for r in d['groups'][k])


def test_first_calibration_and_continuing_have_same_score():
    from scripts.continual import arc_axis_play as live
    d = json.loads((live.ROOT/'results.json').read_text())
    s = d['statistics']
    assert s['arc']['all']['all_active']==s['once']['all']['all_active']==31
    assert d['contrasts']['recall']['changes']['second']['losses']==[112808]
    assert not d['passed'] and all(g['arc']['applied'] for g in d['cameras'])


def test_passive_receipt_requires_unchanged_targets_and_two_lows():
    from scripts.continual import quiet_rebound as quiet
    frames = [dict(gate=dict(stamp=i*.04,verified=False),ball=[0,-y,1],face=[0,0,1])
              for i,y in enumerate([10.]*5+[6,3,1,2,3,4,3,2,1,2])]
    assert quiet.estimate(frames,[[0]],[0],-450.)['ratio']==pytest.approx(.6)
    assert quiet.estimate(frames[:-1],[[0]],[0],-450.) is None
    assert quiet.estimate(frames,[[0],[1]],[0],-450.) is None
    assert quiet.estimate(frames,[],[0],-450.) is None
    frames[3]['gate']['verified'] = True
    assert quiet.estimate(frames,[[0]],[0],-450.) is None


def test_passive_replay_preserves_denials():
    from scripts.continual import quiet_rebound_play as live
    d = json.loads((live.ROOT/'results.json').read_text())
    assert not any(v['held_receipts'] for v in d['survey'].values())
    r = d['survey']['1128']
    assert r['n']==3 and [f['seed'] for f in r['follow']]==[112808,112816]
    assert d['statistics']['observe']['following']['mae_ms']<14
    assert not d['contrasts']['recall']['new_misses']
    for row in d['groups']['observe']:
        if row['receipt']['passive']:
            assert row['gate'] is None and row['write'] is None
