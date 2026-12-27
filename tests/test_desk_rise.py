"""CL1685. Chronology, geometry and passive comparison checks."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.continual import desk_rise as obs, desk_rise_learning as learn, desk_rise_score as score


@pytest.fixture(scope='module')
def archive():
    return score.records()


def test_prefix_only(archive):
    for _,frames,motion,_ in archive[2]:
        forecasts = obs.estimate(frames,motion)
        for idx,stage in enumerate(('one','two')):
            m = list(obs.cues(frames))[idx]
            time = m[-1].read
            early = [f for f in frames if f.read<=time]
            measured = [(t,v) for t,v in motion if t<=time]
            truncated = obs.estimate(early,measured)
            assert truncated[stage]==forecasts[stage]
            if stage=='two':
                assert truncated==forecasts
                assert 'two' not in obs.estimate([p for p in frames if p.read<time],motion)
            with pytest.raises(ValueError):
                obs.predict(m,measured[:-1],obs.activated(frames)[-1])


def test_rejected_frames_never_enter_forecasts(archive):
    for _,frames,motion,_ in archive[2]:
        changed = [x if x.kept else replace(x,gap=999.) for x in frames]
        assert obs.estimate(changed,motion)==obs.estimate(frames,motion)
        # Wrist flags are availability only, never independent velocities.
        erased = [replace(f,wrist=False) for f in frames]
        assert obs.estimate(erased,motion)==obs.estimate(frames,motion)


def test_consecutive_and_ambiguous_marks():
    stream = [obs.Frame(i,i*32,i*32+5,g,True,True) for i,g in enumerate((4,2,3,4))]
    assert [len(x) for x in obs.cues(stream)]==[3,4]
    stream[-1] = replace(stream[-1],stamp=150,read=151)
    assert [len(x) for x in obs.cues(stream)]==[3]
    with pytest.raises(ValueError):
        obs.mark(0,dict(frame_ms='10',read_ms='9'))


def test_ballistic_crossing():
    def point(i,t):
        x = t-90
        gap = 1.7+(x-.5*obs.G*x*x)/20.
        return obs.Frame(i,t,t+10,gap,True,True)
    marks = [point(0,60),point(1,90),point(2,122),point(3,154)]
    marks[0] = replace(marks[0],gap=4.)
    start = obs.Frame(-1,-10,0,9.,True,True)
    for m in (marks[:3],marks):
        time = m[-1].read
        x,_ = obs.predict(m,[(0.,0.),(time,0.)],start)
        assert x==pytest.approx(90+2/obs.G)
    assert obs.fall_time(-1.,0.) is None
    assert obs.lift_at(-1.,[(0.,0.)]) is None


def test_feedback_delayed_and_missing():
    prior = obs.Correction()
    with pytest.raises(ValueError):
        prior.finish(230.,[(100.,150.),(250.,300.)],299.)
    prior.finish(230.,[(100.,150.)],310.)
    assert prior.n==0
    prior.finish(230.,[(100.,150.),(250.,300.)],310.)
    assert prior.read(300.)==(320.,280.)


def test_calibration_direction():
    mix = learn.Bank()
    labels = [0.]*(len(learn.SETTINGS)-1)+[1.]
    assert mix.predict(labels)==mix.predict(labels,True)
    mix.learn([100.]*(len(labels)-1)+[0.],5.)
    assert mix.predict(labels)>.99 and mix.predict(labels,True)<.01


def test_recreate_records_and_pins(archive):
    raw,bench,cases = archive
    base,extra = [json.loads((score.ROOT/(name+'.json')).read_bytes())
                  for name in ('results','learning')]
    for data in (base,extra):
        assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in data['pins'].items())
    assert raw==base['archive'] and bench==base['bench']
    rows = score.evaluate(cases)
    assert json.loads(json.dumps(rows))==base['rows']
    assert score.summarize(rows,bench)==base['summary']
    learned = learn.replay(cases,rows)
    assert learned==extra['rows']
    for stage in ('one','two'):
        assert json.loads(json.dumps(learn.report(learned,stage)))==extra['summary'][stage]
    # No accepted return on 52. This attempt can inform the chord only.
    assert learned[1]['initial']==learned[2]['initial']
    assert learned[1]['arc']!=learned[2]['arc']


def test_budget_and_memory(archive):
    cases = archive[2]
    rows = score.evaluate(cases)
    assert [x['history'] for x in rows]==[0,1,1,2,3,4,5,6]
    for i,row in enumerate(rows):
        for stage in ('one','two'):
            t = row['timing'][stage]
            assert all(x>y for x,y in zip(t['left'],t['left'][1:]))
            assert all(x>=y for x,y in zip(t['further'],t['further'][1:]))
        assert len(row['labels'])==2
        assert row['range']['valid']==486
