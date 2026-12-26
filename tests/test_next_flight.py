import gzip
import json
from unittest.mock import patch

import numpy as np

from scripts.continual import next_pitch as pitch, next_flight as play, next_flight_score as check


def test_forecast_waits_for_public_revision_and_is_used_once():
    model = pitch.Motor()
    v = np.zeros(3)
    args = [.68,2.,[.42,.36,.68],[0]*3,v,v,.62]
    model.propose(-.4,*args)
    assert model.period is None
    model.revised = True
    model.propose(.01,*args)
    assert model.period is None
    model.propose(-.1,*args)
    first = model.period
    assert 2<=first<=11
    for t in range(1,19):
        model.propose(-t,*args)
        assert model.period==first


def test_small_changes_in_requested_velocity_before_position_limits():
    model = pitch.Motor()
    model.revised = True
    rng = np.random.default_rng(1399)
    for j in range(200):
        u,v = rng.integers(-26,27,3),rng.integers(-8,9,3)
        d,_ = model.propose(-j*.1,.69,2.1,[.58,.49,.6],[0]*3,u,v,.62)
        assert np.max(np.abs(d))<=8 and np.max(np.abs(d-v))<=4


def test_stream_replay_recovers_follow_through_after_restart():
    with gzip.open(play.ROOT/'repeat/local/part-0.json.gz') as f:
        first,second = json.load(f)[:2]
    with patch.object(pitch.stream,'Attempt',pitch.Attempt):
        session = pitch.stream.Session()
        r = session.replay(check.export.convert(first))
        totals = check.records.compare(first,r)
        assert totals['bounded']==totals['targets'] and totals['targets']>25
        restarted = pitch.stream.Session(json.loads(json.dumps(session.arm.save())))
        one = session.replay(check.export.convert(second))
        again = restarted.replay(check.export.convert(second))
        assert one==again and one['body']!=r['body']
        assert session.arm.save()==restarted.arm.save()


def test_power_counts_only_successive_active_hits_after_first_contact():
    row = dict(contacts=[[0,0],[51.,45.],[52.,47.],[50.,49.],[60.,52.]])
    assert check.runs(row,45)==2
    assert check.runs(row,46)==0
