from collections import Counter
import pytest
from scripts.continual import staged_timing as trial, staged_timing_score as score


def test_camera_age_does_not_predict_queue():
    counts = Counter(trial.SCHEDULE)
    assert set(counts)=={(i,j) for i in (1,2) for j in (1,3)}
    for camera in (1,2):
        assert counts[camera,1]==counts[camera,3]


@pytest.mark.parametrize('role,initial,revised',(
    ('local',2,5),('fixed',2,4),('reflect',2,3),('retain',3,5)))
def test_same_opening_and_staged_revision(role,initial,revised):
    p = trial.Player.__new__(trial.Player)
    p.rule,p.age,p.lag,p.opening = role,2,1,True
    assert p.delay()==initial
    p.lag,p.opening = 3,False
    assert p.delay()==revised
    assert score.debit(role,2,0,3,4)==p.delay()


def test_opening_landing_excludes_serve_and_opponent():
    p = dict(events=[dict(kind='legal_return',side=1,step=28,ball=[.3,.5,.77]),
                     dict(kind='legal_return',side=-1,step=76,ball=[.2,-.6,.77])],
             placements=dict(delivered=[dict(near_landed=False)]))
    assert score.first_landing(p,61) is None
    p['events'].append(dict(kind='legal_return',side=1,step=135,ball=[.1,.6,.77]))
    p['placements']['delivered'][0]['near_landed'] = True
    assert score.first_landing(p,61)==[.1,.6,.77]


def test_table_transport_series_excludes_serves_and_carries_points():
    from gzip import open as read_archive
    import json
    root = trial.ROOT.parent
    totals = [0,0,0,0]
    for family in (1472,1476,1477,1478,1479):
        paths = sorted(root.glob(f'cl{family}_*/*/live-?.json.gz'))
        assert len(paths)==4
        for path in paths:
            with read_archive(path) as f:
                games = json.load(f)['games']
            for game in games:
                count = 0
                for point in game['points']:
                    assert point['opening_count']==count
                    legal = sum(e['kind']=='legal_return' and e['side']==1 for e in point['events'])
                    landed = sum(t['near_landed'] for t in point['placements']['delivered'])
                    assert legal==1+landed
                    count += landed
                    assert point['closing_count']==count
                    totals[1] += 1
                    totals[2] += point['reason']=='opponent_miss'
                assert count==game['returns'] and game['points'][-1]['reason']=='arm_fault'
                totals[0] += 1
                totals[3] += count
    assert totals==[152,154,2,510]
