"""Public timing, intervention isolation and native evidence checks for CL1617."""
from hashlib import sha256
from pathlib import Path
import gzip
import json

import numpy as np
import pytest

from scripts.continual import recovery_forks as study, recovery_forks_score as score


def test_sibling_only_changes_reply_seed():
    games = [dict(points=[dict(card=dict(seed=i, reply_seed=10+i, id=i))]) for i in range(24)]
    for i in range(6):
        for k in study.SHIFTS:
            assert study.sibling(games,i,k) == dict(seed=i, reply_seed=10+i+k, id=i)
        assert games[i]['points'][0]['card']['reply_seed'] == 10+i


def test_missing_or_truncated_signal():
    assert score.first_difference([None, [0]], [None]) is None
    assert score.first_difference([None, None], [None, [0]]) == 1
    centers = [[1., 2.], [3., 4.]]
    assert not score.mask_split(None, centers)
    assert not score.mask_split(centers, [[1., 2.], [3., 5.999]])
    assert score.mask_split(centers, [[1., 2.], [3., 6.]])


def test_earliest_shared_deadline_and_delay():
    def trial(k, receipt, cue):
        obs = [[i in (1, receipt), None, [], []] for i in range(12)]
        obs[4][1] = [0, 0, 0, 0, -2.]
        obs[8+k][1] = [0, 0, 0, 0, -3.]
        return dict(shift=k, requests=[dict(recovery=2), dict(tick=cue)], obs=obs,
                    actions=[float(i>=cue) for i in range(12)],
                    frames=[dict(t=6, crop=True, centers=[[0, 2*k], [0, 0]], digest=str(k))])
    a, b = trial(0, 7, 11), trial(1, 8, 10)
    p = score.pair(a, b)
    assert p['earlier'] == dict(recovery=6, receipt=7, inward=8, cue=10)
    assert (p['mask'], p['delayed'], p['player'], p['command']) == (6, 8, 7, 10)
    assert p['first_channels'] == ['receipt']
    b['actions'][0] = 1.
    with pytest.raises(AssertionError):
        score.pair(a, b)


def test_event_corruption_is_rejected():
    with pytest.raises(AssertionError):
        score.detail(dict(events=[dict(step=1)], verified=sha256(b'[]').hexdigest()))


def test_public_rgb_fingerprint():
    class Camera:
        last_frame = {k:np.zeros((20,20,3),dtype=np.uint8) for k in ('left', 'right')}
        last_cropped = True
    rec = study.frame_record(8, Camera)
    assert rec['t']==8 and rec['crop'] and rec['centers'] is None
    Camera.last_frame['right'][0,0,1] = 1
    assert rec['digest'] != study.frame_record(8, Camera)['digest']


def test_archive_matches_protocol():
    path = study.ROOT/'results.json'
    with gzip.open(study.ROOT/'trials.json.gz','rt') as f:
        d = json.load(f)
    result = json.loads(path.read_text())
    for pins in (d['pins'], result['pins']):
        assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in pins.items())
    assert score.summary(d['rows']) == {k:result[k] for k in ('groups','timing','eligible','counts','leads')}
    for group in result['groups']:
        for pair in group['pairs']:
            assert pair['first_channels']==['ball']
            assert pair['command']==pair['earlier']['cue']
    with gzip.open(study.SOURCE,'rt') as f:
        games = json.load(f)['games']
    for ix, r in enumerate(d['rows']):
        i, j = divmod(ix,4)
        assert r['i']==i and r['shift']==study.SHIFTS[j]
        assert study.sibling(games,i,r['shift'])==r['card']
        p = games[i]['points'][0]
        if j==0:
            assert p['obs'][:len(r['obs'])]==r['obs']
            assert p['actions'][:len(r['actions'])]==r['actions']
            assert p['events'][:len(r['events'])]==r['events']
        opening = p['placements']['delivered'][0]['near_contact']
        assert opening in r['events']
        assert p['actions'][:opening['step']]==r['actions'][:opening['step']]
