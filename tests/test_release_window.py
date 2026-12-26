import gzip
import json

import pytest

from scripts.continual import release_window as job


def test_late_or_reused_read_rejected():
    flight = job.Flight()
    item = dict(read=1.,stamp=.98,mark=None)
    flight.read(item,True)
    with pytest.raises(ValueError):
        flight.read(item,False)
    with pytest.raises(ValueError):
        flight.read(dict(item,stamp=1.01),False)


def test_first_decision_matches_truncated_evidence():
    d = json.loads((job.ROOT/'results.json').read_bytes())
    for g in range(8):
        batch = json.loads(gzip.decompress((job.score.ROOT/f'room-{g}.json.gz').read_bytes()))
        for r in batch['rows']:
            decision = job.trial(r)
            t = decision['times']['full']
            if t is None:
                continue
            assert r['ready']<=t
            partial = dict(r,features=[z for z in r['features'] if z['read']<=t])
            assert job.trial(partial)['times']['full']==t
            assert all(r['ready_stamp']<=z['t']<=r['ready_stamp']+.08000001 for z in decision['trace'])
    assert job.summary(d['rows'])==d['stats']
