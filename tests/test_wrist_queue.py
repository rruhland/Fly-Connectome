import gzip
import json
import pytest

from scripts.continual import wrist_queue as run


def pair(g,j):
    root = run.slow.ROOT
    def read(p):
        with gzip.open(p) as f:
            return json.load(f)[j]
    return read(root/'vision/local'/f'part-{g}.json.gz')['detections'],read(root/f'wrist-{g}.json.gz')['events']


def test_queue_never_requires_a_future_event():
    for g,j in [(1,3),(2,4),(2,7)]:
        marks,events = pair(g,j)
        assert run.replay(marks,events,False)['at'] is None
        result = run.replay(marks,events,True)
        end = result['at']
        assert end is not None
        prefix = [d for d in marks if d['gate']['read']<=end]
        observed = [d for d in events if d['stamp']+.001<=end]
        assert run.replay(prefix,observed,True)==result
        assert run.replay(prefix[:-1],observed,True)['at'] is None


def test_inconsistent_pairing_fails_closed():
    marks,events = pair(2,4)
    with pytest.raises(ValueError):
        run.replay(marks,[],True)
    with pytest.raises(ValueError):
        run.replay(marks,[events[0]]+events,True)


def test_both_substitution_failures_are_kept():
    d = json.loads((run.ROOT/'results.json').read_text())
    assert d['stats']['challenge']==run.summarize(d['challenge'])
    failures = [set(map(tuple,d['stats']['challenge'][k]['false'])) for k in ('latest','queue')]
    assert failures[1]-failures[0]=={(142306,'swap10'),(142306,'swap30')}
