from pathlib import Path
from scripts.experimental import tt907_right_choice as Y
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_local_outcome_memory():
    p = _read(Y.PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    q = _read(Y.ROOT/'summary.json')
    assert q['protocol'] == _hash(Y.PLAN)
    early,matched = list(Y.previous()),list(Y.paired())
    assert len(early) == q['earlier'] == 61 and len(matched) == q['matched'] == 34
    assert len(q['rows']) == 91 and all(r['n']!=2 for r in q['rows'])
    assert Y.stats(q['rows']) == q['stats']
    assert q['stats']['original']['advance'] and not q['stats']['adjust']['advance']
    assert q['stats']['original']['full'] == [
        dict(used=7,delta=0,lost=1,opening=0),dict(used=12,delta=5,lost=0,opening=0)]
    idx,key,_,_ = early[0]
    assert Y.rate(early,idx,key) == Y.rate(early+[(idx,key,1,1)],idx,key)
