import json
from scripts.continual import cycle_reach as trial


def test_bounded_family():
    moves,labels = trial.patterns()
    assert len(set(moves))==len(labels)==588
    assert all(len(row)==30 and max(map(abs,row))<=8 for row in moves)
    for row,key in zip(moves,labels):
        if key[-1]:
            assert max(abs(a-b) for a,b in zip((0,)+row,row))<=8


def test_pair_witnesses_replay():
    d = json.loads((trial.ROOT/'results.json').read_text())
    assert trial.grade(d['rows'],len(d['patterns']))=={k:d[k] for k in ('all','levels')}
    assert d['all']['starts']==26 and d['all']['reference']==[11,1,1,1]
    for r in d['rows']:
        if 'at' not in r:
            assert 'choices' not in r
            continue
        for j,indexes in enumerate(r['choices']):
            verified = {int(k) for k,hits in r['verified'].items() if trial.events(hits)[j]}
            assert bool(verified)==bool(indexes)
            assert verified.issubset(indexes)
