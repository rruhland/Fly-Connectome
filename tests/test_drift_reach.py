import json
from scripts.continual import drift_reach as run


def test_drift_witnesses_and_common_choices():
    data = json.loads((run.ROOT/'results.json').read_text())
    summary = run.grade(data['rows'],len(data['patterns']))
    assert all(data[k]==v for k,v in summary.items())
    assert data['split']['denied']['n']==6
    assert sum(x['n'] for x in data['split'].values())==32
    for r in data['rows']:
        if 'at' not in r:
            assert 'choices' not in r
            continue
        for j,ids in enumerate(r['choices']):
            found = {int(i) for i,h in r['verified'].items() if run.base.events(h)[j]}
            assert bool(found)==bool(ids) and found.issubset(ids)
    assert data['all']['common'][1] < data['all']['possible'][1]
