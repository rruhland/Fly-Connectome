from scripts.continual import rebound_cross_score as audit
from scripts.continual.flight_lessons_score import load


def test_counterfactual_rebound():
    data = load(audit.ROOT/'results.json',set())
    rebuilt = audit.grade(data['groups'])
    for key in ('scores','early','omit','tools','passed'):
        assert rebuilt[key]==data[key]
    pairs = {r['seed']:r for r in data['pairs']}
    low = {r['seed']:r for r in data['groups']['low']}
    high = {r['seed']:r for r in data['groups']['high']}
    assert len(low)==len(high)==len(pairs)==16
    for g in range(4):
        read = audit.job.sim.play.read
        before = [r for r in read(audit.source.ROOT/f'part-{g}.json.gz') if r['role']=='reset']
        after = read(audit.ROOT/f'part-{g}.json.gz')
        for a,b in zip(before,after,strict=True):
            audit.prefix(a,b)
            if a['level'] is None:
                continue
            seed = a['seed']
            assert low[seed]['gate']==high[seed]['gate']
            assert pairs[seed]['loss']==audit.loss(low[seed],high[seed],a if a['level']==.74 else b)
