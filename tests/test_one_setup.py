import json
from scripts.continual import one_setup_score as trial


def test_arrangements_are_stable_and_disjoint():
    all_seeds = []
    for g in range(4):
        items = list(trial.run.offers(g))
        assert len(items)==9 and items[-1][0][1] is None
        assert all(b[1:]==items[0][1:] and b[0][2]==items[0][0][2] for b in items)
        assert len({b[0][1] for b in items[:-1]})==1
        all_seeds.extend(b[0][0]['seed'] for b in items)
    assert len(set(all_seeds))==36


def test_scopes_and_cold_start():
    for k in trial.ROLES:
        assert trial.law(k,[])==.8
    assert [trial.law(k,[.5,.7]) for k in trial.ROLES]==[.6,.5,.8]


def test_no_information_before_first_observation():
    d = json.loads((trial.ROOT/'results.json').read_text())
    for g in range(4):
        receipts = trial.inspect(trial.sim.play.read(trial.run.path(g)))
        assert len(receipts)==24
        assert all(r['ratio']==.8 for r in receipts.values() if not r['n'])
    for k in trial.ROLES:
        assert len(d['groups'][k])==32
        assert len(d['waits'][k])==4 and not any(r['allowed'] or r['wrote'] for r in d['waits'][k])
