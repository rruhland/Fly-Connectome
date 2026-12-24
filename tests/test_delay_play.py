from scripts.continual import delay_play_score as score
from scripts.continual.delay_play_score import ROOT, ROLES, audit, run, fit


def test_controller_weights_reconstructed_from_public_receipts():
    table = audit.load(fit.ROOT/'results.json.gz', set())['prior']
    counts = {k: 0 for k in ROLES}
    for g in range(4):
        raw = audit.load(run.path(g), set())
        assert len(raw['rows']) == 12
        archive = list(run.cases(g, set()))
        for r in raw['rows']:
            assert r['prefix'] == archive[r['offer']][-1]['prefix']
            origin = r['prefix']['origin']
            view = dict(trace=[score.prior.audit.relative(t, origin) for t in r['trace']])
            counts[r['role']] += score.inspect_fit(view, r['role'], table)
    assert counts == dict(generic=327, table=324, locked=300)


def test_delay_play_counts_losses_and_holds():
    d = audit.load(ROOT/'results.json', set())
    for name, v in score.grade(d['groups'], d['waits']).items():
        assert v == d[name]
    assert not any(d['passed'].values())
    for k in ROLES:
        assert len(d['groups'][k]) == 12 and len(d['waits'][k]) == 4
        assert not any(r['allowed'] or r['wrote'] for r in d['waits'][k])
    assert d['checks']['generic']['locked'] and not d['checks']['generic']['cold']
