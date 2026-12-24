import json

from scripts.continual import steering_history as study
from scripts.continual.flight_lessons_score import load


def test_reconstructed_memory_and_first_differing_command():
    data = load(study.ROOT/'results.json', set())
    old = json.loads((study.study.ROOT/'results.json').read_text())
    for g, r in enumerate(data['summary']):
        rows = study.job.sim.play.read(study.path(g))
        previous, lessons = study.history(rows)
        assert r['initial'] == previous[1]/previous[0]
        assert r['strongest'] == max(lessons, key=lambda x: abs(x['change']), default=None)
        a, c = [next(t for t in rows if t['role'] == role and t['offer'] == 3) for role in study.ROLES]
        assert r['diff'] == study.divergence(a, c)
        for role, field in zip(study.ROLES, ('both','prior')):
            row, = [s for s in old['groups'][role] if s['seed']==r['seed']]
            assert r['totals'][field] == sum(row['active'])
    selected, = [r for r in data['summary'] if r['seed']==95714]
    assert selected['diff']['tick'] < selected['diff']['label']
    assert selected['totals']['previous'] == selected['totals']['both']
    assert selected['totals']['prior'] > selected['totals']['online'] > selected['totals']['both']
