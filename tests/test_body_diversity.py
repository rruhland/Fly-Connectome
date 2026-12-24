import json
from pathlib import Path

import numpy as np

from scripts.continual import body_diversity as job, body_diversity_score as score


def test_identical_budget_and_parameter_controls():
    arms = job.train()
    assert arms == json.loads(job.STATE.read_text())
    assert {r['count'] for r in arms.values()} == {4187}
    assert job.prior(arms, 'broad') == job.prior(arms, 'fixed')
    assert job.prior(arms, 'narrow') == job.prior(arms, 'single')
    p, q = [np.asarray(job.prior(arms, k)['P']) for k in ('broad', 'wrong')]
    np.testing.assert_allclose(np.linalg.eigvalsh(p), np.linalg.eigvalsh(q))
    assert np.linalg.eigvalsh(p)[0] > 0
    assert not np.allclose(p, q)


def test_room_schedule_and_gaps():
    seeds = set()
    for g in job.room.ROOMS:
        batch = list(job.room.jobs(g))
        assert len(batch) == 3 and sum(c[1] is None for c, _ in batch) == 1
        for case, (rec, age) in batch:
            assert case[0]['seed'] == rec['seed'] and .020 <= age*.001 <= .080
            assert age == job.run.study.infer([rec])[0]['local']
            seeds.add(rec['seed'])
    assert sorted(seeds) == list(range(86401, 86413))
    for seed in seeds:
        assert not job.room.missing(0., seed)
        assert all(job.room.missing(t, seed) for t in (.71, .74, .77, .80))


def test_no_gain_from_robustness_alone():
    scores = {k: dict(pair=5, triple=2, all_active=12, target_hits=4, misses=0) for k in job.ROLES}
    scores['broad']['pair'] = scores['fixed']['pair'] = 7
    move = dict(motion=dict(actual=dict(jerk_per_speed=1)), reversals_per_s=1, early=0)
    settle = dict(common=[1], assigned={k: dict(excursion=dict(median=1)) for k in job.ROLES})
    d = score.decide(scores, {k: dict(active=dict(drop_best=3)) for k in job.ROLES},
                     {k: move for k in job.ROLES}, settle)
    assert not d['advance'] and not d['checks']['gain']
    assert d['change']['pair'] == dict(diversity=2, online=0, interaction=0)


def test_replay_and_score_record():
    r = json.loads((job.ROOT/'results.json').read_text())
    for p, h in r['hashes'].items():
        assert score.base.digest(Path(p)) == h
    for k in job.ROLES:
        assert score.audit.full.summary(r['groups'][k]) == r['scores'][k]
        assert all(not t['allowed'] and not t['wrote'] for t in r['waits'][k])
    d = score.decide(*(r[k] for k in ('scores', 'effects', 'motion', 'settle')))
    assert all(r[k] == v for k, v in d.items())
