"""CL1665. Check public learning, projection, retention accounting and stored trials."""
import json
from types import SimpleNamespace
import numpy as np

from scripts.continual import inertial_release as policy
from scripts.continual import inertial_release_extend as extension
from scripts.continual import inertial_release_score as score


def test_fit_matches_batch_and_rigid_does_not_change():
    adaptive = policy.Response('updating')
    fixed = policy.Response('rigid')
    data = np.random.default_rng(1665).normal(size=(30, 5, 3))
    for sample in data:
        adaptive.observe(*sample.T)
        fixed.observe(*sample.T)
    for j, design in enumerate(data.transpose(1, 0, 2)):
        x, y = design[:, :2], design[:, 2]
        expected = np.linalg.solve(x.T@x+.25*np.eye(2), x.T@y+[.25,0.])
        np.testing.assert_allclose(adaptive.read()[j], np.clip(expected,[.03,-.1],[1.5,.9]))
    np.testing.assert_array_equal(fixed.read(), np.tile([1.,0.],(5,1)))


def test_reconstruct_body_memory_without_observing_between_point_reset():
    points = []
    for offset in (.8, -.7):
        points.append(dict(obs=[[False, None, [offset]*5, [offset]*5],
                                [False, None, [offset+.02]*5, [offset+.04]*5]]))
    restored = extension.restore([dict(mode='updating',i=0,points=points)],np.full(5,.1))
    model = policy.Response('updating')
    for _ in points:
        model.observe(np.full(5,.4), np.zeros(5), np.full(5,.2))
    np.testing.assert_allclose(restored['updating'].read(),model.read())
    np.testing.assert_array_equal(restored['rigid'].read(),np.tile([1.,0.],(5,1)))


def test_stationary_against_displacement_preserving_changes():
    rng = np.random.default_rng(66)
    err, delta = rng.uniform(-.1,.1,(2,5))
    v, u = rng.uniform(-.03,.03,(2,2,5))
    model = rng.uniform([.1,0.],[.9,.6],(5,2))
    plan, mix = policy.project(delta, err, v, u, model)
    assert min(mix)==1
    np.testing.assert_allclose(plan.sum(0),delta,atol=1.e-12)

    def objective(writes):
        speed = list(v)
        residual = err
        after = np.vstack([writes,np.zeros((6,5))])
        for command in after:
            residual = residual + command
            speed.append(model[:,0]*residual + model[:,1]*speed[-1])
            residual = residual-speed[-1]
        return (np.sum(np.diff(speed, n=2, axis=0)**2)
                + .1*np.sum(np.diff(np.vstack([u,after]), n=2, axis=0)**2)
                + .005*np.sum(writes**2))

    change = rng.normal(0.,.01, plan.shape)
    change -= change.mean(0)
    np.testing.assert_allclose(objective(plan+change), objective(plan-change), atol=1.e-12, rtol=0.)
    assert objective(plan)<objective(plan+change)


def test_large_travel_bounded_and_finishes_at_goal():
    limits = np.array([[.08]*5, [-1.]*5, [1.]*5])
    ref = np.array([1.,-.99,.2,.8,-1.])
    target = -ref
    model = policy.Response('rigid').read()
    u, mix, _ = policy.release(ref-.1, ref, target, np.zeros((2,5)), np.zeros((2,5)), model, limits)
    assert min(mix)<1 and np.max(abs(u))<=.8
    path = ref+limits[0]*np.cumsum(u,axis=0)
    assert np.max(abs(path))<=1.+1.e-12
    np.testing.assert_allclose(path[-1],target,atol=1.e-12)


def test_return_only_overrides_recovery_and_new_cue_interrupts_it():
    class Agent:
        def __init__(self):
            limits = np.array([[.1]*5, [-1.]*5, [1.]*5])
            self.player = SimpleNamespace(bank=SimpleNamespace(limits=limits))
            self.requests = [dict(recovery=1)]
            self.phase = 0

        def point(self):
            self.initial = np.zeros(5)

        def step(self, receipt, x, q, ref):
            self.recovering = self.phase==1
            self.phase += 1
            return np.full(5,.25)

    player = policy.Player(Agent(),policy.Response('updating'))
    player.point()
    inputs = (False,None,np.zeros(5),np.full(5,.04))
    first, recovery, next_cue = [player.step(*inputs) for _ in range(3)]
    np.testing.assert_array_equal(first,np.full(5,.25))
    assert not np.array_equal(first,recovery)
    np.testing.assert_array_equal(first,next_cue)
    assert len(player.log)==1 and player.log[0]['tick']==1


def test_no_credit_for_serve_and_removal_of_big_gain():
    result = score.credit([4,1,5,14], [15,0,5,12])
    assert result==dict(gained=11, lost=3, kept=21, longer=1, shorter=2, net=8,
                        without_best=-3, lost_opening=1)
    g = dict(complete=True, returns=2, points=[])
    for opener, winner, reason in ((0,1,'opponent_miss'),(1,-1,'arm_fault')):
        sides = [1,-1,1]+([-1] if winner<0 else [])
        g['points'].append(dict(opening_count=opener, closing_count=opener+1, reason=reason,
            terminal=dict(winner=winner,reason='out'),offers=sides.count(-1),
            events=[dict(kind='legal_return',side=s) for s in sides],
            placements=dict(requested=[],delivered=[dict(near_contact=None)])))
    summary = score.judge(g)
    assert (summary['awards'],summary['offers'],summary['partner_faults'])==(2,3,1)


def test_stored_controls_and_physical_counts():
    digest = score.scoring.digest
    assert digest(policy.ROOT/'PROTOCOL.md')==policy.LOCK
    assert digest(policy.ROOT/'EXTENSION.md')==extension.LOCK
    assert digest(policy.__file__)==score.native.MOTOR
    assert digest(score.native.__file__)==extension.PREVIOUS
    result = json.loads((policy.ROOT/'results.json').read_text())
    assert all(digest(k)==v for k,v in result['pins'].items())
    rows = result['rows']
    assert score.panel(rows[:12])==result['panels']['initial']
    assert score.panel(rows[12:])==result['panels']['extension']
    assert score.panel(rows)==result['panels']['pooled']
    for row in rows:
        for role in policy.MODES:
            r = row['results'][role]
            assert r['change']==row['recovery']
            assert r['landing_shifts'][0]==0.
            assert r['offers']==r['awards']+1
    assert all(r['results'][k]['replayed'] for r in rows[:12] for k in policy.MODES)


def test_completion_preserves_registered_cutoff_and_fills_all_roles():
    root = policy.ROOT
    cutoff = json.loads((root/'results.json').read_text())
    full = json.loads((root/'full.json').read_text())
    rows = full['rows']
    assert len(rows)==24 and not full['unmatched']
    assert rows[:len(cutoff['rows'])]==cutoff['rows']
    assert all(score.scoring.digest(p)==v for p,v in full['pins'].items())
    assert score.panel(rows)==full['panels']['pooled']
    for r in rows:
        for role in policy.MODES:
            record = r['results'][role]
            assert record['change']==r['recovery']
            assert record['landing_shifts'][0]==0.


def test_separate_native_witness():
    root = policy.ROOT
    witness = json.loads((root/'witness.json').read_text())
    assert all(score.scoring.digest(p)==v for p,v in witness['pins'].items())
    row, = [r for r in score.read(root/'extension.json.gz')['rows']
            if (r['mode'],r['i'])==(witness['mode'],witness['i'])]
    row['proof'] = witness['proof']
    assert score.judge(row)['awards']==30
