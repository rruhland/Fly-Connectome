import numpy as np

from scripts.continual import response_credit as policy, timing_transfer_score as timing


def test_no_feedback_from_unplayed_arms_or_future():
    x = np.tile([1., 0., 0., 0.], (5, 1))
    visits = []
    def fail(i, k):
        visits.append((i, k))
        return False
    out = policy.play([], [], x, np.arange(5), None, 'cold', fail)
    assert visits == [(i, s['pick']) for i, s in enumerate(out)]
    assert [k for _, k in visits] == [0, 1, 2, 3, 0]
    np.testing.assert_array_equal(out[0]['score'], np.full(4, .5))


def test_reconstruct_old_policy():
    d = policy.load(policy.ROOT/'results.json', set())
    test, _ = policy.read(policy.TRANSFER, set())
    result = policy.evaluate(*(np.array(d[k]) for k in ('train', 'pay', 'test', 'launch', 'rule')),
                             test['outcome'])
    for k, v in result.items():
        assert d[k] == v
    assert d['panels']['unseen']['transfer'] and not d['panels']['unseen']['update']


def test_old_timing_on_new_control():
    rows, prior, x, rule, _ = timing.inputs(set())
    d = timing.load(timing.ROOT/'results.json', set())
    for k, switch in [('separate', False), ('switch', True)]:
        assert timing.grade(rows, prior, x, rule, switch) == d[k]
    assert d['switch']['stats']['lead0']['by_body'][0] == 113
    assert d['switch']['choices']['fixed'] == d['separate']['choices']['fixed']
    assert not d['switch']['transfer']
