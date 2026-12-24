import numpy as np

from scripts.continual import reply_effect as reply


def test_crossing_stops_at_first_outbound_packet():
    x = [0., 0., 1., 0., 2., .1]

    def packets():
        yield None
        yield [0., .2, 1., 0., -2., 0.]
        yield [0., -.2, 1., 0., 2., 0.]
        yield x
        raise AssertionError('future observation accessed')

    i, observed = reply.crossing(packets())
    np.testing.assert_array_equal(observed, x)
    assert i == 3 and reply.crossing([]) == (None, None)


def test_outcomes_excluded_until_next_shot_is_resolved():
    d = reply.train.load(reply.ROOT/'results.json.gz', set())
    assert d['n'] == 136 and d['missing'] == 0 and min(r['lead'] for r in d['rows']) > 0
    assert len({(r['i'], *r['key']) for r in d['rows']}) == 136
    assert len({r['i'] for r in d['matched']}) == 21
    assert (d['contrast']['wins'], d['contrast']['losses']) == (2, 5)
    assert not d['passed']
    for k, v in reply.grade(d['rows'], d['matched']).items():
        assert v == d[k]
    for r in d['rows'][:2]:
        np.testing.assert_array_equal(r['predictions']['cold'], reply.predict([], None, None, 'cold'))
