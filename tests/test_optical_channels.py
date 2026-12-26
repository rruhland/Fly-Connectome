import numpy as np

from scripts.continual import motion_attention, optical_channels as channels
from scripts.continual import optical_channels_score as score, signed_response_archive as archive


def test_deleted_lesson_reproduces_explicit_omission():
    h = channels.History()
    assert h.influential() == (None, 0.)
    events = [([.01, 0., .03], [.01, 0., 0.]),
              ([.02, 0., .02], [.03, .02, .02]),
              ([.02, .03, .01], [.02, .01, -.02])]
    for event in events:
        h.observe(*event)
    j, pairs = h.gains()
    deleted = []
    for i in range(len(events)):
        partial = channels.History()
        for event in events[:i] + events[i+1:]:
            partial.observe(*event)
        deleted.append(partial.full())
    assert j == np.argmax(np.abs(np.array(deleted) - h.full()))
    np.testing.assert_allclose(pairs['omit'], [deleted[j]]*2)
    assert pairs['restore_phase'] == [pairs['omit'][0], h.full()]
    assert pairs['restore_lookup'] == [h.full(), pairs['omit'][0]]
    x, y = np.asarray(events).transpose(1, 0, 2) / channels.SCALE
    for i, part in enumerate((slice(0, 2), slice(2, 3))):
        num = (x[:, part] * y[:, part]).sum()
        denom = 1. + (x[:, part] ** 2).sum()
        np.testing.assert_allclose(pairs['split'][i], np.clip(num / denom, 0., 1.5))


def test_retrieval_and_time_have_separate_inputs():
    rng = np.random.default_rng(1562)
    keys = rng.normal(size=(50, 7))
    keys[:, 2] = rng.uniform(.25, .5, size=len(keys))
    query = keys[0]
    train = keys, rng.uniform(-.7, .7, size=(len(keys), 46, 5))
    expected = motion_attention.recall(*train, query, 'small')
    np.testing.assert_array_equal(channels.retrieve(train, query, query[2]), expected)
    delta = np.full(6, .03)
    tapes = [channels.revise(train, query, expected, delta, .9, lookup, phase)
             for lookup, phase in ((0., 0.), (0., 1.), (1., 0.), (1., 1.))]
    np.testing.assert_array_equal(tapes[0], expected)
    assert np.all(np.array(tapes)[:, :4] == expected[:4])
    assert len({t.tobytes() for t in tapes}) == 4


def test_verified_results_rebuild_without_simulation():
    data = archive.read(channels.ROOT/'trials.json.gz')
    report = archive.read(channels.ROOT/'results.json')
    for result in (data, report):
        assert all(archive.digest(k) == v for k, v in result['pins'].items())
    assert report['example'] == score.measure(data['example'])
    assert {name: detail['stable'] for name, detail in report['example'].items()} == {
        'low': False, 'high': True, 'phase': True, 'lookup': True}
    ids = {5203}
    for name, group in data['groups'].items():
        assert score.panel(group) == report['groups'][name]
        new = {r['id'] for r in group['rows']}
        assert len(new) == 24 and not new & ids
        ids.update(new)
        assert [(r['game'], r['leg']) for r in group['rows']] == sorted(
            (r['game'], r['leg']) for r in group['rows'])
    assert sum(g['eligible'] for g in report['groups'].values()) == 22
