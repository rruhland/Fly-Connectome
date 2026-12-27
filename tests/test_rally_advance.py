"""CL1819. Timing of evidence, continuous ownership of actions and audit invariants."""
import json

import numpy as np
import pytest

from scripts.continual import rally_advance as model, rally_advance_native as play
from scripts.continual import rally_advance_score as score, rally_advance_witness as witness

A = [.02, .18, 1.03, .25, -3.5, -.6]
B = [.03, .10, 1.02, .23, -4.3, -.7]


def test_revision_clock_uses_only_observed_prefix():
    raw, key = model.event([A, B])
    expected = model.camera.cam.flight(B)[0]
    expected[2] += 1/60
    np.testing.assert_allclose(raw, expected, rtol=0, atol=1e-15)
    assert key[-1] == -.5
    late, _ = model.event([None, None, None, A, B])
    assert late[2]-raw[2] == pytest.approx(.05)
    assert model.event([A, A, A, A, A, B]) is None


def test_missing_and_small_revisions():
    for x in ([], [A], [None, B], [A, None], [A, A], [B, A], [A, [*B[:2], .75, *B[3:]]]):
        assert model.event(x) is None


def test_unit_credit_and_masking():
    sample = model.event([A, B])
    memory = model.ErrorMemory()
    raw = sample[0]
    np.testing.assert_array_equal(memory.read(sample), raw)
    memory.write([sample], None)
    memory.write([], raw)
    assert memory.n == 0
    single = model.ErrorMemory()
    label = raw + .3*model.camera.SCALE
    single.write([sample], label)
    memory.write([sample, sample], label)
    assert single.n == memory.n == 1
    np.testing.assert_allclose(memory.gram, single.gram)
    np.testing.assert_allclose(memory.cross, single.cross)
    assert np.all(raw < memory.read(sample)) and np.all(memory.read(sample) < label)


@pytest.mark.parametrize('k', [1, 2, 3, 4])
def test_issued_prefix_and_total_travel(k):
    old = np.zeros((46, 5))
    new = np.linspace(-.18, .15, old.size).reshape(old.shape)
    u = model.resume(old, new, k)
    np.testing.assert_array_equal(u[:k], old[:k])
    np.testing.assert_allclose(u.sum(0), new.sum(0))
    np.testing.assert_array_equal(u[k+4:], new[k+4:])
    assert np.max(abs(model.resume(old, new*100., k))) <= .8


class Reader:
    def __init__(self, leg):
        self.leg = leg
        self.role = 'carry'
        self.optical = model.ErrorMemory()
        self.track = []
        self.commands = np.zeros((46, 5))
        self.entry = {}

    def command(self, x, q, ref):
        self.track.append(x)
        if len(self.track) == 5:
            self.commands = np.full_like(self.commands, .7)
        if len(self.track) == 6:
            self.entry.update(learned_at=5, later=model.event([A, B])[0])
        return self.commands[len(self.track)-1]

    def direct(self, forecast):
        return np.full_like(self.commands, .1)


def test_early_response_survives_ordinary_revision_but_keeps_label():
    reader = Reader(1)
    for k, x in enumerate([A, B, B, B, B, B]):
        cmd = model.command(reader, x, None, None)
        assert cmd[0] == pytest.approx([0, .125, .125, .125, .125, .1][k])
        assert reader.optical.n == int(k == 5)
    assert len(reader.entry['advance']) == 1
    opening = Reader(0)
    for x in [A, B, B, B, B]:
        cmd = model.command(opening, x, None, None)
    assert cmd[0] == .7 and 'advance' not in opening.entry


@pytest.fixture(scope='module')
def report():
    return json.loads(score.RESULT.read_bytes())


def test_scores_and_prefix(report):
    data = play.read(play.OUT)
    n = report['n']
    assert 0 < n <= 24
    assert n == 24 or data['stop'] is not None
    assert report['practice'] == 18
    for role in model.ROLES:
        rows = [r for r in data['rows'] if r['role'] == role][:n]
        assert len(rows) == n
        assert rows[0]['before']['lessons'] == 0
        assert rows[0]['before']['optical'] == report['practice']
        assert all(a['after'] == b['before'] for a, b in zip(rows, rows[1:]))
        s = report['scores'][role]
        updates = s['optics']['learned'] if role == 'carry' else 0
        assert rows[-1]['after']['optical'] == report['practice']+updates
        assert s['total'] == sum(s['scores']) and n == s['complete']
        assert s['median'] == np.median(s['scores'])
        assert [r['first'] for r in rows] == [e['first'] for e in report['effects'][role]['fixed']['rows']]
        for control, detail in report['effects'][role].items():
            assert detail['net'] == s['total']-report['scores'][control]['total']
            assert detail['net'] == detail['direct_gain']-detail['direct_loss']+detail['later']
    assert score.decision(report['scores'], report['effects']) == report['decision']


def test_new_branches_and_witness(report):
    data = play.read(play.OUT)
    proofs = json.loads(witness.PROOFS.read_bytes())
    assert set(proofs['games']) <= set(data['branches'])
    for key, digest in data['branches'].items():
        file = model.ROOT/f'{key}.json.gz'
        assert play.digest(file) == digest
        g = play.read(file)
        play.audit.judge(g)
        if key in proofs['games']:
            parts = proofs['games'][key]
            assert parts[-1]['count']['closing'] == g['returns']
            assert [r['steps'] for r in parts] == [len(p['actions']) for p in g['points']]


def test_exchanges_only_with_matched_actions(report):
    from scripts.continual import rally_advance_placement as placement
    data = json.loads(placement.OUTPUT.read_bytes())
    for row in data['rows']:
        role, i = row['role'], row['i']
        change = report['effects'][role]['fixed']['rows'][i]
        assert change['source'] == row['cause'] and change['delta'] == row['delta']
        assert ('swap' in row) == (row['cause'] == 'scalar')
        if 'swap' in row:
            for actor, trials in row['swap'].items():
                other = 'fixed' if actor == role else role
                for k, player in [('own', actor), ('other', other)]:
                    trial = trials[k]
                    assert trial['full'] == (trial['first'] is None)
                    assert trial['returns'] == (report['scores'][player]['scores'][i]
                                                if trial['full'] else None)
    assert len(data['rows']) == sum(report['effects'][k]['fixed']['changed'] for k in model.ROLES)


def test_plot_includes_every_case(report):
    from xml.etree import ElementTree
    from scripts.continual import rally_advance_chart as chart
    svg = (model.ROOT/'changes.svg').read_text()
    assert svg == chart.render(report)
    assert ElementTree.fromstring(svg).tag.endswith('svg')


def test_first_save_uses_earlier_evidence(report):
    base = play.read(play.reference.path('fixed', 0))['game']
    g = play.read(model.ROOT/'carry-0.json.gz')
    d = play.audit.compare(g, base)
    assert d['matched'] and d['direct'] == 1
    req = g['requests'][d['leg']]
    revision = req['revision']
    event, = revision['advance']
    assert event['k'] == d['first']-req['tick'] == 2
    assert event['k'] < model.camera.K < revision['learned_at']
    assert event['n'] == report['practice']
    label = revision['later'][2]
    assert abs(event['forecast'][2]-label) < abs(req['choice']['f'][2]-label)


def test_original_cutoff_is_a_prefix(report):
    from scripts.continual import rally_advance_finish as extension
    old, full = [play.read(f) for f in (extension.CUTOFF, play.OUT)]
    assert old['stop'] == [23, 'carry', 'launch']
    assert old['rows'] == full['rows'][:len(old['rows'])]
    assert all(full['branches'][k] == v for k, v in old['branches'].items())
    assert report['cutoff']['n'] == 23 and report['n'] == 24
    for role, s in report['scores'].items():
        assert s['scores'][:23] == report['cutoff']['scores'][role]['scores']
    assert report['cutoff']['scores']['raw']['median'] == 7


def test_priority_replays_include_direct_changes(report):
    proof = json.loads(witness.PROOFS.read_bytes())
    assert set(proof['priority']) <= set(proof['games'])
    assert 'frozen-21' in proof['games']
    data = play.read(play.OUT)
    for row in data['rows']:
        effect = report['effects'][row['role']]['fixed']['rows'][row['i']]
        if effect['direct'] and row['source'] in data['branches']:
            assert row['source'] in proof['games']
