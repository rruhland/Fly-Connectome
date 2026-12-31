"""CL1957. Public actuation, transfer gates and responsive paired evidence."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import rally_airtime as motion
from scripts.continual import rally_airtime_fit as fit
from scripts.continual import rally_airtime_score as screen
from scripts.continual import rally_airtime_transfer as transfer
from scripts.continual import rally_airtime_evidence as evidence
from scripts.continual import rally_airtime_report as report
from scripts.continual.rally_airtime_trials import TRIALS, source


@pytest.fixture(scope='module')
def records():
    d = source.read(TRIALS)
    new = source.read(fit.FIT)
    for r, q in zip(d['rows'], new['rows'], strict=True):
        assert (r['i'], r['j']) == (q['i'], q['j'])
        r['branches'].update(q['branches'])
    return d['rows']


@pytest.fixture(scope='module')
def report_data():
    return json.loads(report.RESULTS.read_bytes())


def test_no_change_until_four_writes():
    a = np.diag([.5, .9, 1., 0., 0.])[:, :3]
    drive = motion.Drive(21., a, a*.5)
    tape = np.zeros((46, 5))
    step = np.full(5, .0866667)
    u = drive.write(tape, step, [0., -1., 1.])
    assert not u[:4].any() and not u[25:].any()
    np.testing.assert_equal(u, -drive.write(tape, step, [0., 1., -1.]))
    np.testing.assert_equal(tape, drive.write(tape, step, np.zeros(3)))
    assert abs(u).max() == .8
    assert not tape.any()


def test_opening_only():
    assert transfer.use(0, 5)
    for j, n in ((0, 4), (1, 8), (8, 30)):
        assert not transfer.use(j, n)
        assert transfer.action(dict(j=j, revision=dict(length=n))) == 'base'


def test_no_trade_off_for_height():
    s = dict(lost=[0, 0, 0], intended=7, shared=10, projected=[0, 0, .05], clock=[0, 0, 1.])
    assert screen.clean(s)
    assert not screen.clean(dict(s, intended=6))
    assert not screen.clean(dict(s, lost=[0, 1, 0]))


def test_locked_plan_and_history():
    for plan in (fit.trial, fit, transfer):
        assert source.digest(plan.PLAN) == plan.LOCK
    pairs = source.read(report.pairs.PAIRS)
    assert report.earlier(pairs, set())
    assert pairs['counts'] == dict(same=30, paired=66, not_both_legal=10, no_delivery=2)
    assert report.pairs.deltas(pairs['rows']) == pairs['stats']
    assert len(pairs['rows']) == 66 and pairs['stats']['matched'] == 64


def test_fitted_scale_comes_from_openings(records):
    assert len(records) == 48
    result = screen.review(records)
    assert result['top'] == transfer.CHOSEN
    assert result['measures'] == json.loads(screen.REPORT.read_bytes())['measures']
    entry = result['measures']['opening'][transfer.CHOSEN]
    assert entry['legal'] == [24]*3 and entry['intended'] == 24
    assert result['measures']['next'][transfer.CHOSEN]['lost'] == [2, 1, 1]


def test_common_commands(records):
    for r in records:
        branch = r['branches']
        assert len(branch) == 23
        for b in branch.values():
            assert branch['base']['tape'][:4] == b['tape'][:4]
            assert len(b['grades']) == 3 and np.max(np.abs(b['tape'])) <= .8


def test_transfer_gate_stops():
    held = source.read(transfer.TRANSFER)
    result = transfer.checks(held['rows'])
    assert result['metrics'] == held['metrics']
    assert not result['passed'] and not held['passed']
    assert held['metrics']['opening']['learned']['lost'] == [1, 1, 1]
    assert held['metrics']['next']['learned'] == held['metrics']['next']['base']


def test_time_gate_removes_strongest():
    def row(i, first):
        a = {k: 1. for k in report.TIMES}
        b = dict(a, first=1.+first)
        return dict(i=i, sides=(a, b))

    s = report.clocks([row(0, 2.), row(1, 2.), row(2, 10.), row(3, 4.)])
    assert s['gain']['first'][2] == 3.
    assert s['omit_i'] == 2 and s['without']['first'][2] == 2.
    assert not s['passed']


def test_response_recount(report_data):
    rows = source.read(report.response.OUT)['rows']
    out = report.analyze(rows, source.read(source.PRACTICE)['games'])
    assert out == report_data['physical']['909']
    assert out['gained'] == [16, 17] and out['displaced'] == [20]
    assert out['opponent'] == dict(legal=24, attempts=24, rate=1., fallback=0, matched_target=24)
    assert out['clock']['gain']['first'][2] == 1.
    assert out['clock']['without']['first'][2] == 0.
    assert out['clock']['gain']['lead'][2] < 0.
    assert not out['passed'] and not report_data['passed']


def test_contact_and_plot(report_data):
    rows = source.read(report.response.OUT)['rows']
    games = source.read(source.PRACTICE)['games']
    saved = json.loads(evidence.DETAILS.read_bytes())
    counts = evidence.analyze(report_data['physical']['909'], rows, games)
    assert all(saved[k] == v for k, v in counts.items())
    assert counts['shared_touches'] == 22
    assert -.15 < counts['changes']['ball'][2][1] < -.14
    assert evidence.chart(counts) == evidence.FIGURE.read_text()


def test_pins():
    data = json.loads(evidence.DETAILS.read_bytes())
    assert all(source.digest(Path(k)) == v for k, v in data['pins'].items())
