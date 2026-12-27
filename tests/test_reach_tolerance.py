"""CL1920. Decision and independent checks of paired physical controls."""
import json
from xml.etree import ElementTree

import numpy as np

from scripts.continual import reach_tolerance as policy, reach_tolerance_chart as chart
from scripts.continual import reach_tolerance_panel as task, reach_tolerance_score as score


def test_tolerance_sign_boundary_and_absence():
    assert policy.choose(None) == policy.choose(.05) == policy.choose(-.05) == 'timing'
    assert policy.choose(.050001) == policy.choose(-.050001) == 'full'
    assert policy.choose(-.040, .035) == 'full'


def test_shift_only_requested_leg_and_preserve_input():
    for x in (-.25, .2):
        previous = [x, -1., .95, 3.]
        log = []
        change = task.change(lambda card, j: previous, 2, -8, log)
        assert change({}, 0) == previous and not log
        target = change({}, 2)
        assert target[1:] == [-1.01, .95, 2.95]
        assert abs(target[0]) > abs(x) and previous[0] == x
        assert log == [[previous, target]]


def test_skip_short_flight_without_losing_following_read():
    reader = policy.motor.Arrival(-1.53)
    assert policy.valid(reader, [.09, .81, 1.01, -.02, -1.54, .95]) is None
    assert policy.valid(reader, [.09, .61, 1.04, -.02, -4., .5]) is not None


def test_protocol_and_groups():
    data = json.loads(score.OUT.read_bytes())
    assert all(task.digest(k) == v for k, v in data['pins'].items())
    assert score.groups(data['rows']) == data['scores']
    new = [r for r in data['rows'] if r['reserved']]
    assert len(new) == len({(r['i'], r['alt'], r['mm']) for r in new}) == 48
    for r in new:
        assert r['incoming_diff'] < 1.e-9
        assert r['selected'] == policy.choose(r['dx'])
        assert r['results']['adaptive'] == r['results'][r['selected']]


def test_replay_public_recovery_and_pick_for_each_start():
    _, build, held = task.teach(set())
    report = json.loads(score.OUT.read_bytes())
    for i in (2, 4, 8):
        data = task.read(task.ROOT/f'panel_{i}.json.gz')
        assert all(task.digest(k) == v for k, v in data['pins'].items())
        for row in data['rows']:
            if row['mm'] != 19:
                continue
            assert score.verify(row, build, held) in report['rows']


def test_reproducible_chart():
    data = json.loads(score.OUT.read_bytes())
    src = chart.draw(data['rows'])
    assert src == chart.CHART.read_text()
    assert ElementTree.fromstring(src).tag.endswith('svg')


def test_same_movement_windows():
    from scripts.continual import reach_tolerance_motion as movement
    report = json.loads(movement.OUT.read_bytes())
    assert all(task.digest(k) == h for k, h in report['pins'].items())
    assert len({d['measured']['ticks'] for d in report['motion'].values()}) == 1
    assert report['over_mm']['25']['adaptive']['lost'] == 0
