import json
from pathlib import Path

import pytest

from scripts.continual.posture_evidence import Alignment
from scripts.continual import posture_evidence_score as scan


def test_complementary_views_and_slew():
    m = Alignment()
    x = dict(command=0., encoder=0., blade=None, vertical=.5, anchor=2.)
    m.update(x)
    assert m.read(3.)['support'] == 0
    m.update(dict(x, blade=5., vertical=None))
    assert m.read(-4.) == pytest.approx(dict(aim=-1.5, gain=1., goal=2.5**3/6.45, support=1, shift=.8))
    assert m.read(+4.)['shift'] == 1.5


def test_freeze_evidence_and_reverse():
    x = dict(command=-2., encoder=-2., blade=.5, vertical=-.1, anchor=2.)
    a, b = Alignment('once'), Alignment('reverse')
    for m in (a, b):
        m.update(x)
    assert a.read(2.)['shift'] == -b.read(2.)['shift']
    a.update(dict(x, command=30., vertical=30.))
    assert a.degree2 == 5 and a.vertical == [-.1]
    assert a.read(-3.)['aim'] == pytest.approx(-2.4)


def test_source_projection_and_prior_only():
    result = json.loads((scan.ROOT/'results.json').read_bytes())
    assert scan.src.pins(list(map(Path, result['pins']))) == result['pins']
    prior = scan.read(scan.prior.path(1, 'prior'))
    exact = scan.sequence(prior)
    assert result['data']['earlier']['groups'][1] == exact
    prior[1]['leveling'] = dict(prior[1]['leveling'], angle=40.)
    assert scan.sequence(prior)[1]['shift'] == exact[1]['shift']
    assert scan.sequence(prior)[2]['shift'] != exact[2]['shift']
