import numpy as np
import pytest

from scripts.experimental import tt1014_gate as G

R = G.R


def test_gate_parity_from_saved_training():
    initial = G.load('trained')
    doc = G._read(R.ROOT/'summary.json')
    test = R.archives(R.TEST, 'mixed')
    assert len(test) == 119
    for (_, f, offered, _, y), previous in zip(test, doc['paths']['carry'], strict=True):
        a = int(initial.choose(f, offered))
        assert a == previous['action']
        initial.observe(f, a, 1-int(y[a]))
    assert G.state(initial) == G.state(G.load('carry'))


def test_unselected_action_is_unchanged_and_success_reduces_risk():
    f = np.ones(11)
    gate = R.Risk()
    gate.observe(f, 0, 1)
    before = G.state(gate)
    assert gate.choose(f, True) and not gate.choose(f, False)
    gate.observe(f, 0, 0)
    assert G.state(gate)['mass'][1] == before['mass'][1]
    assert G.state(gate)['labels'] == before['labels']
    risk = lambda g: f @ np.linalg.solve(g.mass[0], g.labels[0])
    assert risk(gate) < risk(G.restore(before))


def test_fifth_neighbor_ratio_and_invalid_state():
    ratios = G.support()
    optical = G._read(R.SUPPORT/'observations.json.gz')['mixed']
    cutoff = G._read(G.CHECKPOINT)['cutoff']
    assert all(ratios(r['6'][:6]) == r['6-6']/cutoff for r in optical)
    with pytest.raises(ValueError):
        G.restore(dict(mass=[], labels=[]))
