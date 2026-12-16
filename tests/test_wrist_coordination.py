import numpy as np
from scripts.continual import wrist_coordination_score as score,motor_support as support


def test_missing_flight_penalty():
    row = score.score(dict(events=[],ticks=45,reason='drop',score=0))
    assert row['first']==row['mean']==.14


def test_transfer_reissue():
    assert score.report()==score._read(score.ROOT/'results.json')


def test_spectral_energy_and_mapping():
    x = np.diag([.5,.4,.3,.2,.1])
    basis,stats = support.spectrum(x)
    np.testing.assert_allclose(support.fraction(x,basis),sum(stats['energy'][-2:]))
    m = np.eye(5)[::-1]
    assert support.error(x,m,m)==0
    assert support.error(x,m,np.eye(5))>0


def test_diagnostic_rebuilt():
    d = support.report()
    expected = support._read(support.ROOT/'results.json')
    for row in (d,expected):
        row.pop('cpu')
    assert d==expected
