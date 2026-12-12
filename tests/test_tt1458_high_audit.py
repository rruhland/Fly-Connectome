import numpy as np

from scripts.experimental import tt1458_high_audit as study


def test_partner_prefers_high_fast_and_rising():
    path = np.array([[0., 0., -.9, 1.16, 0., -4., 1.], [.01, 0., -.94, 1.17, 0., -4., 1.]])
    assert study.M.S.rising(path)
    for key,value in [(3,1.), (5,-3.), (6,-1.), (1,.33)]:
        probe = path.copy()
        probe[:,key] = value
        assert not study.M.S.rising(probe)


def test_all_earned_approaches():
    s = study.census()
    assert s==study._read(study.ROOT/'summary.json')
    assert len(s['early'])==12 and len(s['rows'])==8
    assert len({r['launch'] for r in s['rows']})==8
    assert s['triggers']>=4 and s['losses']>=1 and not s['passed']
