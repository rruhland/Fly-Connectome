from pathlib import Path
import numpy as np
from scripts.experimental import tt1871_wing_support as W, tt1872_lag_gate as G
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_joint_match_requires_one_stroke():
    x = [np.zeros(n) for n in [6,5,5,5]]
    bank = [np.stack([a,a]) for a in x]
    bank[0][1] = 2.
    bank[1][0] = 1.
    assert W.distances(x,bank)==[0.,2.,2.,2.]


def test_history():
    m = W.M
    p = _read(m.PLAN)
    s = _read(m.ROOT/'summary.json')
    assert _hash(m.PLAN)==s['protocol'] and p['bank']==_hash(m.BANK)
    assert not s['passed'] and len(s['rows'])==85
    w,g = [_read(mod.ROOT/'summary.json') for mod in (W,G)]
    for doc in (p,w,g):
        assert all(_hash(Path(f))==h for f,h in doc['pins'].items())
    assert W.grade([r for r in w['rows'] if r['wing']])==w['stats']['wings']
    assert [r['prefix'] for r in s['rows']]==[r['prefix'] for r in g['rows']]
    for label,rows in [('earlier',g['rows'][:46]),('later',g['rows'][46:])]:
        y = np.array([r['legal'] for r in rows])
        use = np.array([r['gap'][-1]>1 for r in rows])
        assert y.sum(0).tolist()==s[label]['legal']
        assert np.where(use[:,None],y,y[:,:1]).sum(0).tolist()==g['stats'][label]['legal']
