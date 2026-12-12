from pathlib import Path
import numpy as np
from scripts.experimental import tt928_high_handoff as H,tt929_slew_warning as Z,tt930_early_high as F
from scripts.experimental.tt4_transfer_trial import _read,_hash


def pair(m):
    p = _read(m.PLAN)
    s = _read(m.ROOT/'summary.json')
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    assert s['protocol'] == _hash(m.PLAN)
    for i,(c,h) in enumerate(zip(p['cases'],s['files'],strict=True)):
        f = m.ROOT/f'case-{i:02}.json.gz'
        r = _read(f)
        assert _hash(f) == h and r['protocol'] == s['protocol'] and r['case'] == c
        yield i,c,r,s


def test_end_control():
    for i,c,r,s in pair(H):
        assert [v['tick'] for v in r['rows']] == [6,10]
        for j,v in enumerate(r['rows']):
            assert v['feedback']['commands'] == H.digest_json(v['tape'])
            assert [v[k]['legal'] for k in ('plain','feedback')] == s['grades'][i][j]
    assert np.sum(s['grades'],axis=0).tolist() == s['legal'] == [[1,6],[0,1]]


def test_deadlines():
    s = _read(Z.ROOT/'summary.json')
    assert s['protocol'] == _hash(Z.PLAN)
    rows = list(Z.stream())
    for r,z in zip(rows,s['rows'],strict=True):
        for role in ('local','rotate','mean'):
            assert Z.probe(r,rows,np.array(s['slew']),role) == z[role]
    assert sum(r['paid'] for r in rows) == 25
    assert [r['deadline'] for r in s['rows'] if not r['paid']] == [4,7,6,7,3,7,5]
    assert not s['advance']


def test_held_launch():
    for i,c,r,s in pair(F):
        assert c['case']['id'] not in r['ids'] and len(r['ids']) == 6
        assert r['replay']['commands'] == F.digest_json(r['tape'])
        assert r['replay']['legal'] == s['awarded'][i]
    assert s['advance'] and sum(s['awarded']) == 6
