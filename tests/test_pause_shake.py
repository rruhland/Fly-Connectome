"""CL1628. Matched simulation checks and causal, frame-only registration."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual.pause_shake import Register

ROOT = Path('artifacts/cl1628_pause_shake')


def test_known_motion_and_bad_clock():
    cv2 = pytest.importorskip('cv2')
    ref = np.random.default_rng(641).integers(20,235,(480,640,3),np.uint8)
    ref = cv2.GaussianBlur(ref,(5,5),1.)
    register = Register()
    assert register.read(1.,ref)[1]==(0.,0.)
    for i,(x,y) in enumerate([(2.,-1.),(-1.5,1.25),(0.,0.)],2):
        matrix = np.array([[1.,0.,x],[0.,1.,y]])
        moved = cv2.warpAffine(ref,matrix,(640,480),borderMode=cv2.BORDER_REPLICATE)
        corrected,shift,n = register.read(i,moved)
        np.testing.assert_allclose(shift,[x,y],atol=.12,rtol=0)
        assert n>=3
        if i==2:
            np.testing.assert_array_equal(corrected[8:-8,8:-8],ref[8:-8,8:-8])
    with pytest.raises(ValueError,match='ordered'):
        register.read(4.,ref)


def test_uninformative_view_supplies_no_shift():
    pytest.importorskip('cv2')
    view = Register()
    frame = np.full((480,640,3),115,np.uint8)
    view.read(0.,frame)
    original,shift,agreement = view.read(.1,frame)
    assert original is frame and shift is None and not agreement


def test_all_paired_records():
    out = json.loads((ROOT/'results.json').read_bytes())
    for name,digest in out['pins'].items():
        assert sha256(Path(name).read_bytes()).hexdigest()==digest
    assert len(out['records'])==44 and out['paired_frames']==2422
    for r in out['records']:
        for c in ('stationary','shake'):
            for key in ('ready','research'):
                assert r[c]['times'][key]==r[c+'_registered']['times'][key]
        for k in ('full','both'):
            assert r['stationary']['times'][k]==r['shake_registered']['times'][k]
            assert r['stationary']['times'][k]==r['stationary_registered']['times'][k]
        if r['kind']=='abort':
            assert r['shake']['grade']['ready']=='false'
            assert r['shake']['times']['co_occurrence'] is None
    assert out['counts']['shake_registered']['both']['wrong']==5
    assert out['counts']['shake']['both']['wrong']==3
    assert out['counts']['shake_registered']['co_occurrence']['timely']==0


def test_recompute_from_observations():
    pytest.importorskip('cv2')
    from scripts.continual import pause_shake_score as score
    def read(path):
        return json.loads(gzip.decompress(path.read_bytes()))
    data = json.loads((ROOT/'results.json').read_bytes())
    rest = read(ROOT/'completion.json.gz')['rows']
    rows = []
    for g in range(4,8):
        original = read(score.archive.ROOT/f'room-{g}.json.gz')['rows']
        group = read(ROOT/f'room-{g}.json.gz')['rows'] + [
            a for a in rest if a['shake']['raw']['seed']==162600+g]
        assert [p['shake']['raw'] for p in group]==[score.clean(r) for r in original]
        assert all(p['stationary']['registered']==p['stationary']['raw']['features'] for p in group)
        rows.extend(group)
    for key,value in score.report(rows).items():
        assert value==data[key]


def test_lock_between_cues():
    pytest.importorskip('cv2')
    from scripts.continual import pause_shake_score as score
    history = dict(history=[dict(lock=True,gate=dict(read=.25))])
    assert score.stale(history,.1,.4)
    assert not score.stale(history,.3,.4)
    assert score.stale(history,.1,None) is None
