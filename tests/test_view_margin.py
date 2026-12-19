from types import SimpleNamespace
import numpy as np
import pytest
from scripts.continual import view_margin as job


def test_reports_edges_and_opposite_failures_per_view(monkeypatch,tmp_path):
    def sight(frame):
        code = int(frame[0,0,0])
        if code:
            return SimpleNamespace(center=(code,230.),radius=5.)
    monkeypatch.setattr(job.async_views,'sight',sight)
    for name,vals in [('held',[(120,80),(50,0)]),('empty',[(40,0)])]:
        folder = tmp_path/name
        folder.mkdir()
        for i,v in enumerate(vals):
            frame = np.zeros((2,480,640,3),np.uint8)
            frame[:,0,0,0] = v
            np.save(folder/f'{i}.npy',frame)
    r = job.screen(tmp_path)
    assert not r['clean'] and r['held']['wrist']['suspect']==[1]
    assert r['empty']['external']['suspect']==[0] and not r['empty']['wrist']['suspect']
    assert r['held']['external']['closest']==dict(index=1,edge='left',margin_px=45.)
    assert r['held']['suspect_pairs']==job.view_check.screen(tmp_path)['held']['suspect_pairs']


def test_empty_folder_and_symlink_fail(tmp_path):
    folder = tmp_path/'held'
    folder.mkdir()
    with pytest.raises(ValueError):
        job.screen(tmp_path)
    (folder/'test.npy').symlink_to(tmp_path/'absent.npy')
    with pytest.raises(ValueError):
        job.screen(tmp_path)
