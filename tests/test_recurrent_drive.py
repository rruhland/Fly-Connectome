import gzip
import json
import numpy as np

from scripts.continual import recurrent_drive as job


def test_running_rejects_single_axis_change():
    model = job.Body('running')
    model.begin()
    initial = model.profile.model.w.copy()
    model.read(np.zeros(3))
    model.accept(np.full(3,job.STEP))
    model.read(np.zeros(3))
    assert np.array_equal(model.profile.model.w,initial)
    model.accept(np.array([-1,0,1])*job.STEP)
    model.read(np.full(3,job.STEP))
    assert model.profile.updates==1 and not np.array_equal(model.profile.model.w,initial)


def test_snapshot_learns_for_next_attempt():
    model = job.Body('snapshot')
    model.begin()
    w0 = model.read(np.zeros(3))
    model.accept(np.full(3,job.STEP))
    assert model.read(np.ones(3))==w0
    model.begin()
    assert model.read(np.zeros(3))!=w0


def test_replay_consistency():
    d = json.loads(gzip.decompress((job.ROOT/'results.json.gz').read_bytes()))
    for r in d['rows']:
        t = r['table']
        assert t['fixed']['updates']==[0]*3
        for x in t.values():
            assert x['hits']==x['signs'][job.SIGNS.index(r['sign'])]
        if not r['offer']:
            assert t['carry']['logs']==t['reset']['logs']
            assert t['snapshot']['logs']==t['fixed']['logs']
