import numpy as np
from scripts.continual import tool_view as job


def test_adjacent_and_abstain():
    rgb = np.zeros((288,384,3),np.uint8)
    rgb[80:100,50:80] = [156,0,0]
    rgb[130:,100:] = [100,70,50]
    assert not job.regions(rgb)[2].any()
    assert job.direction([],job.features(rgb))==0.
    rgb[101:120,60:65] = [100,70,50]
    red,largest,local = job.regions(rgb)
    assert red.sum()==600 and not (largest&local).any() and local.sum()==95


def test_verified_rgb_and_cross_scene_measurements():
    d = job._read(job.ROOT/'results.json')
    assert all(job.digest(k)==v for k,v in d['pins'].items())
    bank = job.examples(set())
    assert [[x,v,y] for x,v,y in bank]==d['memory']
    assert not d['passed']
    for i,row in enumerate(d['rows']):
        with np.load(job.h.drops.ROOT/f'first-{i}.npz') as f:
            x = job.features(f['rgb'])
        assert x==row['feature']
        assert {r:job.direction(bank,x,r) for r in job.ROLES}==row['choices']
        a = row['audit']
        assert a['axis_error']<1.e-8 and a['eye_error_mm']<1.e-8
        assert a['drop']['local']['precision']==0 and a['drop']['blade']['recall']==1
        assert all(v['local']['precision']==1 for v in a['table'])
    assert sum(r['correct']['area'] for r in d['rows'])==4
