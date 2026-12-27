import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts.continual import departure_motion as study, departure_motion_score as score
from scripts.continual import departure_replay as check


def test_no_synthetic_derivatives():
    t = []
    assert not study.lateral(t,dict(samples=[None]),.2).any()
    p = dict(t=.13,y=.012)
    np.testing.assert_allclose(study.lateral(t,dict(samples=[p,p]),.2),[.48,0.,0.])
    q = dict(t=.18,y=.018)
    np.testing.assert_allclose(study.lateral(t,dict(samples=[None,q]),.2),[.72,2/3,0.])
    assert len(t)==2
    assert np.array_equal(study.lateral(t,dict(samples=[dict(t=.5,y=.06)]),.2),
                          study.lateral(t,dict(samples=[]),.2))
    assert len(t)==2


def test_live_readout_against_offline():
    w = np.array(json.loads((study.ROOT/'fit.json').read_bytes())['w'])
    z = []
    g = np.random.default_rng(58)
    for _ in range(10):
        h = g.uniform(-15,9)
        ratio = g.uniform(.4,1.)
        side = g.uniform(-1.5,1.5,3)
        body = g.uniform(-.1,1.2,3)
        gap = g.uniform(-45.,45.,3)
        phase,x = study.features(h,ratio,side)
        k = phase@w.reshape(-1,8)
        value = k[:5]@x+k[5]*np.clip((body-.45)/.32,-1.5,1.5)+k[6]*np.clip(gap/16,-2,2)+k[7]*np.arange(-1.,2.)
        z.append(([h,ratio,side.tolist(),body.tolist(),gap.tolist(),w.tolist()],value))
    js = """const f=require('./scripts/continual/departure_motion.cjs');
    const cases=JSON.parse(require('fs').readFileSync(0));
    console.log(JSON.stringify(cases.map(x=>f.adjust(...x))));"""
    a = json.loads(subprocess.check_output(['node','-e',js],input=json.dumps([x for x,y in z]).encode()))
    np.testing.assert_allclose(a,[y for x,y in z],atol=1e-10,rtol=0)


def test_variants_and_miss_records():
    saved = json.loads(gzip.decompress((study.ROOT/'replay.json.gz').read_bytes()))
    assert check.summarize(saved['screen'])==saved['stats']['screen']
    assert saved['stats']['screen']['learned']['hits']==79
    assert saved['stats']['screen']['carrier']['hits']==83
    for row in saved['screen']:
        for j,third in enumerate(row['third']):
            if third[2]>.076:
                assert third[3]==0 and row['hits'][j]<2
    weights = check.readout(np.ones(study.WIDTH))
    assert np.all(weights[0]==0) and np.all(weights[1]==1)
    assert np.all(weights[2].reshape(-1,8)[:,1:4]==0)
    assert np.all(weights[3].reshape(-1,8)[:,1:4]==-1)


def test_native_receipts():
    for g in range(4):
        data = json.loads((study.ROOT/f'check-{g}.json').read_bytes())
        assert study.src.pins(list(map(Path,data['pins'])))==data['pins']
        rows = score.read(score.sim.path(g,'learned'))
        assert score.verify(rows,'learned')['decisions']==data['proof']['learned']['decisions']
        for mode in ('learned','carrier'):
            assert data['proof'][mode]['reissued']==525
            for item,r in zip(data['rows'],score.read(score.sim.path(g,mode)),strict=True):
                limit = next((t['obs']['now'] for t in r['trace'] if t['stopped']),1e6)
                n = 0
                for h in r['contacts'][1:]:
                    if h['speed']<=.05 or h['rise']<.045 or h['time']>=limit:
                        break
                    n += 1
                assert n==item[mode]['hits']
                if r['level'] is None:
                    assert not item[mode]['active']
