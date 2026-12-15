import numpy as np
from scripts.continual import isolated_writes_score as study


def test_source_choices_and_batched_probes():
    job = study.job
    rng = np.random.default_rng(195)
    p = rng.uniform(.1,.9,(4,12,7,7))
    q = p*rng.uniform(-.9,.9,p.shape)
    image = rng.uniform(-1.7,1.7,(5,12))
    cal = np.zeros(image.shape,dtype=int)
    ids = np.array([3,5])
    def read(i,slot,a,g):
        return (a>2),(a>3)
    a,y,b = job.learn((p,q),image,ids,2,1,read)
    np.testing.assert_array_equal(y[:,:,0],a>2)
    probes = job.probe((p,q),image,cal,ids,3,-1,b)
    for i in range(2):
        for j in range(4):
            for k,s in enumerate(ids):
                act = job.agent.decide('full',b[i,j],p[:,s],q[:,s],image[3,s],-1)
                np.testing.assert_array_equal(probes[i,j,:,k],job.MOVES[act]+3)


def test_counts_include_all_source_schedules():
    r = study.report()
    assert r==study._read(study.ROOT/'results.json')
    assert all(r['passed'].values())
    for v in r['panels'].values():
        s = v['opposite']
        assert sum(z['source_observations'] for z in s.values())==4*23*32
        assert s['fault']['roles']['full']==s['fault']['roles']['binary']
