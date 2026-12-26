import numpy as np

from scripts.continual import drive_swap_score as score
from scripts.continual.drive_swap_score import archive,model,ROOT


def test_swaps_keep_only_displacement_and_clock_from_reach():
    a,b = np.arange(11.),np.arange(11.)+10.
    c = model.combine(a,b)
    np.testing.assert_array_equal(c[:5],a[:5])
    np.testing.assert_array_equal(c[5:10],b[5:10])
    assert c[-1]==a[-1] and c is not a
    rng = np.random.default_rng(1593)
    f = np.array([.1,.9,.5,.2,-3.,1.])
    keys = f+rng.normal(0.,.01,(40,6))
    banks = {i:rng.normal(0.,.03,(40,11)) for i in model.BANKS}
    limits = np.tile([.04,-1.,1.],(5,1)).T
    args = (keys,banks,f,np.zeros(5),limits)
    codes,batch = model.actions(*args)
    for i,k in enumerate(model.ROLES):
        np.testing.assert_array_equal(batch[i],model.issue(*args,k))
        if k[0]==k[1]:
            stock = model.motor.read((keys,banks[k[0]],None),*args[2:])
            np.testing.assert_array_equal(stock,batch[i])


def test_native_prefixes_and_paired_coverage():
    d = archive.read(ROOT/'results.json')
    assert all(archive.digest(k)==h for k,h in d['pins'].items())
    assert d['stats']['all']==score.summarize(d['rows'])
    assert [d['stats'][k]['count'] for k in ('909','914','1102')]==[141,101,109]
    for row in d['rows']:
        assert np.asarray(row['wins']).shape==(3,9) and row['first'][0] is None
        assert row['leg']>0
    assert d['stats']['909']['available']['saved']['n']==0 and not score.passed(d['stats'])


def test_native_evidence_and_delivery():
    from scripts.continual import drive_swap_delivery as delivery
    evidence = archive.read(ROOT/'trials.json.gz')
    result = archive.read(ROOT/'delivery.json')
    for record in (evidence,result):
        assert all(archive.digest(k)==v for k,v in record['pins'].items())
    with np.load(delivery.LIMITS) as f:
        limits = f['limits']
    for i,name in enumerate(('1493','1498'),1):
        group = result['groups'][name]
        saves = [delivery.sample(r,i,limits) for r in evidence['rows']
                 if r['wins'][0][i] and not r['wins'][0][0]]
        assert saves==group['saves']
        assert group['pose']>.05 and group['reference']<1e-15
        assert all(s['pose']>.03 and s['reference']<.001 for s in saves)
