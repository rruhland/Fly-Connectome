import numpy as np
from scripts.continual import live_inverse as job,live_inverse_score as audit


def test_condensed_training_and_query():
    bank = job._read(job.BANK)
    assert job.demonstrations()==bank
    rows = bank['rows']
    X,Y = map(np.stack,zip(*rows))
    mean,predict = job.readout(rows)
    assert X.shape==(62,33) and Y.shape==(62,10)
    np.testing.assert_array_equal(mean,Y.mean(0))
    for x in X:
        np.testing.assert_allclose(predict(x),job.fit.estimate(x,X,Y),atol=1.e-12,rtol=0.)


def test_live_matches_captured_reference_policy():
    from scripts.experimental import tt1065_rotary_transfer as body
    player = job.fit.motor.Motor(False)
    arm = body.Arm()
    mean,read = job.readout(job._read(job.BANK)['rows'])
    limits = player.limits
    stride,lo,hi = limits[:,:5]
    for slot in range(4):
        data = job._read(job.fit.ROOT/f'case-{slot}.json.gz')
        base = job._read(job.fit.old.ROOT/f'case-{slot}.json.gz')
        for sample,r,b in zip(job.fit.source.cases(slot,set()),data['rows'],base['rows'],strict=True):
            *_,req,h = sample
            _,f,q,v,t = job.fit.old.forecast.request(player,arm,h,req)
            x = job.key(f,q,v,t,h['ref'],limits,req['sign'])
            np.testing.assert_allclose(x,r['feature'],atol=1.e-12,rtol=0.)
            u = np.array(b['u'][0])
            z = read(x)
            actual = nominal = np.asarray(h['ref'])
            issued = []
            for tick,cmd in enumerate(u):
                nominal,c = job.adjust(nominal,cmd,actual,limits,t,tick,z)
                actual = np.clip(actual+stride*c,lo,hi)
                issued.append(c)
            np.testing.assert_allclose(issued,job.fit.trial.apply(u,h['ref'],limits,t,[z])[0],atol=1.e-12,rtol=0.)


def test_prior_and_active_policies():
    d = job._read(job.ROOT/'results.json')
    assert all(job.digest(k)==v for k,v in d['pins'].items())
    assert d['criteria']==audit.criteria(d['stats'])
    for role,v in d['stats'].items():
        assert v['complete']==24
        assert v['total']==sum(v['scores'])
        assert v['zeros']==v['scores'].count(0)
    for k,v in d['contrasts'].items():
        a,b = k.split('_vs_')
        assert v['delta']==d['stats'][a]['total']-d['stats'][b]['total']
        assert len(v['saved'])-len(v['displaced'])==d['stats'][b]['zeros']-d['stats'][a]['zeros']
