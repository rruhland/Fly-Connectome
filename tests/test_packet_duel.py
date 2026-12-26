import numpy as np

from scripts.continual import packet_duel_score as score
from scripts.continual.packet_duel_score import model,archive,ROOT


def test_ridge_reads_before_the_later_label():
    rng = np.random.default_rng(1576)
    pairs = [(rng.normal(size=6),rng.normal(size=6),rng.normal(size=14),0.) for _ in range(18)]
    labels = rng.normal(size=(len(pairs),6))
    fit = model.Judge()
    assert fit.read(pairs[0])==0.
    for i,(pair,label) in enumerate(zip(pairs,labels,strict=True)):
        x = np.vstack([3.*np.eye(14),*[r[2] for r in pairs[:i]]])
        y = np.r_[np.zeros(14),[model.credit(r,t) for r,t in zip(pairs[:i],labels[:i],strict=True)]]
        expected = pair[2]@np.linalg.lstsq(x,y,rcond=None)[0]
        np.testing.assert_allclose(fit.read(pair),expected,atol=1.e-12)
        fit.write(pair,label)
        assert fit.n==i+1


def test_evidence_availability_and_frame():
    packet = [.1,.1,1.1,.2,-4.,-.6]
    f = model.cal.cam.features(packet)[0]
    assert model.evidence(f,[packet,None,None,None,packet],8) is None
    assert model.evidence(f,[packet,packet,packet,packet,None],8) is None
    pair = model.evidence(f,[packet,None,packet,None,packet],8)
    assert pair[1][2]==f[2]+4/60
    assert pair[2].shape==(14,)
    assert model.credit(pair,f)<0 and model.credit(pair,pair[1])>0


def test_all_direct_choices_and_issued_prefixes():
    data = archive.read(ROOT/'results.json')
    trials = archive.read(ROOT/'trials.json.gz')
    for record in (data,trials):
        assert all(archive.digest(k)==v for k,v in record['pins'].items())
    plan,count = score.schedules(set())
    assert count==data['training']
    compact = []
    for r in sorted(trials['rows'],key=lambda r:(r['panel'],r['game'],r['leg'])):
        assert np.asarray(r['wins']).shape==(3,2)
        u = np.asarray(r['rates'])
        assert u.shape==(2,72,5) and not np.any(u[:,46:])
        np.testing.assert_array_equal(u[0,:4],u[1,:4])
        compact.append(score.compact(r,plan[r['panel']].pop((r['game'],r['leg']))))
    assert not any(plan.values())
    assert compact==data['rows']
    assert data['stats']['all']==score.summarize(compact)
