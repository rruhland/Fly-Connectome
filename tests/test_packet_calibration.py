import numpy as np

from scripts.continual import packet_calibration_archive as source
from scripts.continual.packet_calibration_archive import archive,cal
from scripts.continual.packet_calibration_score import summarize


def test_independent_optical_ridge_and_removal():
    rng = np.random.default_rng(97)
    raw = rng.normal(size=6)
    x = rng.normal(size=(40,14))
    y = rng.normal(size=(40,6))
    fit = cal.Calibration()
    for a,b in zip(x,y,strict=True):
        fit.add((raw,a),raw+cal.SCALE*b)
    fit.add((raw,x[0]),raw+cal.SCALE*y[0],-1)
    design = np.vstack((x[1:],3*np.eye(14)))
    targets = np.vstack((y[1:],np.zeros((14,6))))
    beta = np.linalg.lstsq(design,targets,rcond=None)[0]
    np.testing.assert_allclose(fit.predict((raw,x[0])),raw+cal.SCALE*np.clip(x[0]@beta,-2,2))
    assert fit.n==39


def test_practice_and_public_prefix():
    trials = archive.read(cal.ROOT/'trials.json.gz')
    assert all(archive.digest(k)==v for k,v in trials['pins'].items())
    schedule,n = source.schedules(set())
    assert n==trials['prior']==93
    for r in trials['rows']:
        expected = schedule[r['panel']].pop((r['game'],r['leg']))
        assert all(r[k]==v for k,v in expected.items())
        assert np.array(r['wins']).shape==(3,10)
        u,q = map(np.asarray,(r['rates'],r['q']))
        assert np.all(u[:,:4]==u[:1,:4]) and np.all(q[:,:5]==q[:1,:5])
    assert not any(schedule.values())


def test_native_cost_of_better_optics():
    data = archive.read(cal.ROOT/'results.json')
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    trials = archive.read(cal.ROOT/'trials.json.gz')
    rows = sorted(trials['rows'],key=lambda r:(r['panel'],r['game'],r['leg']))
    assert summarize(rows)==data['stats']['all']
    roles = data['stats']['all']['roles']
    assert roles['online']['error']<.5*roles['rolling']['error']
    assert roles['online']['lost']==2 and roles['online']['stable_lost']==3
    assert roles['online']['stable']<roles['fixed']['stable']
    target, = [r for r in rows if r['id']==5203]
    np.testing.assert_allclose([target['gain'],target['gain_omit']],[.61119856,.59851997])
    assert target['wins']==[[False,True,False,*([True]*6),False]]*3
