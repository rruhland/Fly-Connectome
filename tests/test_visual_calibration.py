import numpy as np
from scripts.continual import visual_calibration as job, visual_calibration_score as score


def test_analog_map_has_no_required_angle_label():
    m = job.Memory()
    m.observe(None,.1)
    m.observe(0.,None)
    assert m.n==0 and m.predict(None)==0.
    m.observe(.2,.13)
    m.observe(.2,.07)
    assert np.isclose(m.predict(.4),.10)
    m.observe(.4,-.10)
    assert np.isclose(m.predict(.3),0.)
    assert np.isclose(m.predict(.35),-.05)
    assert m.predict(.9)==-.24


def test_table_fit_and_receipts():
    d = score.report()
    assert job._read(job.ROOT/'results.json')==d
    assert [d['states'][k]['n'] for k in ('carry','wins','faults')]==[26,23,3]
    assert d['advance'] and not d['both'] and not d['adaptation']
    assert all(row['trials']['carry']['ticks']==240 for row in d['rows'])
    assert d['stats']['carry']['counts']==[11,12,11,12]
    assert d['stats']['signed']['counts']==[2]*4


def test_film_sources():
    film = job._read(job.ROOT/'first-drops.json')
    assert film['frames']==600 and film['roles']==['zero','signed','carry']
    assert all(job.digest(k)==v for k,v in film['pins'].items())
