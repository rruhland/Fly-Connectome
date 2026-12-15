import numpy as np
from scripts.continual import payload as p, payload_score as score


def test_payload_design():
    original,light,heavy,handle = [np.array(p.LOADS[k]) for k in p.LOADS]
    np.testing.assert_allclose([a.sum() for a in [original,light,heavy,handle]],[.115,.085,.16,.16])
    for a in [light,heavy]:
        np.testing.assert_allclose(a/a.sum(),original/original.sum())
    assert handle[0]==original[0]
    old,small,big,grip = [p.read(p.ROOT/f'{k}.json')['settings'] for k in p.LOADS]
    for a in [small,big]:
        np.testing.assert_allclose(a['com'],old['com'])
        np.testing.assert_allclose(np.array(a['inertia'])/a['mass'],np.array(old['inertia'])/old['mass'])
    assert 0.019<grip['com'][2]-big['com'][2]<.021
    assert big['blade']==grip['blade']==small['blade']==old['blade']


def test_public_clock_and_censoring():
    d,_ = score.load('original')
    q,ok = score.sample(d)
    assert ok[0].all()
    k = min(30,int(d['eta'][0])-2)
    np.testing.assert_array_equal(q[0],d['encoder'][0,:,k-1])
    d['approach'][0,0,[0,18]] = [k/60,1]
    d['encoder'][0,1,k-1,2] = np.nan
    assert not score.sample(d)[1][0].any()


def test_contrasts_from_receipts():
    assert score.report()==p.read(p.ROOT/'results.json')
