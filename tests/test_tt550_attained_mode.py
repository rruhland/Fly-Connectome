import numpy as np

from scripts.experimental import tt550_attained_mode as r


def test_same_preaction_packet_and_correct_model_indices():
    a=r.seal()
    assert a['test_material']==r.TEST_NORM
    m=r.fit()
    f=sorted(r.b.ROOT.glob('held-body-*.json.gz'))[0]
    d=r._read(f)
    q,offset,B,H=r.motor_maps(d['baseline'][0],m)
    assert q.shape==(6,) and offset.shape==(5,)
    assert B.shape==H.shape==(5,5)
    for j in (0,1):
        assert np.array_equal(r.effect((q,offset,B,H),np.zeros(5),j),np.zeros(2))


def test_held_authority_stops_native():
    s=r._read(r.OUT)
    assert s['held_roots']==4 and s['held_actual_alternatives']==29
    assert s['summary']['conditioned']['rms']>s['summary']['constant']['rms']
    assert not s['go_to_native'] and not r.MODEL.exists()
