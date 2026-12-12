import numpy as np
from scripts.experimental import tt1572_early_speed as E
from scripts.experimental.tt4_transfer_trial import _read

M, R = E.M, E.R


def test_crossing_on_constant_inbound_ray_series():
    eye = [-.7,-2.58,1.88]
    q = list(M.HOME)
    blade = M.T.C.A.Arm().pose(np.array(q))[0]
    history = []
    for t in range(24):
        ray = [blade[0]-eye[0],blade[1]+.026+(16.5-t)*.03-eye[1],-.7]
        history.append(dict(ray=ray if t<14 else None, wrist=None, q=q))
    v = R.observe(history,eye)
    assert v['wrist']==0
    np.testing.assert_allclose(v['tick'],16.5)
    np.testing.assert_allclose(v['speed'],[0.,0.],atol=1e-12)


def test_transfer_and_partial_readout():
    early = E.analyze()
    assert early==_read(M.ROOT/'early.json')
    full = _read(M.ROOT/'summary.json')
    train = [r for r in full['rows'] if r['job']['role']=='fit']
    held = [r for r in full['rows'] if r['job']['role']=='test']
    assert len(train)==4 and len(held)==len(early['rows'])==8
    for k in ('phase','index'):
        assert not {r['job'][k] for r in train}.intersection(r['job'][k] for r in held)
    assert not full['passed']
    assert full['mean_mps']['fit']<full['mean_mps']['requested']
    assert early['average_mps']['fit']>early['average_mps']['requested']
    assert all(r['lead_ms']>75 for r in early['rows'])


def test_corrected_hardware_and_contact_receipts():
    for i in range(12):
        z = _read(M.ROOT/f'trial-{i}.json.gz')
        assert z['samples']==len(z['history'])*8
        assert z['physical']==dict(M.T.audit(z['events']),
             velocity=z['physical']['velocity'], onset_tick=z['physical']['onset_tick'])
        assert z['physical']['offset_xz_mm']<40
        assert z['hardware']['blade_grip_m']>.0025
