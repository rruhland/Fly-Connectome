import numpy as np
from scripts.continual import zero_shift as z,zero_score as score


def test_bounded_reference_preserves_prereaction_and_other_joints():
    u = np.tile([.4,-.4,0.,.8,.1],(32,1))
    limits = np.tile([.08,-1.,1.],(5,1)).T
    w = z.correct(u,np.zeros(5),limits,.06,8)
    np.testing.assert_array_equal(w[:8],u[:8])
    np.testing.assert_array_equal(w[:,[0,1,2,4]],u[:,[0,1,2,4]])
    assert abs(w).max()<=.8
    np.testing.assert_allclose(np.sum(w[:,3])*.08,.94)
    np.testing.assert_array_equal(u,z.correct(u,np.zeros(5),limits,0))


def test_infer_quantized_shift_and_no_hidden_state():
    for i,v in enumerate(z.LEVELS):
        seq = np.linspace(-.31,.12,6)
        assert z.infer(np.column_stack((seq[:-1]+v,seq[1:])))==i


def test_inference_uses_only_selected_observations():
    with np.load(z.DATA) as f:
        d = dict(f)
    ids = np.arange(61,203)
    state = score.stream(ids)
    for role in ('carry','wins','faults'):
        run = score.roll(d,ids,False,role)
        changed = {k:v.copy() for k,v in d.items()}
        mask = np.ones(d['win'].shape,bool)
        mask[ids,state,run[:,0]]=False
        changed['win'][mask]^=True
        changed['readings'][mask]=np.nan
        np.testing.assert_array_equal(score.roll(changed,ids,False,role),run)


def test_checked_comparisons():
    assert score.report()==z.read(z.ROOT/'results.json')
