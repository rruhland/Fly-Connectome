import numpy as np
from scripts.continual import inverse_evidence as evidence,split_feedback as study


def test_split_has_same_readout_until_new_evidence():
    player = study.test.snapshot.restore()
    q = np.zeros(5)
    for mode in study.ROLES:
        motor = study.Split(player,mode)
        motor.begin(q)
        motor.local.observe(q,q,False)
        motor.model.observe(q,q,False)
        motor.update((14.5,np.zeros(2),np.array([.4,.3,-1.6])))
        np.testing.assert_allclose(motor.read(q),super(study.Split,motor).read(q),atol=1.e-12)
        motor.local.target += .01
        first = 2 if mode=='feedback' else 0
        delta = motor.coefficients(3)-np.linalg.solve(motor.model.gram[3],motor.model.target[3])
        assert np.linalg.norm(delta[first:first+2])>1.e-6
        np.testing.assert_allclose(np.delete(delta,[first,first+1]),0.)


def test_evidence_uses_only_past_action_and_new_label():
    p = study.test.snapshot.restore().model
    q = np.zeros(5)
    for _ in range(2):
        p.observe(q,q,False)
        p.record(np.ones(5)*.07)
    np.testing.assert_allclose(evidence.residual(p,q),-.07)
    p.recent[-1][3] *= 2.
    np.testing.assert_allclose(evidence.residual(p,q),-.07)
