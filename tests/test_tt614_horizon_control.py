import numpy as np

from scripts.experimental.tt614_horizon_control import Permuted, BASE


def test_rotation_preserves_update_magnitude_and_joint_but_changes_horizon():
    credit = np.arange(25,dtype=float).reshape(5,5)/25
    correct = BASE("carry")
    rotated = Permuted("permuted")
    for event in (True,False):
        correct.update(credit,event)
        rotated.update(credit,event)
        np.testing.assert_allclose(rotated.logits,np.roll(correct.logits,2,axis=0))
        np.testing.assert_allclose(np.linalg.norm(rotated.logits,axis=0),np.linalg.norm(correct.logits,axis=0))
        assert rotated.state()["n"]==correct.state()["n"]
