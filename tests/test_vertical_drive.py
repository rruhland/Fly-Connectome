import numpy as np
from scripts.continual import vertical_drive as job,vertical_drive_score as score


def test_only_target_angles_can_change():
    with np.load(job.DATA) as f:
        z = f['values']
        np.testing.assert_array_equal(z[:,:,5:],np.broadcast_to(z[:,:1,5:],z[:,:,5:].shape))
        assert np.max(abs(f['u']))<=.8


def test_hindsight_counts_a_single_action_per_arrival():
    result = score.report()
    assert job._read(job.ROOT/'results.json')==result
    assert result['advance'] and not result['fixed']
    assert result['groups']['all']['all_nine'][-1]['gain']==[8,11,35]
