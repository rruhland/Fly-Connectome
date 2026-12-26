import json
import numpy as np
from scripts.continual import lead_cost as trial


def sample():
    return json.loads((trial.spin.ROOT/'cl1434.json').read_text())['rows'][0]


def test_unchanged_including_tail():
    r = sample()
    u = trial.play(r)
    np.testing.assert_array_equal(u[0],r['commands'][0])
    assert not np.diff(u[:,r['length']-1:],axis=1).any()
    for i,(lead,n,d) in enumerate(trial.MENU[1:],1):
        j = r['lock']-lead
        np.testing.assert_array_equal(u[i,:j],u[0,:j])
        assert np.all(u[i,j,1:4]-np.array(r['params'][111:114])==np.clip(d,-7,7))


def test_no_future_angle_or_spin_input():
    r = sample()
    u = trial.play(r)
    r['params'][-4] *= -1
    r['params'][109] = .3
    r['checks'] = None
    np.testing.assert_array_equal(trial.play(r),u)


def test_joint_events_need_same_branch():
    a = np.zeros((3,len(trial.MENU),7))
    a[0,1,0] = a[1,2,0] = 1
    a[:,1,3] = 121
    s = trial.stats([dict(branches=a.tolist())])
    assert s['possible']['lift_and_both']==[0]*4
    assert s['possible']['lift_and_power']==[1]*4
