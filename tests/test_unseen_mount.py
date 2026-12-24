import json
import numpy as np
from scripts.continual import unseen_mount_score as audit


def test_gripper_camera_independent_of_tool_normal():
    rig=audit.sim.motor.prior.rig_for('roll',True)[0]
    def view(deg):
        with audit.study.mount(deg,.7):
            w=audit.sim.play.desk.World(rig,79801,'drop')
            f=w.sample(-1.)
            return f.rotation,rig.wrist(f)
    for angle in (-3,3):
        a,b=view(angle)
        original,lens=view(0)
        assert np.allclose(a.T@a,np.eye(3)) and a[1,2]*angle>0
        assert np.allclose(b.eye,lens.eye) and np.allclose(b.axes,lens.axes)
        assert not np.allclose(a,original)


def test_replay_includes_edges():
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    g={int(k):v for k,v in d['groups'].items()}
    assert json.loads(json.dumps(audit.grade(g)))['scores']==d['scores']
    assert all(len(v)==12 for v in g.values())
