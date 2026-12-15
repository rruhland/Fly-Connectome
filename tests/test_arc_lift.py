from types import SimpleNamespace
import numpy as np
from scripts.continual import arc_lift as a, arc_score as s


def test_link_projection_bound():
    arm = SimpleNamespace(coef=np.zeros((13,2)),sign=(1,1))
    arm.coef[[5,7],0] = [.1,.2]
    q = np.zeros((3,5))
    q[:,1] = [0,np.pi/2,-np.pi/2]
    np.testing.assert_allclose(a.deficit(arm,q),[np.hypot(.3,.06)-.3,.06,-.06])


def test_offset_uses_corrected_reach():
    from scripts.experimental.tt1065_rotary_transfer import Arm
    arm = Arm()
    q = np.array([.4,-1.2,-1.55,.6,-1.1])
    delta,advance,shift = a.offset(arm,q,.2,-3.)
    np.testing.assert_allclose(shift,(arm.pose(q+delta)-arm.pose(q))[0])
    assert delta[1]==0 and delta[2]==.5
    assert np.max(abs(delta-a.BEND))<=.25
    assert shift[2]>0 and 0<advance<=2
    np.testing.assert_allclose(advance,min(2.,60*shift[1]/2.64))


def test_reconstruct_earned_shot_scores():
    r = s.report()
    assert r==a._read(a.ROOT/'results.json')
    assert len(r['raised_winners'])==10 and min(r['deficit_wins_mm'])>20
    assert r['total']['win']==[3,4,6,4,5,7]
    assert r['total']['stable']==[0,1,2,1,2,2]
    assert r['shifted_up'][4]==18 and not r['advance']
