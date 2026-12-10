import numpy as np

from scripts.experimental import tt562_constrained_feedback as A
from scripts.experimental import tt562_rehearsal_course as C


def test_exact_first_cycle_and_continuous_joint_feedback_after_public_turn(monkeypatch):
    class Base:
        def __init__(self, _):
            pass

        def command(self, *_):
            return np.zeros(6)

    monkeypatch.setattr(A.F, 'Player', Base)
    p=np.zeros((3,4));p[0,0]=.055;p[1,1]=.04
    a=A.Actor(p,np.eye(5)[:,:3]);z=A.Actor(np.zeros((3,4)),np.eye(5)[:,:3])
    q=np.zeros(6);s=np.ones(6);lo=-s;hi=s

    def readings(x=.1,y=-.8,vy=-3.):return np.array([x,y,.95,0.,vy,0.])

    for x in (readings(y=-.2,vy=3.),readings(),readings(y=-.7,vy=-2.8),readings(y=-.3,vy=2.8)):
        np.testing.assert_array_equal(a.command(x,q,q,s,lo,hi),z.command(x,q,q,s,lo,hi))
    first=a.command(readings(x=.1),q,q,s,lo,hi)
    second=a.command(readings(x=-.15),q,q,s,lo,hi)
    assert a.first==4 and a.changes==2
    assert first[0]>.04 and second[0]==first[0] and abs(first[1]-second[1])>.01
    assert max(abs(first))<=A.MOTOR_LIMIT and first[-1]==0.


def test_sealed_selection_uses_orthogonal_control_directions_and_disjoint_real_launches():
    p=C.check()
    d=np.asarray(p['prior']['directions']).reshape(4,12)
    np.testing.assert_allclose(d@d.T,np.eye(4),atol=2.e-12)
    assert p['prior']['prior_pairs']=={'TT559':12,'TT561':12}
    all_ids=[int(i) for z in p['new'].values() for i in z['fingerprints']]
    assert len(set(all_ids))==len(all_ids)==124
    old=[v['id'] for group in p['old'].values() for v in group]
    assert len(set(old))==len(old)==24
    assert not set(old)&set(p['prior']['prior_release_ids'])
    assert all(v['n']>=2 for v in p['old']['validation'])
    for k in range(4):
        np.testing.assert_array_equal(C.params(p,f'{k}+'),-C.params(p,f'{k}-'))


def test_separate_old_skill_loss_cannot_be_bought_by_an_exceptional_new_point():
    def row(bank,width,previous,after):
        both=dict(flight='x',paid=True,powered=True)
        return dict(bank=bank,width=width,scores=(previous,after),complete=True,opening=(both,both))

    rows=[row('new',w,3,6)for w in C.W for j in range(8)]
    rows += [row('old',w,6,6)for w in C.W for j in range(6)]
    assert C.admission(C.compare(rows),True)[0]
    rows[-1]=row('old','lateral',6,1)
    rows[0]=row('new','compact',3,100)
    assert not C.admission(C.compare(rows),True)[0]
