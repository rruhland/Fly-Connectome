import numpy as np

from scripts.experimental import tt568_fixed_lineage as C


def test_an_accepted_motion_never_reopens_other_root_families():
    class Engine:
        def sync(self):return True

    class Mentor:
        def __init__(self):
            self.engine=Engine();self.notes=[];self.searches=0;self.best=None

        def search(self,*_):
            self.searches+=1
            self.notes.append(dict(chosen='different-root' if self.searches>1 else 'demo'))
            self.best=np.stack([np.ones(6)*i/100 for i in range(21)])

        def trial(self,g,**_):
            n=len(g)
            return np.arange(n,dtype=float),np.ones(n,dtype=bool),np.zeros((n,21,17)),None,None

        def transport(self,*_,**__):return None

        def uncertainty(self,g,l):return np.ones(len(g)),l

    a=Mentor();b=C.Lineage(a)
    b(11,None,None,None,None);key=C.uid(a.best)
    b(16,None,None,None,None);b(21,None,None,None,None)
    assert a.searches==1 and C.uid(b.anchor)==key
    np.testing.assert_array_equal(a.best[0],b.anchor[10])


def test_actuator_only_uses_public_inputs_and_zero_residual_is_exact():
    x=np.array([0.,-.7,1.,0.,-4.,.1]);q=np.zeros(6);s=np.ones(6)
    u=np.linspace(-.5,.5,6)
    np.testing.assert_array_equal(C.direct(np.zeros((5,27)),x,q,q,s,-s,s,u,q),u)
    v=C.direct(np.full((5,27),20.),x,q,q,s,-s,s,u,q)
    assert v[-1]==u[-1] and np.max(np.abs(v[:5]))<=.80000001


def test_fit_and_held_physical_starts_are_disjoint_and_width_balanced():
    p=C.check()
    assert len(p['fit'])==8 and len(p['held'])==4
    assert not {c['id'] for c in p['fit']}&{c['id']for c in p['held']}
    for group in (p['fit'],p['held']):
        assert all(sum(q['width']==w and q['paid']==paid for q in group)==len(group)//4
                   for w in C.WIDTHS for paid in (False,True))
