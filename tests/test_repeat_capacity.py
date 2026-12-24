from copy import deepcopy
import json
import numpy as np
from scripts.continual import repeat_capacity as study


def test_periodic_response_against_forward_dynamics():
    # Integrate an independent tape by the simulator's step knots and
    # its mechanical flex state, spanning both sides of the .96 breakpoint.
    rng=np.random.default_rng(772)
    for n in (6,8,11):
        u=rng.uniform(-.3,.3,(n,3))
        for flex,swap in study.BODIES:
            w=study.plant(flex,swap)
            v=w.rig.blade_gain
            gain=study.room.GAIN[[1,0,2] if swap else [0,1,2]]
            coeff=np.diff(gain/gain[:,-1:],prepend=0.,axis=1).T
            def angle(k):
                return (coeff*u[(k-np.arange(len(coeff)))%n]).sum(axis=0)
            phases=(np.arange(-10,30)+.5)/20
            t,l=study.kernel(n,phases,w,swap)
            for k in range(-240,1):
                start,end=angle(k-1),angle(k)
                velocity=(end-start)@study.room.LEVER*30
                for j in np.where(np.floor(phases-.96)==k)[0]:
                    elapsed=phases[j]-.96-k
                    state=deepcopy(w.flex)
                    state.advance(elapsed/30,velocity)
                    ref=(1-v)*velocity+v*state.speed
                    assert abs(t[j]@u.ravel()-(start+(end-start)*elapsed).sum())<1.e-9
                    assert abs(l[j]@u.ravel()-ref)<1.e-9
                w.flex.advance(1/30,velocity)


def test_constraints_nested_and_scores():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert len(d['records'])==len(study.BODIES)*len(study.PERIODS)*3
    assert study.summarize(d['records'])==d['scores']
    assert list(study.compute(False,False,11))==[r for r in d['records']
                                              if not r['flex'] and not r['swap'] and r['n']==11]
    for exact,window,smooth in zip(*[iter(d['records'])]*3,strict=True):
        for a,b in [(exact,window),(window,smooth)]:
            assert (np.array(a['speeds'])+1e-7>=np.array(b['speeds'])).all()
        assert abs(study.need(exact['n'],exact['least_e'])-max(exact['speeds']))<1e-8
