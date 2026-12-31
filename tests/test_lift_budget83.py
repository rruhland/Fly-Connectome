from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import lift_budget83 as study


def test_tangent_order_and_signed_dense_reconstruction():
    blades=study.blades()
    p=blades["rigid"]
    K=study.prior.kernels()[0]
    sim=study.prior.delivery.sim
    y=study.tangent(p)
    u=np.zeros((6,14,5))
    u[:,:,1:4]=np.vstack([np.eye(3),-np.eye(3)])[:,None]*.01
    court=sim.Court(np.tile(p,(6,1)),np.tile(K,(6,1,1,1)))
    z=court.advance(u)[:,-1,8]
    np.testing.assert_allclose((z[:3]-z[3:])/.02/K[0,:,-1],y,rtol=1e-7,atol=1e-12)
    for name in ("rigid","A","D"):
        p=blades[name]
        rate=study.best(y,K,7)[1]
        targets=study.targets(rate,4)
        a=study.motion(p,K,targets)
        control=np.zeros((1,len(targets),5))
        control[0,:,1:4]=targets
        x=sim.Court(p,K).advance(control,dense=True)[0]
        np.testing.assert_allclose(x[:,:,[0,2,3,4,8,9,10,11,18]],a[:,:,[0,1,2,3,7,8,9,10,11]],rtol=0.,atol=1e-10)


def test_optimum_brute_force():
    for n in (2,3,4):
        grid=np.array([x for x in product(range(-8,9),repeat=n) if sum(x)==0 and
                     max(abs(a-b) for a,b in zip(x,x[1:]+x[:1]))<=4])
        rng=np.random.default_rng(n)
        for _ in range(4):
            w=rng.normal(size=(n,2))
            scores=(grid*w[np.arange(n),(grid>0).astype(int)]).sum(axis=1)
            v,path=study.optimize(w)
            assert np.isclose(v,scores.max())
            assert not path.sum() and max(abs(path-np.roll(path,1)))<=4
    with pytest.raises(ValueError):
        study.optimize(np.ones((11,2)))


def test_cyclic_speed_and_clock():
    blades=study.blades()
    k=study.prior.kernels()[0]
    p=blades["rigid"]
    laws=study.wrist.bodies()
    for n in study.PERIODS:
        score,rates=study.best(study.tangent(p),k,n)
        targets=study.targets(rates,6)
        x=study.motion(p,k,targets)
        measured=x[-1,-1,1:4]-x[-2,-1,1:4]
        np.testing.assert_allclose(score,study.tangent(p)*measured*30.,atol=1e-10)
        y=study.motion(p,k,targets,laws["coupled"])
        times=np.zeros((len(targets),6))
        times[:,1:3]=[.01837,1./30.-.01837]
        times[:,3:]=targets
        expected=study.wrist.replay(laws["coupled"],times)
        np.testing.assert_allclose(y[:,-1,1:4],expected,rtol=0.,atol=1e-8)


def test_restitution_and_exact_captured_results():
    d=json.loads(study.OUT.read_bytes())
    assert study.prior.delivery.pins(map(Path,d["pins"]))==d["pins"]
    with np.load(study.TAPE) as z:
        for period,cycle in d["cycles"].items():
            n=int(period)
            assert cycle["returns"]==study.requirements(n)
            u=cycle["returns"]["speed"]
            for e in study.E:
                v=cycle["returns"]["required"][str(e)]
                assert np.isclose(v-e*(-u-v),u)
            for name,panel in cycle["blades"].items():
                for law,report in panel.items():
                    assert study.measure(z[f"{name}_{n}_{law}"],n)==report
                    assert report["robust"]<=report["peak"]+1.e-8
