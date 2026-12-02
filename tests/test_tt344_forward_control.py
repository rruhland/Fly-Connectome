import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.experimental import tt344_forward_control as control


def test_transition_alignment_and_paid_gate():
    q=np.tile(np.arange(6.)[:,None]**2/70,(1,5))
    ref=q+.1
    u=np.tile(np.arange(6.)[:,None]/7,(1,5))
    paid=np.array([False,True,True,False,True,True])
    x,y,eligible=control.transition_rows(q,ref,u,np.zeros(5),paid)
    np.testing.assert_allclose(x[:,:,4],u[1:-1]/control.COMMAND_SCALE)
    np.testing.assert_allclose(x[:,:,5],u[:-2]/control.COMMAND_SCALE)
    np.testing.assert_allclose(y,(q[2:]-q[1:-1])/control.DT)
    assert eligible.tolist()==[True,False,False,True]


def test_local_pulse_matrix_equals_same_affine_forward_equation():
    rng=np.random.default_rng(923)
    w=rng.uniform(-.28,.28,(control.LANES,control.FEATURES))
    q,v,r,last,ready=rng.uniform(-.4,.4,(5,control.LANES))
    stride=rng.uniform(.014,.049,control.LANES)
    for h in (1,6,9,12):
        u=rng.uniform(-.55,.55,(h,control.LANES))
        base,coeff=control.response(w,q,v,r,last,ready,stride,h)
        guess=base+np.einsum('lih,hl->li',coeff,u)
        bias,a,b,c,d=control.geometry(w,q,ready)
        qp,vp,rp,prev=(x.copy() for x in (q,v,r,last))
        for uk in u:
            vp=bias+a*vp+b*(rp-qp)+c*uk+d*prev
            qp+=control.DT*vp
            rp+=stride*uk
            prev=uk
        np.testing.assert_allclose(guess,np.stack((qp,vp),axis=1),rtol=0,atol=1.e-14)


def test_multi_tick_optimizer_outputs_feasible_issued_rates_and_command_rails():
    rng=np.random.default_rng(284)
    w=np.zeros((5,control.FEATURES))
    w[:,2]=.65*control.VELOCITY_SCALE
    w[:,3]=4.*control.LAG_SCALE
    w[:,4]=1.9*control.COMMAND_SCALE
    w[:,5]=.7*control.COMMAND_SCALE
    lo=np.full(5,-.5)
    hi=-lo
    stride=np.array([.06,.018,.025,.04,.07])
    ready=np.zeros(5)
    for h in (1,6,9,12):
        q,v=rng.uniform(-.4,.4,(2,5))
        reference=np.array([.49,-.49,0.,.5,-.5])
        target=np.array([2.,-2.,.2,3.,-3.])
        rate=np.array([2.,-2.,.5,5.,-5.])
        history=np.array([.1,-.1,-.8,.8,-.8])
        plan,results=control.select(w,q,v,reference,history,target,rate,ready,stride,lo,hi,h)
        refs=reference+np.cumsum(plan,axis=0)*stride
        assert plan.shape==(h,5) and len(results)==5
        assert np.all(np.abs(plan)<=.8+1.e-12)
        assert np.all((lo-1.e-12<=refs)&(refs<=hi+1.e-12))
        assert plan[0,3]<=1.e-12 and plan[0,4]>=-1.e-12


def test_physical_receipts_and_independent_stop():
    root=Path('artifacts/tt344_endpoint_mpc')
    load=lambda path:json.loads(path.read_text())
    digest=lambda path:sha256(path.read_bytes()).hexdigest()
    plan=load(root/'protocol.json')
    fit=root/'forward-model.npz'
    result=load(root/'retro-results.json')
    assert result['parent']==digest(root/'protocol.json')
    assert result['fit']==digest(fit)
    assert result['assigned']==result['eligibility']==len(plan['retro'])==len(plan['unseen'])==8
    assert {x['id'] for x in plan['unseen']}.isdisjoint(x['id'] for x in plan['train']+plan['retro'])
    m=result['median']['forward_all'];baseline=('all','paid','servo','persist')
    criteria=('axis_rms_rad','axis_rms_rate_rad_s')
    assert not result['accepted'] and not (root/'unseen').exists()
    assert m[criteria[0]]>.9*min(result['median'][k][criteria[0]] for k in baseline)
    assert m[criteria[1]]<=.9*min(result['median'][k][criteria[1]] for k in baseline)
    assert len(result['all_combined_winners'])==5
    cpu=[]
    for item in plan['retro']:
        f=root/'retro'/f'{item["id"]}.json'
        assert digest(f)==result['receipts'][str(item['id'])]
        d=load(f)
        assert len({p['start_native_sha256'] for p in d['roles'].values()})==1
        assert d['roles']['recorded']['metrics']['axis_rms_rad']==0.
        assert d['roles']['recorded']['metrics']['axis_rms_rate_rad_s']==0.
        assert all(x['metrics']['horizon_finished'] for x in d['roles'].values())
        t=d['timing']
        assert t['total_cpu_s']==pytest.approx(t['parent_cpu_s']+t['child_cpu_s'])
        cpu.append(t['total_cpu_s'])
    assert result['cpu']==pytest.approx(sum(cpu))
