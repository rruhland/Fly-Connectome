import numpy as np
from scripts.continual import free_roll as method
from scripts.experimental import tt1065_rotary_transfer as body


def test_inverse_recovers_contacts_on_both_sides():
    arm = body.Arm()
    rng = np.random.default_rng(143)
    q = rng.uniform(-1.2,1.2,(64,5))
    side = np.tile([-1.,1.],32)
    p = arm.pose(q)
    axis = body.basis(q,*arm.sign)
    x = p[:,:3]+side[:,None]*method.OFFSET*p[:,3:]+.038*axis[:,:,9]
    center = axis[:,:,:11]@arm.coef[:11,0]
    d = np.einsum('ij,ijk->ik',x-center,axis[:,:,[3,10]])
    # Add lateral in-plane offsets to keep the roots away from tangency.
    n = arm.coef[-2:,1]
    a = q[:,4]+np.arctan2(n[1],n[0])
    d += .03*np.column_stack([-np.sin(a),np.cos(a)])
    i,r,s = method.solve(d,*arm.coef[-2:].T,-2.7,2.8)
    assert set(i[(abs(r-q[i,4])<1e-9)&(s==side[i])])==set(range(len(q)))


def test_pinned_screen():
    result = method._read(method.ROOT/'results.json')
    assert all(method.digest(f)==h for f,h in result['pins'].items())
    hard = [v for v in result['cases'].values() if v['group']=='hard']
    assert len(hard)==7
    assert sum(v['interior']>0 for v in hard)==4
    assert sum(v['rim']>0 for v in hard)==result['hard']==5
