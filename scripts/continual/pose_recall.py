"""CL241. Direct nearest demonstration and a learned-body local linear readout."""
import numpy as np

ROLES = ('time','adjust','metric','blind','eight','thirtytwo')
SCALES = np.array([.19,.13,.13,.17,.19,.018])


def project(x,t):
    """Public forecast evaluated at demonstration depths."""
    width,height,clock,vx,vy,vz = x
    v = np.array([vx,vy,vz])
    a = -.13*np.linalg.norm(v)*v-[0.,0.,9.81]
    dt = (t+1.53)/min(-.3,vy)
    dt = (t+1.53)/np.minimum(-.3,vy+.5*dt*a[1])
    u = dt[:,None]
    return [width,-1.53,height]+u*(v+.5*u*a),v+u*a,clock+dt


def differences(bank,f):
    x,v,t = project(f,bank['x'][:,1])
    dv = v-bank['v']
    n = bank['normal']
    turn = -dv+n*(n*dv).sum(1,keepdims=True)
    return np.column_stack((x-bank['x'],turn/bank['impulse'][:,None])),dv,t


def retrieve(bank,f,initial,role):
    """A distance lookup. The joint readout is evaluated only for the selected item."""
    e,dv,t = differences(bank,f)
    dt = t-bank['t']
    raw = np.sum(((f[[0,1,3,4,5]]-bank['forecast'][:,[0,1,3,4,5]])/[.08,.065,1.,.95,1.])**2,axis=1)
    if role in ('time','adjust'):
        cost = raw
    else:
        pose = np.einsum('ij,ijk,ik->i',e,bank['metric'],e)
        cost = .25*raw+.65*pose+.30*np.sum(dv**2,axis=1)
    rate = np.max(abs(bank['goal']-initial[:5]),axis=1)/np.maximum(.05,t)
    cost += 3.*np.maximum(0.,rate-2.6)**2+.05*(dt/.05)**2
    if role!='blind':
        cost += .6*(~bank['stable'])
        cost[~bank['won']] = np.inf
    limit = {'eight':8,'thirtytwo':32}.get(role,103)
    cost[bank['source']>=limit] = np.inf
    j = int(np.argmin(cost))
    if not np.isfinite(cost[j]):
        raise ValueError('empty practice bank')
    delta = np.zeros(6) if role=='time' else bank['readout'][j]@e[j]
    delta = np.clip(delta,-1.5*SCALES,1.5*SCALES)
    return j,bank['goal'][j]+delta[:5],60*(t[j]+delta[5])


def motion(goal,rate,clock,ref,limits,n):
    stride,lo,hi = limits[:,:5]
    current = ref[:5].copy()
    targets = np.clip(goal+np.clip(np.arange(n)[:,None]+3.-clock,-6.,3.)*rate,lo,hi)
    u = np.empty_like(targets)
    for j,x in enumerate(targets):
        u[j] = np.clip((x-current)/stride,-.8,.8)
        current = np.clip(current+u[j]*stride,lo,hi)
    return u


def issue(bank,f,initial,role,n):
    j,goal,clock = retrieve(bank,f,initial,role)
    return motion(goal,bank['rate'][j],clock,initial[5:],bank['limits'],n),j
