"""CL222. Transfer reference paths in contact-relative coordinates."""
import numpy as np

METRIC = np.array([.08,.065,1.,.95,1.])
POSE_SCALE = np.array([.20,.13,.14,.18,.21])
ROLES = ('replay','time','regress','fixed','learned','optical')
PLANE = -1.53


def cross(x,v,t,y=PLANE):
    """Short post-bounce continuation, signed seconds, relative to the cue."""
    d = (y-x[1])/min(-.3,v[1])
    a = -.13*np.linalg.norm(v)*v-[0.,0.,9.81]
    d = (y-x[1])/min(-.3,v[1]+.5*d*a[1])
    return x+d*(v+.5*d*a),v+d*a,t+d


def key(x,v,t):
    p,w,_ = cross(x,v,t)
    return np.r_[p[0],p[2],w]/METRIC


def optical(cue,estimate):
    """Only camera inputs available at the paid cue."""
    x,z,_,vx,vy,vz = estimate
    return np.array([x,PLANE,z]),np.array([vx,vy,vz]),cue[2]


def sample(r,t):
    a = np.clip(t,0,len(r)-1)
    j = np.minimum(a.astype(int),len(r)-2)
    return r[j]+(a-j)[...,None]*(r[j+1]-r[j])


def command(path,ref,limits):
    stride,lo,hi = limits[:,:5]
    current = ref.copy()
    u = []
    for goal in path:
        step = np.clip((np.clip(goal,lo,hi)-current)/stride,-.8,.8)
        current = np.clip(current+step*stride,lo,hi)
        u.append(step)
    return np.stack(u)


def adapt(source,delta,clock,ref,limits):
    phase = np.arange(1,47)-60*clock
    goals = sample(source['r'],phase)+delta
    return command(goals,ref,limits)


def local_bank(rows):
    keys = np.stack([r['key'] for r in rows])
    pose = np.stack([r['q'] for r in rows])
    for j,r in enumerate(rows):
        dx = keys-r['key']
        dq = pose-r['q']
        dist = (dx*dx).sum(1)+((dq/POSE_SCALE)**2).sum(1)
        neighbors = distinct(rows,dist,18)
        weight = np.exp(-.5*np.minimum(35.,dist[neighbors]/5.))
        a,c = dx[neighbors],dq[neighbors]
        # Relative local regression with shrinkage to the demonstrated pose.
        r['slope'] = np.linalg.solve(a.T@(weight[:,None]*a)+np.eye(5),a.T@(weight[:,None]*c))
        center = c-np.average(c,axis=0,weights=weight)
        covariance = center.T@(weight[:,None]*center)/max(1.,weight.sum())
        r['cov'] = .35*np.diag(POSE_SCALE**2)+.65*covariance
    return rows


def distinct(rows,cost,n):
    seen = set()
    selected = []
    for j in np.argsort(cost,kind='stable'):
        if rows[j]['index'] in seen:
            continue
        seen.add(rows[j]['index'])
        selected.append(j)
        if len(selected)==n:
            break
    return selected


def condition(r,x,v,learned):
    # Translate the demonstrated contact patch and retain the departure direction.
    impulse = r['out']-r['v']
    want = r['out']-v
    unit = lambda z:z/max(.1,np.linalg.norm(z))
    delta = unit(want)-unit(impulse)
    delta -= r['normal']*(delta@r['normal'])
    # Unknown encounter time contributes a shift along the incoming trajectory.
    jac = np.column_stack([r['jac'],np.r_[-v,np.zeros(3)]])
    prior = np.zeros((6,6))
    prior[:5,:5] = r['cov'] if learned else np.diag(POSE_SCALE**2)
    prior[5,5] = .026**2
    noise = np.diag([.026**2]*3+[.055**2]*3)
    change = prior@jac.T@np.linalg.solve(jac@prior@jac.T+noise,np.r_[x-r['x'],delta])
    return change[:5],float(np.clip(change[5],-.05,.05))


def predict(rows,obs,initial,limits,role):
    k = key(*obs)
    distance = np.stack([r['key'] for r in rows])-k
    body = np.stack([r['initial'] for r in rows])-initial
    cost = (distance**2).sum(1)+.15*(body**2).sum(1)+np.array([.60*(not r['stable']) for r in rows])
    ids = distinct(rows,cost,4)
    result = []
    for idx in ids:
        r = rows[idx]
        x,v,t = cross(*obs,r['x'][1])
        clock = t-r['t']
        delta = np.zeros(5)
        if role=='replay':
            clock = 0.
        elif role=='regress':
            delta = (k-r['key'])@r['slope']
        elif role in ('fixed','learned','optical'):
            delta,extra = condition(r,x,v,role!='fixed')
            clock += extra
        delta = np.clip(delta,-1.5*POSE_SCALE,1.5*POSE_SCALE)
        clock = np.clip(clock,-.15,.15)
        result.append((adapt(r,delta,clock,initial[5:],limits),[idx,clock,*delta]))
    return tuple(np.stack(z) for z in zip(*result))
