"""CL335. Estimate the transverse distance at the face from an observation prefix."""
from pathlib import Path
from time import process_time
import numpy as np
from . import reach_reserve as later,impact_readout as optics
from .unassisted import policy, motor,digest,_read,_write
from . import unassisted as game

ROOT = Path('artifacts/cl335_contact_warning')
LEADS = ('cue',12,8,4)
RADIUS = .076


def request(actor,arm,h,r):
    f,d = policy.table.forecast(actor,h)
    theta = np.asarray(r['estimate'])
    online = f+d@theta
    aim,rate,clock = policy.request(actor,arm,h,f,online,theta,'empirical',r['sign'])
    assert clock==r['clock']
    return f,online,aim,rate,clock


def refresh(track,prior):
    falling = bounced = False
    last = None
    for i,x in enumerate(track):
        if x is None:
            continue
        if x[4]>=-.85 or x[1]<=motor.cam.PLANE:
            break
        falling |= x[5]<-.2
        bounced |= falling and x[5]>.2
        if bounced:
            last = i,x
    if last is None:
        return prior,None
    i,x = last
    updated = motor.cam.flight(x,True)[0]
    updated[2] += i/60.
    return updated,i


def at_clock(f,clock):
    dt = clock/60-f[2]
    v = f[3:]
    a = -.13*np.linalg.norm(v)*v-[0.,0.,9.81]
    return np.array([f[0],motor.cam.PLANE,f[1]])+dt*(v+.5*dt*a),v+dt*a


def feasible(aim,ref,q,remaining,limits):
    stride,lo,hi = limits[:,:5]
    dr = .8*stride*max(0.,remaining-2.)
    dq = .8*stride*remaining
    near = np.clip(aim,ref-dr,ref+dr)
    return np.clip(np.clip(near,q-dq,q+dq),lo,hi)


def crossing(arm,shift,joints,rate,f,clock):
    pose = arm.pose(joints)[0]
    x,v = at_clock(f,clock)
    n = pose[3:]*np.sign(pose[4])
    diff = x-pose[:3]-shift
    rel = v-60*arm.tangent(joints)[:3]@rate
    dt = np.clip((diff@n-.026)/max(.5,-rel@n),-.05,.05)
    gap = diff+dt*rel
    lateral = gap-n*(gap@n)
    return dict(radius=float(np.linalg.norm(lateral)),lateral=lateral.tolist(),dt=float(dt))


def predict(actor,arm,shift,goal,obs):
    f,online,aim,rate,clock = goal
    i = len(obs)-1
    ref = np.array(obs[-1][3])
    q = np.array(obs[-1][2])
    reachable = feasible(aim,ref,q,clock-i,actor.limits)
    current,t = refresh([v[1] for v in obs],online)
    return dict(tick=i,last=t,motion=float(np.linalg.norm(reachable-aim)),
            forecasts={k:crossing(arm,shift,z,rate,b,clock) for k,z,b in (
                ('requested',aim,online),('frozen',reachable,f),('online',reachable,online),
                ('latest',reachable,current))})


def histories(files):
    for group,root in enumerate((game.ROOT,later.ROOT/'hold')):
        for slot in range(2):
            path = root/f'live-{slot}.json.gz'
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            for g in d['games']:
                p, = g['points']
                for j,r in enumerate(g['requests']):
                    yield group,j,p,r


def summarize(rows,lead,key):
    warn = [r for r in rows if r['decisions'][str(lead)]['forecasts'][key]['radius']>RADIUS]
    found = [r for r in warn if not r['hit']]
    groups = [sum(r['group']==i for r in found) for i in range(2)]
    legal = sum(r['legal'] for r in warn)
    return dict(groups=groups,n=len(found),legal=legal,other=len(warn)-len(found)-legal,
                passed=min(groups)>=2 and len(found)>=5 and legal<=2)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,motor.BANK,optics.gap.DATA}
    files.update(Path(m.__file__) for m in (body,game,motor,motor.path,motor.cam,policy,policy.table,policy.servo))
    arm,actor = body.Arm(),motor.Motor(False)
    with np.load(optics.gap.DATA) as z:
        shift = z['shift']
    rows = []
    for group,leg,p,r in histories(files):
        t = r['tick']
        obs = p['obs'][t:]
        _,x,q,ref = obs[0]
        h = dict(x=x,q=q,ref=ref)
        g = request(actor,arm,h,r)
        u = policy.movement(actor,*g[2:],ref)
        decisions = {}
        for lead in LEADS:
            i = 0 if lead=='cue' else int(g[-1]-lead)
            assert i>=0 and i<len(obs)
            np.testing.assert_array_equal(np.asarray(p['actions'])[t:t+i+1,:5],u[:i+1])
            decisions[str(lead)] = predict(actor,arm,shift,g,obs[:i+1])
        placed = p['placements']['delivered'][leg]
        hit = placed['near_contact'] is not None
        legal = placed['near_landed']
        if hit:
            steps = [e['step'] for e in p['events'] if e['kind']=='contact' and e.get('side')==1 and e['step']>t]
            assert min(steps)>t+decisions['4']['tick']
        rows.append(dict(launch=p['card']['id'],group=group,leg=leg,hit=hit,legal=legal,
                         clock=g[-1],decisions=decisions))
    assert len(rows)==38 and sum(not r['hit'] for r in rows)==7
    stats = {str(l):{k:summarize(rows,l,k) for k in ('requested','frozen','online','latest')} for l in LEADS}
    a,b = stats['8']['latest'],stats['8']['online']
    return dict(cpu=process_time()-start,stats=stats,rows=rows,passed=a['passed'],
          optical_gain=a['n']>b['n'] and a['legal']<=b['legal'],
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    data = report()
    _write(ROOT/'results.json',data)
    print(data['cpu'],data['passed'],data['optical_gain'])
    for lead,g in data['stats'].items():
        print(lead,{k:[s['groups'],s['legal'],s['other']] for k,s in g.items()})
    for r in data['rows']:
        if not r['hit']:
            print(r['launch'],r['leg'],[(d['last'],round(d['forecasts']['latest']['radius']*1000)) for d in r['decisions'].values()])
