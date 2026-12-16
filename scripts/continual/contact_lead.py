"""CL357. Audit past interactions and measure advance warning using public inputs."""
from collections import defaultdict
from pathlib import Path
from time import process_time
import numpy as np
from . import packet_age as task,impact_readout as optical
from .packet_age import _read,_write,digest

ROOT = Path('artifacts/cl357_contact_lead')
AGE = 3
ROLES = ('moving','stationary','near')


def histories(files):
    def load(path):
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d.get('pins',{}).items())
        return d
    with np.load(optical.gap.DATA) as z:
        shift = z['shift']
    files.add(optical.gap.DATA)
    games = load(task.data.play.ROOT/'center'/'live-0.json.gz')['games']
    packet = load(task.ROOT/'errors-3.json.gz')
    for i,(g,rows) in enumerate(zip(games,packet['table'],strict=True)):
        for p in g['points']:
            j = p['point_index']
            errors = [r for r in rows if r['point']==j]
            yield 'table',i,j,[r[1:4] for r in p['obs']],shift,0.,p['events'],errors
    for i,rows in enumerate(packet['releases']):
        d = load(task.data.wrist.ROOT/f'case-{i}.json.gz')
        r, = [k for k in d['rows'] if k['role']=='online']
        yield 'wrist',i,0,[k[:3] for k in r['history']],np.zeros(3),d['offset'],r['trial']['events'],rows


def poses(arm,history,shift,offset):
    q = np.asarray([r[1] for r in history])
    q[:,4] += offset
    a = arm.pose(q)
    a[:,:3] += shift
    return a


def geometry(x,pose,prev,age=AGE):
    """Solve the approaching-plane crossing under a local linear blade twist."""
    p,v = x[:3],x[3:]
    a = -.13*np.linalg.norm(v)*v-[0.,0.,9.81]
    dt = age/60.
    gap = p+dt*(v+.5*dt*a)-pose[:3]
    # Normal orientation follows the side from which the ball was approaching.
    face = 1. if (p-pose[:3])@pose[3:]>=0 else -1.
    n = face*pose[3:]
    dp,dn = (pose[:3]-prev[:3])*60.,face*(pose[3:]-prev[3:])*60.
    ds = gap@n-.026
    rates = []
    for moving in (True,False):
        relative = v+dt*a-(dp if moving else 0.)
        change = dn if moving else np.zeros(3)
        closing = -relative@n-gap@change
        # Approximate roots with initial closing speed followed by two refinements.
        at = np.clip(ds/max(.2,closing),0.,.15)
        for _ in range(2):
            gap_t = gap+at*(relative+.5*at*a)
            n_t = n+change*at
            n_t /= np.linalg.norm(n_t)
            speed = -(relative+at*a)@n_t-(gap_t-(gap_t@n_t)*n_t)@change/np.linalg.norm(n+change*at)
            at = np.clip(at+(gap_t@n_t-.026)/max(.2,speed),0.,.15)
        future = gap+at*(relative+.5*at*a)
        normal = n+change*at
        normal /= np.linalg.norm(normal)
        radial = np.linalg.norm(future-(future@normal)*normal)
        rates.append((60*at,radial,closing,ds,abs(future@normal-.026)))
    return np.array(rates),float(np.linalg.norm(gap))


def alarms(z,d):
    return [bool(2<t<=5 and r<=.076 and speed>0 and gap>0 and err<=.010)
            for t,r,speed,gap,err in z]+[d<=.18]


def contacts(kind,events):
    result = []
    for e in events:
        if e['kind']=='contact':
            name = 'arm' if kind=='wrist' or e['side']==1 else 'opponent'
        elif e['kind']=='bounce' and kind=='table':
            name = 'table'
        else:
            continue
        result.append((float(60*e['time']),name))
    return result


def intervals(events,t):
    past = [name for time,name in events if t-AGE+1.e-7<time<=t+1.e-7]
    ahead = [i for i,(time,name) in enumerate(events) if name=='arm' and t+2+1.e-7<time<=t+5+1.e-7]
    recent = any(name=='arm' and t-AGE+1.e-7<time<=t+1.e-7 for time,name in events)
    assert len(ahead)<=1
    return ('+'.join(past) or 'none'),(ahead[0] if ahead else None),recent


def decision(rows):
    arms = {tuple(r['id']) for r in rows if r['id'] is not None}
    target = sum(r['id'] is not None for r in rows)
    result = {}
    for j,role in enumerate(ROLES):
        fired = [r for r in rows if r['alarm'][j]]
        true = [r for r in fired if r['id'] is not None]
        caught = {tuple(r['id']) for r in true}
        result[role] = dict(tp=len(true),fp=len(fired)-len(true),fn=target-len(true),
             precision=len(true)/max(1,len(fired)),recall=len(true)/max(1,target),caught=len(caught),
             first=sum(k[-1]==0 for k in caught),after=sum(r['recent'] and r['id'] is None for r in fired))
    return dict(n=len(rows),events=len(arms),target=target,missing=sum(r['missing'] for r in rows
                if r['id'] is not None),roles=result)


def attribute(rows):
    groups = defaultdict(list)
    for r in rows:
        if 'error' in r:
            groups[r['past']].append(r)
    groups['all'] = sum(groups.values(),[])
    result = {}
    for key,records in groups.items():
        carry,cold,drag = np.asarray([r['error'] for r in records]).T
        result[key] = dict(n=len(records),jumps=sum(r['jump'] for r in records),
                   carry=float(carry.mean()),cold=float(cold.mean()),drag=float(drag.mean()),
                   saved=float(np.sum(drag-carry)))
    return result


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL}
    files.update(Path(k.__file__) for k in (body,task,task.data,task.data.play,task.data.wrist,optical))
    arm = body.Arm()
    groups = defaultdict(list)
    for kind,i,j,h,shift,offset,events,errors in histories(files):
        q = poses(arm,h,shift,offset)
        times = contacts(kind,events)
        relevant = [k for k,(_,name) in enumerate(times) if name=='arm']
        valid = 0
        for t,(r,public) in enumerate(zip(errors,h,strict=True)):
            assert r['t']==t
            x = h[t-AGE][0] if t>=AGE else None
            past,k,recent = intervals(times,t)
            key = [i,j,relevant.index(k)] if k is not None else None
            row = dict(i=i,j=j,t=t,past=past,id=key,recent=recent,missing=x is None,alarm=[False]*3)
            if x is not None:
                z,d = geometry(np.asarray(x),q[t],q[t-1])
                row.update(alarm=alarms(z,d),features=z.tolist(),distance=d)
            if r['status']=='valid':
                valid += 1
                change = np.asarray(public[0][3:])-x[3:]+[0.,0.,9.81*AGE/60]
                row.update(error=[r['error'][task.NAMES.index(m)] for m in ('carry','cold','drag')],
                           jump=bool(np.linalg.norm(change)>.75))
                if kind=='wrist' and valid<=20:
                    groups['first'].append(row)
            groups[kind].append(row)
            if kind=='table' and i>=12:
                groups['late'].append(row)
    scores = {k:decision(g) for k,g in groups.items() if k!='first'}
    contributions = {k:attribute(g) for k,g in groups.items()}
    def ready(name,role):
        d = scores[name]['roles'][role]
        return min(d['precision'],d['recall'])>=.50 and (name!='wrist' or d['first']>=3)
    passed = any(all(ready(k,role) for k in ('late','wrist')) for role in ROLES[:2])
    return dict(scores=scores,contributions=contributions,passed=passed,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}),dict(table=groups['table'],wrist=groups['wrist'])


if __name__=='__main__':
    d,records = report()
    path = ROOT/'rows.json.gz'
    _write(path,records)
    d['pins'][str(path)] = digest(path)
    _write(ROOT/'results.json',d)
    for k,v in d['scores'].items():
        print(k,v)
    for k in ('late','first'):
        print(k,[(key,v['n'],v['jumps'],round(v['saved'],3)) for key,v in d['contributions'][k].items()])
    print(d['cpu'],d['passed'])
