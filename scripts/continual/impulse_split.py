"""CL342. Native exit diagnostics only. No event data in the player."""
from pathlib import Path
from time import process_time
import numpy as np
from . import contact_warning as cues,active_attribution as newer,exit_audit_score as physics
from .contact_warning import game,later,policy,motor,digest,_read,_write

ROOT = Path('artifacts/cl342_impulse_split')
ROLES = ('actual','magnitude','direction','both')


def angle(x,y):
    v = x@y/(np.linalg.norm(x)*np.linalg.norm(y))
    return float(np.rad2deg(np.arccos(np.clip(v,-1,1))))


def series(files):
    for k,root in enumerate((game.ROOT,later.ROOT/'hold',newer.ROOT/'outbound')):
        for i in range(4 if k==2 else 2):
            path = root/f'live-{i}.json.gz'
            files.add(path)
            data = _read(path)
            assert all(digest(f)==v for f,v in data['pins'].items())
            for g in data['games']:
                p, = g['points']
                assert len(g['requests'])==len(p['placements']['delivered'])
                for j,req in enumerate(g['requests']):
                    yield int(k==2),p,j,req


def diagnose(actor,arm,p,leg,r):
    t = r['tick']
    receipt,x,q,ref = p['obs'][t]
    h = dict(x=x,q=q,ref=ref)
    _,f,aim,rate,clock = cues.request(actor,arm,h,r)
    bank = actor.params
    j,_,_ = motor.path.retrieve(bank,f,np.r_[q,ref],'metric')
    pos,vel,_ = motor.path.project(f,bank['x'][[j],1])
    intended = policy.flight.goal(pos[0],r['sign'],'gravity')-vel[0]
    normal = arm.pose(aim)[0,3:]
    normal *= np.sign(normal[1])
    touch = p['placements']['delivered'][leg]['near_contact']
    if touch is None:
        return None
    events = p['events']
    contact = next(e for e in events if e['kind']=='contact' and e['side']==1 and e['step']>t)
    assert touch['time']==contact['time']
    sep = next((e for e in events if e['kind']=='separation' and e['collider']=='learner_racket'
                and e['time']>=contact['time']),None)
    if sep is None:
        return None
    point = np.array(sep['ball'])
    incoming = np.array(contact['incoming'])
    measured = np.array(sep['velocity'])-incoming
    desired = policy.flight.goal(point,r['sign'],'gravity')-incoming
    scale = np.linalg.norm(desired)/np.linalg.norm(measured)
    velocities = [incoming+u for u in (measured,measured*scale,desired/scale,desired)]
    paid = p['placements']['delivered'][leg]['near_landed']
    return dict(id=p['card']['id'],leg=leg,sign=r['sign'],legal=paid,
                own_half=not paid and p['terminal']['reason']=='own_half',
                failure=None if paid else p['terminal']['reason'],point=point.tolist(),incoming=incoming.tolist(),
                velocities=np.stack(velocities).tolist(),magnitude_ratio=float(1/scale),
                ideal_deg=angle(intended,desired),requested_deg=angle(normal,desired),
                achieved_deg=angle(measured,desired),execution_deg=angle(normal,measured),
                time_error=float(contact['time']*60-t-clock))


def stats(group):
    return dict(n=len(group),legal={k:sum(bool(r['outcomes'][k]) for r in group) for k in ROLES},
        median={k:float(np.median([r[k] for r in group])) for k in
                ('magnitude_ratio','ideal_deg','requested_deg','achieved_deg','execution_deg','time_error')} if group else {})


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    actor,arm = motor.Motor(False),body.Arm()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,motor.BANK}
    files.update(Path(o.__file__) for o in (physics,body,policy,motor,motor.path,cues,policy.flight,policy.table))
    rows = []
    total = hits = 0
    for group,p,j,r in series(files):
        total += 1
        hits += int(p['placements']['delivered'][j]['near_contact'] is not None)
        d = diagnose(actor,arm,p,j,r)
        if d:
            rows.append(dict(d,group=group))
    pos = np.repeat([r['point'] for r in rows],4,axis=0)
    outcomes = physics.flight(pos,np.vstack([r['velocities'] for r in rows])).reshape(-1,4)
    for r,values in zip(rows,outcomes,strict=True):
        r['outcomes'] = dict(zip(ROLES,values.tolist()))
    agreement = sum(bool(r['outcomes']['actual'])==r['legal'] for r in rows)/len(rows)
    groups = []
    for i in (0,1,None):
        group = [r for r in rows if i is None or r['group']==i]
        groups.append(dict(own=stats([r for r in group if r['own_half']]),
                           legal=stats([r for r in group if r['legal']]),
                           faults=stats([r for r in group if not r['legal']])))
    a,b,c = groups
    advance = [k for k,other in (('direction','magnitude'),('magnitude','direction')) if agreement>=.9
               and all(g['own']['legal'][k]>=.5*g['own']['n'] for g in (a,b))
               and c['own']['legal'][k]>=2+c['own']['legal'][other]
               and c['legal']['legal'][k]>=.85*c['legal']['n']]
    return dict(cpu=process_time()-start,agreement=agreement,advance=advance,total=total,hits=hits,
                groups=groups,rows=rows,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['agreement'],d['advance'],d['total'],d['hits'],len(d['rows']))
    for g in d['groups']:
        print(g['own'],g['legal']['legal'])
