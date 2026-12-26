"""CL1449. Read-only lateral alert falsification on public camera marks."""
import csv
import gzip
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import process_time

from . import desk_landmarks as eye
from .ready_feedback import Vision

ROOT = Path('artifacts/cl1449_edge_bias')
GROUPS = {f'{material}_{mode}':f'cl1442_renew_motion/{material}/{mode}'
          for material in ('cl1434','cl1420') for mode in ('vision','frozen')}
GROUPS.update(repeat='cl1412_steady_grip/repeat', fresh='cl1412_steady_grip/fresh',
              fixed='cl1414_fixed_handle/vision')
CASES = ('raw','minus5','plus5','minus10','plus10','smaller','larger','moving')
EPS = 1e-9


def variants(y,moving):
    return dict(zip(CASES,(y,y-.005,y+.005,y-.010,y+.010,.90*y,1.10*y,moving),strict=True))


def samples(r,errors):
    """Rebuild each sent coordinate independently from available side and wrist marks."""
    det = iter(r['detections'])
    camera = Vision()
    for t in r['trace']:
        obs = t['obs']
        now = obs['now']
        for packet,(stamp,face) in zip(obs['samples'],obs['frames'],strict=True):
            d = next(det)
            assert d['gate']['read']==now and d['gate']['stamp']==stamp and d['face']==face
            assert stamp<=now+EPS
            w,b = d['wrist'],d['ball']
            valid = w and w['ball'] and 0<=now-w['stamp']<=.068
            ok = camera.read(stamp,face,b,valid)
            if packet is None:
                continue
            assert ok and abs(packet['t']-.5-stamp)<EPS
            y = camera.window[-1][1]
            errors.append(abs(y-packet['y']))
            if t['started'] and not t['stopped']:
                moving = None if not face else .020*(b[0]-face[0])/camera.lock[2]
                yield now,y,moving
    assert next(det,None) is None


def grade(points,contacts):
    """Consume (read time, held displacement, moving displacement) in SI units."""
    times = [c['time'] for c in contacts]
    run = []
    for c in contacts[1:]:
        if c['speed']<=.05 or c['rise']<.045:
            break
        run.append(c['time'])
    alerts = {}
    for at,y,moving in points:
        for name,value in variants(y,moving).items():
            if value is None or abs(value)<=.076 or name in alerts:
                continue
            future = [t for t in times if t>at+EPS]
            alerts[name] = dict(at=round(at*1000,3), raw=round(y*1000,4),
                                next_ms=round(1000*(future[0]-at),3) if future else None,
                                hits=sum(t>at+EPS for t in run))
    def margin(ts):
        xs = [abs(y) for at,y,_ in points if ts and ts[-1]>at+EPS]
        return round(1000*(.076-max(xs)),4) if xs else None
    return dict(alerts=alerts, hits=len(run), physical_mm=margin(times), powered_mm=margin(run))


def group(folder,pins):
    errors,shifts,rows = [],[],[]
    waits = active = missing = 0
    for room in range(4):
        path = Path('artifacts')/folder/'local'/f'part-{room}.json.gz'
        raw = path.read_bytes()
        pins[str(path)] = sha256(raw).hexdigest()
        data = json.loads(gzip.decompress(raw))
        assert [r['offer'] for r in data]==list(range(9))
        for r in data:
            points = list(samples(r,errors))
            started = any(t['started'] for t in r['trace'])
            if r['offer']==8:
                waits += started
                continue
            active += started
            missing += sum(m is None for _,_,m in points)
            shifts.extend(1000*abs(m-y) for _,y,m in points if m is not None)
            rows.append(dict(seed=r['seed'],started=started,room=room,**grade(points,r['contacts'])))
    assert max(errors)<EPS
    def summary(name):
        flags = {r['seed']:r['alerts'][name] for r in rows if name in r['alerts']}
        return dict(n=len(flags),later=[s for s,d in flags.items() if d['next_ms'] is not None],
                    powered=[s for s,d in flags.items() if d['hits']],
                    hits=sum(d['hits'] for d in flags.values()))
    def closest(k):
        return min((r[k],r['seed']) for r in rows if r[k] is not None)
    shifts.sort()
    return dict(rows=rows, active=active, triggered_waits=waits, points=len(errors), error=max(errors),
                missing_face=missing, visible=len(shifts), physical=closest('physical_mm'),
                powered=closest('powered_mm'), shifts_mm=[round(v,3) for v in
                (median(shifts),shifts[(95*len(shifts)-1)//100],max(shifts))],
                stats={key:summary(key) for key in CASES})


def desk(pins):
    raw = subprocess.check_output(['git','show',eye.DESK])
    pins[eye.DESK] = sha256(raw).hexdigest()
    rows = list(csv.DictReader(raw.decode().splitlines()))
    result = {}
    for i in range(51,59):
        session = [r for r in rows if int(r['id'])==i and float(r['read_ms'])>=0]
        marks = [eye.Mark(float(r['frame_ms']),float(r['read_ms']),
                          *[float(r[k]) if r[k] else None for k in ('gap_r','dx_r')]) for r in session]
        pair = eye.landmarks(marks)
        second = next((m for m in marks if pair and m.frame==pair['second_ms']),None)
        flags = [(m.read,int(r['point'])) for m,r in zip(marks,session,strict=True)
                 if m.dx is not None and abs(m.dx)>3.8]
        result[i] = dict(second_ms=second.read if second else None,second_dx=second.dx if second else None,
                         marks=sum(m.dx is not None for m in marks),rows=len(marks),
                         first=flags[0][0] if flags else None,
                         first_point=next((t for t,p in flags if p),None))
    return result


def audit():
    files = ['scripts/continual/'+k+'.py' for k in ('edge_bias','ready_feedback','desk_landmarks','flexible_desk')]
    files.extend([ROOT/'PROTOCOL.md','tests/test_edge_bias.py'])
    pins = {str(p):sha256(Path(p).read_bytes()).hexdigest() for p in files}
    groups = {k:group(v,pins) for k,v in GROUPS.items()}
    seeds = [r['seed'] for k in ('cl1434_vision','repeat','fresh','fixed') for r in groups[k]['rows']]
    assert len(set(seeds))==128
    return dict(groups=groups,desk=desk(pins),pins=pins)


if __name__=='__main__':
    start = process_time()
    data = audit()
    for k,g in data['groups'].items():
        print(k,g['physical'],g['powered'],g['shifts_mm'],g['missing_face'],g['visible'])
        print([(v['n'],len(v['later']),len(v['powered']),v['hits']) for v in g['stats'].values()])
    print(data['desk'])
    path = ROOT/'results.json'
    text = json.dumps(data,sort_keys=True,allow_nan=False)+'\n'
    if path.exists():
        assert path.read_text()==text
    else:
        with path.open('x') as f:
            f.write(text)
    print('CPU',round(process_time()-start,3))
