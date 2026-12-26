"""Offline review for numeric Ready sessions and public Desk 65 readings."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from . import servo_profile as servo
from .servo_distribution import Distribution, STEP, WINDOW

NOTICE = ('Offline recordings only. No device access. A quiet encoder cannot verify '
          'that the paddle is still. This review cannot determine readiness or safety.')
VERSION = 'joint-review-v1'


def headroom(data):
    """Use the attempt home, recorded physical limits and the 8 degree Ready radius."""
    if data.get('active') is None or 'home' not in data or 'limits' not in data:
        return None
    rows = data['exchanges']
    active = next((r for r in rows if r['sampled']>=data['active']),None)
    if active is None:
        raise ValueError('Missing activation')
    home = np.asarray(data['home'],float)
    bounds = np.asarray(data['limits'],float)
    ref = np.asarray(active['ref'][:5],float)
    if (home.shape!=(5,) or bounds.shape!=(5,2) or ref.shape!=(5,) or
            any(not np.isfinite(a).all() or abs(a).max()>2*np.pi for a in (home,bounds,ref)) or
            np.any(bounds[:,1]<=bounds[:,0])):
        raise ValueError('Expected five joint limits, home and activation reference in radians')
    lo = np.maximum(bounds[:,0],home-np.deg2rad(8))
    hi = np.minimum(bounds[:,1],home+np.deg2rad(8))
    if (lo>home+1.e-8).any() or (hi<home-1.e-8).any():
        raise ValueError('Home outside recorded joint limits')
    room = np.degrees(np.column_stack([ref-lo,hi-ref])[1:4])
    return dict(degrees=room.tolist(),inside=bool((room>=-1.e-6).all()),
                limited=bool((room<34*STEP-1.e-6).any()))


def read(path):
    if path.is_dir() and (path/'readings.csv').exists():
        path = path/'readings.csv'
    if not path.is_dir():
        for name,tape in servo.read(path):
            yield name,tape,None
        return
    previous = None
    for f in sorted(path.glob('*.json')):
        data = json.loads(f.read_bytes())
        tape = servo.native(data)
        if tape:
            t = float(data['active'])
            if not np.isfinite(t) or (previous is not None and t<=previous):
                raise ValueError('Need recordings in order from a single clock session')
            previous = t+tape[-1][0]*.001
        yield f.name,tape,headroom(data)


def restore(saved):
    d = Distribution()
    if saved is not None:
        if not isinstance(saved,dict) or saved.get('version')!=VERSION:
            raise ValueError('Wrong review format')
        d.profile = servo.Profile(saved['profile'])
        h = np.array(saved['history'],float)
        if h.shape!=(len(d.profile.body.rows),3,10) or not 0<len(h)<=WINDOW or not np.isfinite(h).all():
            raise ValueError('Incomplete history')
        d.history = h
    return d


def save(d):
    return dict(version=VERSION,profile=d.profile.save(),history=d.history.tolist())


def evaluate(d,tape):
    t,u,q = map(lambda v:np.array(v,float),zip(*tape,strict=True))
    if (len(t)<2 or t[0]!=0 or not np.isfinite(t).all() or np.any(abs(np.diff(t)-35)>15) or
            any(a.shape!=(len(t),3) or not np.isfinite(a).all() for a in (u,q)) or q[0].any()):
        raise ValueError('Expected 20–50 ms intervals and zero initial relative time and encoders')
    token = servo.signature(tape)
    if token in d.profile.seen:
        raise ValueError('Duplicate motion recording')
    d.reset()
    diffs = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    events,errors,covered,width = [],[],[],[]
    false = opportunities = 0
    prior = None
    for i in range(len(t)):
        if i and 'local' in prior:
            y = (q[i]-q[i-1])/STEP
            median,lo,hi,risk = prior['local']
            errors.extend(abs(median-y)*STEP)
            width.extend((hi-lo)*STEP)
            covered.extend((y>=lo)&(y<=hi))
            for j,prev in enumerate(prior['velocity']):
                if abs(round(prev))<2:
                    continue
                opportunities += 1
                reversal = prev*y[j]<0 and abs(round(y[j]))>=2
                if reversal:
                    events.append(dict(axis=servo.logs.AXES[j],ms=float(t[i]),held=not diffs[i-1].any(),
                                       previous=float(prev*STEP),change=float(y[j]*STEP),
                                       estimated_risk=float(risk[j]),called=bool(risk[j]>=.5)))
                elif risk[j]>=.5:
                    false += 1
        prior = d.tick(u[i],q[i])
    d.profile.seen.add(token)
    def avg(x):
        return float(np.mean(x)) if len(x) else None
    return dict(intervals=len(t)-1,assessed=len(errors)//3,mae=avg(errors),coverage=avg(covered),width=avg(width),
                eligible=opportunities,reversals=events,false=false,
                large_steps=int((abs(diffs).max(1)>8*STEP+.01).sum()),
                far_targets=int((abs(u).max(1)>34*STEP+.01).sum()))


def summary(rows):
    active = [r for r in rows if r.get('intervals')]
    n = sum(r['assessed'] for r in active)
    def mean(key):
        return sum(r[key]*r['assessed'] for r in active if r['assessed'])/n if n else None
    events = [e for r in active for e in r['reversals']]
    return dict(recordings=len(rows),active=len(active),assessed=n,mae=mean('mae'),coverage=mean('coverage'),
                width=mean('width'),reversals=len(events),called=sum(e['called'] for e in events),
                held=sum(e['held'] for e in events),held_called=sum(e['held'] and e['called'] for e in events),
                with_limits=sum(r['room'] is not None for r in active),
                limited=sum(bool(r['room'] and r['room']['limited']) for r in active),
                **{k:sum(r[k] for r in active) for k in ('intervals','false','large_steps','far_targets','eligible')})


def review(path,saved=None):
    d = restore(saved)
    rows = []
    for key,tape,room in read(path):
        row = evaluate(d,tape) if tape else {}
        rows.append(dict(id=key,room=room,**row))
    if not rows:
        raise ValueError('No input files')
    return dict(notice=NOTICE,summary=summary(rows),rows=rows),d


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('recordings',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--save',type=Path)
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        state = json.loads(args.resume.read_bytes()) if args.resume else None
        if args.resume and state is None:
            raise ValueError('Missing review state')
        report,d = review(args.recordings,state)
        if args.save:
            payload = json.dumps(save(d),allow_nan=False)
            with args.save.open('x') as out:
                out.write(payload+'\n')
    except (ValueError,KeyError,IndexError,AttributeError,OSError,TypeError,OverflowError,
            csv.Error,np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report,allow_nan=False))
        return
    s = report['summary']
    print(NOTICE)
    print(s['active'],'active of',s['recordings'],'recordings,',s['assessed'],'of',s['intervals'],'intervals scored')
    if s['assessed']:
        print(f"Mean error {s['mae']:.4f}°, interval coverage {s['coverage']:.1%}, mean width {s['width']:.3f}°")
    print(s['called'],'of',s['reversals'],'abrupt reversals flagged,',s['false'],'false calls')
    print(s['held_called'],'of',s['held'],'reversals during unchanged targets flagged')
    print(s['large_steps'],'steps and',s['far_targets'],'targets beyond simulated pitch range')
    print(s['with_limits'],'records with joint limits,',s['limited'],'with less than full simulated travel at activation')
    for row in report['rows']:
        for event in row.get('reversals',[]):
            kind = 'hold' if event['held'] else 'change'
            status = 'flagged' if event['called'] else 'missed'
            print(f"{row['id']}  {event['ms']:.1f} ms  {event['axis']}  {event['change']:+.3f}°  {kind}  {status}")


if __name__=='__main__':
    main()
