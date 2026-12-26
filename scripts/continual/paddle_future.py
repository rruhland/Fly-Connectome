"""Learn the side image motion of the paddle from saved Ready JSON files."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from . import arm_profile as arm, response_check

PRIOR = Path(__file__).resolve().parents[2]/'artifacts/cl1280_paddle_future/prior.json'
DIM = 30
NOTICE = ('Offline replay only. Predicts image movement 100 ms ahead in vertical pixels. '
          'It cannot verify contact, mechanical vibration, safety or readiness to move.')


def number(x):
    if type(x) not in (float,int) or not np.isfinite(float(x)):
        raise ValueError('Expected a finite number')
    return float(x)


def unpack(record):
    if record.get('version')!=3 or record.get('summary',{}).get('demo'):
        raise ValueError('Use a version 3 Ready drop log, excluding demos')
    if record.get('active') is None:
        return None
    start = number(record['active'])
    reads = []
    for row in record['exchanges']:
        t = number(row['sampled'])-start
        if t<0:
            continue
        if reads and t<=reads[-1][0]:
            raise ValueError('Unordered encoder samples')
        pitch = [number(x) for k in ('q','ref') for x in row[k][1:4]]
        if len(pitch)!=6 or max(map(abs,pitch))>2*np.pi:
            raise ValueError('Expected joint angles and references in radians')
        reads.append((t,np.rad2deg(pitch)))
    if not reads or abs(reads[0][0])>1.e-6:
        raise ValueError('Missing activation reading')
    frames = []
    last = -np.inf
    previous = -np.inf
    for s,m in zip(record['samples'],record['marks'],strict=True):
        now,t = number(s['sampled'])-start,number(s['stamp'])-start
        if t>now+1.e-7 or t<=last or now<previous:
            raise ValueError('Check order and availability of camera stamps')
        last,previous = t,now
        if m[0] is not None:
            y = number(m[0][1])
            if not 0<=y<480:
                raise ValueError('Expected a center on the 480-pixel vertical axis')
            frames.append((now,t,y))
    return reads,frames


class Fit:
    def __init__(self,prior=None):
        self.a = np.eye(DIM)*8
        self.b = np.zeros(DIM) if prior is None else 8*np.array(prior)
        if self.b.shape!=(DIM,) or not np.isfinite(self.b).all():
            raise ValueError('Invalid transfer model')

    def learn(self,x,y):
        x = np.asarray(x)
        self.a += np.outer(x,x)
        self.b += x*y

    def weights(self):
        return np.linalg.solve(self.a,self.b)


def features(past):
    # Two displacement vectors and four changes of both, latest first.
    u = np.array(list(past)[::-1])
    x = np.zeros(DIM)
    x[:6] = u[0]/2
    x[6:6+6*(len(u)-1)] = -np.diff(u,axis=0).ravel()
    return x


class Session:
    def __init__(self,prior):
        self.prior = prior
        self.online = Fit(prior)
        self.cold = Fit()

    def drop(self,record):
        data = unpack(record)
        if data is None:
            return dict(state='inactive',rows=[])
        reads,frames = data
        held = [y for now,t,y in frames if now<=0 and t>=-.30]
        if len(held)<3:
            return dict(state='missing rest view',rows=[])
        origin = float(np.median(held))
        reset = Fit(self.prior)
        queue,history,eye = deque(),deque(maxlen=5),deque(maxlen=2)
        rows = []
        cursor = 0
        def receive(through):
            nonlocal cursor
            while cursor<len(frames) and frames[cursor][0]<=through:
                delivery,stamp,y = frames[cursor]
                cursor += 1
                eye.append((stamp,origin-y))
                while queue and stamp>queue[0]['time']+.118:
                    queue.popleft()
                if queue and stamp>=queue[0]['time']+.082:
                    # One delivered frame can pay at most one outstanding forecast.
                    event = queue.popleft()
                    event.update(visible=origin-y,stamp=stamp,delivery=delivery)
                    for model in (reset,self.online,self.cold):
                        model.learn(event['x'],origin-y)
        last = None
        for now,a in reads:
            receive(now)
            if last is not None and not .02<=now-last<=.05:
                history.clear()
            history.append(a-reads[0][1])
            last = now
            if now>.6:
                break
            if len(history)<2 or now-eye[-1][0]>.10:
                continue
            x = features(history)
            t,y = eye[-1]
            linear = y
            if len(eye)==2:
                t0,y0 = eye[0]
                if .008<=t-t0<=.085:
                    linear += (y-y0)*(now+.1-t)/(t-t0)
            forecast = dict(recent=y,linear=linear,frozen=float(x@self.prior),
                            reset=float(x@reset.weights()),online=float(x@self.online.weights()),
                            cold=float(x@self.cold.weights()))
            row = dict(time=now,x=x.tolist(),forecast=forecast)
            rows.append(row)
            queue.append(row)
        receive(np.inf)
        return dict(state='scored' if any('visible' in r for r in rows) else 'insufficient marks',
                    rows=rows,origin=origin)


def summary(rows):
    scored = [r for r in rows if 'visible' in r]
    error = {k:float(np.mean([abs(r['visible']-r['forecast'][k]) for r in scored]))
             for k in scored[0]['forecast']} if scored else {}
    return dict(issued=len(rows),scored=len(scored),mae=error)


def movement(record,profile):
    """Independent encoder channel. An absent camera label never creates a body label."""
    if record.get('active') is None:
        return dict(state='inactive')
    start = number(record['active'])
    tape = []
    for row in record['exchanges']:
        t = number(row['sampled'])-start
        if t<0:
            continue
        if 'issued' not in row:
            return dict(state='missing commands')
        def pose(key):
            a = np.array([number(x) for x in row[key][1:4]])
            if len(a)!=3 or max(abs(a))>2*np.pi:
                raise ValueError('Expected three pitch axes in radians')
            return a
        q,u,ref = pose('q'),pose('issued'),pose('ref')
        if not tape:
            q0,u0 = q,ref
        elif not np.allclose(previous,ref,rtol=0,atol=1.e-8):
            return dict(state='reference changed between reads')
        previous = u
        tape.append((1000*t,tuple(np.degrees(u-u0)),tuple(np.degrees(q-q0))))
    if len(tape)<2 or tape[0][0]!=0:
        return dict(state='incomplete')
    if any(not 20<=b[0]-a[0]<=50 for a,b in zip(tape,tape[1:])):
        return dict(state='check cadence')
    if arm.fingerprint(tape) in profile.past:
        return dict(state='repeated motion')
    opening = response_check.compare(tape,json.loads(response_check.PRIOR.read_text())['results']['narrow'],5)
    frozen = arm.grade(arm.Profile().follow(tape,learn=False))
    return dict(state='scored',opening=opening,online=arm.grade(profile.follow(tape)),frozen=frozen)


def review(paths):
    model = Session(np.array(json.loads(PRIOR.read_text())))
    output = []
    profile = arm.Profile()
    previous = None
    for path in paths:
        data = json.loads(path.read_bytes())
        active = data.get('active')
        if active is not None:
            stamp = number(active)
            if previous is not None and stamp<=previous:
                raise ValueError('Use unique drops from one session in chronological order')
            previous = stamp
        d = model.drop(data)
        output.append(dict(name=path.name,state=d['state'],motion=movement(data,profile),**summary(d['rows'])))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',type=Path,nargs='+',help='Ready drops folder or ordered version 3 JSON files')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        paths = args.paths
        if len(paths)==1 and paths[0].is_dir():
            paths = sorted(paths[0].glob('*.json'))
        if not paths:
            raise ValueError('No drop logs found')
        out = review(paths)
    except (OSError,ValueError,TypeError,IndexError,KeyError,AttributeError,OverflowError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,drops=out),allow_nan=False))
        return
    print(NOTICE)
    print('Mean absolute error in pixels. Lower is better.')
    print('File                         Scored     Recent     Cold   Frozen    Reset   Online')
    for r in out:
        n = f"{r['scored']}/{r['issued']}"
        text = ' '.join(f"{r['mae'][k]:8.2f}" for k in ('recent','cold','frozen','reset','online')) if r['mae'] else r['state']
        print(f"{r['name']:<26} {n:>8}  {text}")
    print('Next joint increment error in degrees. Opening compares the first five intervals to simulated practice.')
    for r in out:
        m = r['motion']
        if m['state']!='scored':
            print(f"{r['name']:<26} {m['state']}")
            continue
        check = m['opening'] or dict(state='incomplete')
        flag = check['state']+(' ('+check['largest']+')' if check['state']=='different' else '')
        print(f"{r['name']:<26} frozen {m['frozen']['mae']:.3f}   online {m['online']['mae']:.3f}   opening {flag}")


if __name__=='__main__':
    main()
