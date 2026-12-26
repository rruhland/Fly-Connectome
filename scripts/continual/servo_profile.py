"""Portable pitch-motion memory. Offline logs only, no camera or device access."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import hold_forecast as logs
from .servo_state import Body,LIMIT,LABELS

VERSION = 'motion-history-1'
NOTICE = 'Recorded movement only. No hardware control or readiness decision.'
PRIOR = Path(__file__).with_name('table.json')
if not PRIOR.is_file():
    PRIOR = Path(__file__).resolve().parents[2]/'artifacts/cl952_body_recheck/priors.json'


def signature(tape):
    return sha256(np.ascontiguousarray([[t,*u,*q] for t,u,q in tape],dtype='<f8').tobytes()).hexdigest()


class Profile:
    def __init__(self,saved=None):
        self.body = Body(json.loads(PRIOR.read_text())['broad'])
        self.seen = set()
        if saved is None:
            return
        if saved['version']!=VERSION:
            raise ValueError('Unsupported motion memory version')
        self.seen = set(saved['seen'])
        if any(not isinstance(k,str) or len(k)!=64 for k in self.seen):
            raise ValueError('Invalid motion identifiers')
        def array(values,shape):
            x = np.asarray(values,float)
            if x.shape!=shape or not np.isfinite(x).all():
                raise ValueError('Invalid motion memory')
            return x
        n = len(saved['rows'])
        if not 0<n<=LIMIT:
            raise ValueError('Invalid history size')
        b = self.body
        b.rows = array(saved['rows'],(n,3,13))
        b.states = array(saved['states'],(n,3,4))
        b.loss = array(saved['loss'],(len(LABELS),3))
        for name in ('linear','response'):
            model = getattr(b,name)
            model.w = array(saved[name]['w'],model.w.shape)
            model.P = array(saved[name]['P'],model.P.shape)
            if (not np.allclose(model.P,model.P.T,atol=1.e-7) or np.linalg.eigvalsh(model.P).min() < -1.e-7):
                raise ValueError('Invalid covariance')

    def save(self):
        b = self.body
        if not self.seen:
            raise ValueError('No movement available')
        d = dict(version=VERSION,seen=sorted(self.seen),loss=b.loss.tolist(),
                 states=b.states.tolist(),rows=b.rows.tolist())
        for name in ('response','linear'):
            m = getattr(b,name)
            d[name] = dict(P=m.P.tolist(),w=m.w.tolist())
        return d

    def replay(self,tape,learn=True):
        if len(tape)<2:
            raise ValueError('Incomplete motion')
        times,commands,readings = (np.asarray(v,float) for v in zip(*tape,strict=True))
        dt = np.diff(times)
        if (not np.isfinite(times).all() or times[0]!=0 or (dt<20).any() or (dt>50).any()
                or any(v.shape!=(len(tape),3) or not np.isfinite(v).all() for v in (commands,readings))
                or readings[0].any()):
            raise ValueError('Expected continuous 20–50 ms intervals and three relative axes starting at zero')
        token = signature(tape)
        if token in self.seen:
            raise ValueError('This recording has already taught this profile')
        self.body.reset()
        predictions = np.array([self.body.tick(u,q,learn)['adaptive']
                                for u,q in zip(commands,readings,strict=True)])[:-1]
        if learn:
            self.seen.add(token)
        return predictions,np.diff(readings,axis=0)


def native(data):
    if data.get('version')!=3 or data.get('summary',{}).get('demo'):
        raise ValueError('Expected non-demo Ready v3')
    start = data.get('active')
    if start is None:
        return []
    rows = []
    for t in data['exchanges']:
        now = 1000*(t['sampled']-start)
        if now<0:
            continue
        q,u,ref = (np.asarray(t[k][1:4],float) for k in ('q','issued','ref'))
        if any(x.shape!=(3,) or not np.isfinite(x).all() or abs(x).max()>2*np.pi for x in (q,u,ref)):
            raise ValueError('Expected pitch entries in radians')
        if not rows:
            q0,u0 = q,ref
        elif not np.allclose(previous,ref,rtol=0.,atol=1.e-8):
            raise ValueError('Changed reference between samples')
        previous = u
        rows.append((now,np.degrees(u-u0),np.degrees(q-q0)))
    if not rows:
        raise ValueError('No active readings')
    return rows


def read(path):
    if path.is_dir():
        for f in sorted(path.glob('*.json')):
            yield f.name,native(json.loads(f.read_bytes()))
    else:
        with path.open(encoding='utf-8-sig') as stream:
            yield from logs.read(stream)


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('recordings',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--save',type=Path)
    args = parser.parse_args()
    try:
        session = Profile(json.loads(args.resume.read_bytes()) if args.resume else None)
        print(NOTICE)
        errors = []
        for name,tape in read(args.recordings):
            if not tape:
                print(name,'inactive')
                continue
            y,actual = session.replay(tape)
            e = np.abs(y-actual)
            errors.append(e)
            print(name,len(e),'intervals, mean error',round(float(e.mean()),5),'degrees')
        if not errors:
            raise ValueError('No complete active recordings')
        pooled = np.vstack(errors)
        print('Shoulder, elbow, wrist errors in degrees',*np.round(pooled.mean(axis=0),5))
        print('Mean across all readings',round(float(pooled.mean()),5),'degrees')
        if args.save:
            content = json.dumps(session.save(),allow_nan=False)
            with args.save.open('x') as out:
                out.write(content)
    except (OSError,ValueError,TypeError,KeyError,IndexError,AttributeError,np.linalg.LinAlgError) as e:
        parser.error(str(e))


if __name__=='__main__':
    main()
