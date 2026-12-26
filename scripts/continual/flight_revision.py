"""CL1374. One causal revision of a prior estimate from the next side image."""
import json
from pathlib import Path
import numpy as np
from . import motion_novelty as prior
from .opening_replay import LEVER

ROOT = Path(__file__).resolve().parents[2]/'artifacts/cl1374_flight_revision'
MODEL = ROOT/'revision.json'


def extra(tape,samples,obs):
    """Independent of the subsequent response label and later measurements."""
    valid = [p for p,*_ in samples if p.read>=0 and p.gap is not None and p.dx is not None]
    for b,c,d in zip(valid,valid[1:],valid[2:]):
        if b.frame!=obs['first'] or c.read!=obs['at']:
            continue
        if not (c.frame<d.frame<=c.frame+85 and c.read<=d.read and d.frame<=d.read):
            return None
        seen = [r for r in tape if r[0]<=d.read+1.e-5]
        if len(seen)<4 or abs(seen[-1][0]-d.read)>1.e-5:
            return None
        t,u,q = map(np.asarray,zip(*seen,strict=True))
        if np.any((np.diff(t)<20)|(np.diff(t)>50)):
            return None
        z = (q-q[0])@LEVER
        def height(mark):
            return 20*mark.gap+np.interp(mark.frame-40,t,z)
        v = (height(d)-height(c))/(d.frame-c.frame)+.00981*((d.frame+c.frame)/2-b.frame)
        speed = (d.gap-c.gap)*20/(d.frame-c.frame)
        travel = (u[-2]-q[-1])@LEVER
        step = (u[-2]-u[-3])@LEVER
        x = [*obs['x'],speed,v,np.clip(v,0.,2.)**2,(d.gap-b.gap)/3,
             (d.frame-c.frame-33)/33,(d.dx-c.dx)*20/(d.frame-c.frame),
             travel/15,step/10,(z[-1]-z[-3])/12,z[-1]/20,
             v*travel/15,v*step/10,*np.subtract(u[-2],q[-1])]
        if not np.isfinite(x).all():
            return None
        return dict(time=d.read,x=np.array(x).tolist())
    return None


def inputs(tape,samples):
    obs = prior.read(tape,samples)
    if obs:
        obs['revision'] = extra(tape,samples,obs)
    return obs


def train(groups):
    examples = [s for g in groups for s in g if s and s['revision'] and s['label'] is not None
                and s['revision']['time']<s['apparent']]
    x = np.asarray([s['revision']['x'] for s in examples])
    y = np.array([s['label'] for s in examples])
    w = np.linalg.solve(x.T@x+4*np.eye(x.shape[1]),x.T@(y-prior.fit.CENTER))
    return dict(n=len(x),w=w.tolist())


def stream(rows,bank,w):
    motor = prior.Local(bank)
    for r in rows:
        out = dict(n=len(motor.moves))
        if r:
            out.update(motor.forecast(r),observed=r['label'])
            if r['revision']:
                later = r['revision']
                p = out['forecast']
                a = out['transfer']
                p['revision'] = float(prior.fit.CENTER+np.dot(w,later['x']))
                p['blend'] = a*p['revision']+(1-a)*p['local']
                out['when'] = later['time']
                if r['label'] is not None:
                    out['margin'] = r['apparent']-later['time']
            motor.feedback(r)
        yield out


def review(records):
    bank = json.loads(prior.BANK.read_text())
    w = json.loads(MODEL.read_text())['w']
    return stream((inputs(*r) for r in records),bank,w)


if __name__=='__main__':
    import argparse
    arc = prior.fit.arc
    parser = argparse.ArgumentParser(description=arc.NOTICE)
    parser.add_argument('session',type=Path)
    drops = list(review(arc.report.records(parser.parse_args().session)))
    if not drops:
        parser.error('No active records')
    print(json.dumps(dict(notice=arc.NOTICE,drops=drops),allow_nan=False,indent=2))
