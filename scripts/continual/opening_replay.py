"""Review how much of a requested lift reached the encoders in a saved session."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path

import numpy as np
from . import arm_profile as arm

# Local Ready tangent, mm per degree. No optical or flex correction.
LEVER = np.array([-4.935509953355506,-5.402940663393266,-4.153562072358399])
NOTICE = ('Saved joint logs only. Lift is a local estimate from encoders. '
          'It cannot establish paddle position, contact or readiness to move.')


def trajectory(commands,w):
    # Cumulative displacement equals the convolution of command levels with
    # the impulse response learned on first differences, starting from rest.
    u = np.asarray(commands)
    return np.column_stack([np.convolve(q,k)[:len(q)] for q,k in zip(u.T,w.reshape(3,8),strict=True)])


class Memory:
    def __init__(self,saved=None):
        self.original = arm.Profile().model.w.copy()
        self.profile = arm.Profile(saved)
        self.archive = []

    def predict(self,commands):
        base = trajectory(commands,self.original)
        fitted = trajectory(commands,self.profile.model.w)
        local = base.copy()
        if self.archive:
            u,residual = map(np.asarray,zip(*self.archive))
            # A prior command prefix with RMS distance 0.35 degrees
            # receives half the weight of an exact match.
            dist = np.cumsum(np.square(u-commands).sum(axis=2),axis=1)/(3*np.arange(1,len(commands)+1))
            for j in range(len(commands)):
                indices = np.argsort(dist[:,j],kind='stable')[:3]
                weight = 1/(.35**2+dist[indices,j])
                local[j] += np.average(residual[indices,j],axis=0,weights=weight)
        return dict(initial=base,adapted=fitted,similar=local)

    def follow(self,key,tape):
        if len(tape)<6 or tape[0][0]!=0 or any(tape[0][2]):
            raise ValueError('Need an initial zero read and five following encoder samples')
        commands = np.array([u for _,u,_ in tape[:5]])
        pred = self.predict(commands)
        actual = np.array([q for _,_,q in tape[1:6]])
        self.profile.follow(tape)
        self.archive.append((commands,actual-pred['initial']))
        times = [t for t,_,_ in tape[1:6]]
        def report(q):
            lift = q@LEVER
            return dict(axes=q.tolist(),lift=lift.tolist(),
                        five=next((t for t,y in zip(times,lift) if y>=5.),None))
        return dict(id=key,times=times,requested=(commands@LEVER).tolist(),
                    actual=report(actual),**{k:report(v) for k,v in pred.items()})


def summary(rows):
    out = {}
    for k in ('initial','adapted','similar'):
        err = np.asarray([np.subtract(r[k]['axes'],r['actual']['axes']) for r in rows])
        lift = abs(err@LEVER)
        examples = [r for r in rows if r[k]['five'] is not None and r['actual']['five'] is not None]
        out[k] = dict(mean=float(lift.mean()),each=lift.mean(axis=0).tolist(),
                      axes=abs(err).mean(axis=(0,1)).tolist(),by_attempt=lift.mean(axis=1).tolist(),
                      five=len(examples),missed=sum(r[k]['five'] is None and r['actual']['five'] is not None for r in rows),
                      false=sum(r[k]['five'] is not None and r['actual']['five'] is None for r in rows),
                      time_error=float(np.mean([abs(r[k]['five']-r['actual']['five']) for r in examples])) if examples else None)
    return out


def profile(data):
    if isinstance(data,dict) and data.get('version')=='so101-offline-replay-v1':
        data = data.get('arm')
    if isinstance(data,dict) and data.get('version')=='so101-motion-examples-v1':
        data = data.get('linear')
    if not isinstance(data,dict) or data.get('version')!=arm.VERSION:
        raise ValueError('Expected a profile with recorded arm experience')
    return data


def review(stream,saved=None):
    memory = Memory(profile(saved) if saved is not None else None)
    prior = len(memory.profile.past)
    rows = [memory.follow(key,tape) for key,tape in arm.logs.read(stream)]
    return dict(notice=NOTICE,prior=prior,rows=rows,summary=summary(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('readings',type=Path,help='Ordered Desk 65 format readings.csv')
    parser.add_argument('--resume',type=Path,help='Earlier offline_ready, setup_review or arm_profile JSON')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        saved = profile(json.loads(args.resume.read_text())) if args.resume else None
        result = review(StringIO(args.readings.read_text(encoding='utf-8-sig')),saved)
    except (ValueError,KeyError,OSError,csv.Error,TypeError,np.linalg.LinAlgError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(result,allow_nan=False))
        return
    print(NOTICE)
    if result['prior']:
        print(f"Adapted starts with {result['prior']} earlier activations. Similar uses only the current file.")
    print('Lift in mm after three reads. Requested uses the last target sent before that read.')
    print('Attempt   Time ms   Requested   Initial   Adapted   Similar   Inferred')
    for r in result['rows']:
        values = [r['requested'][2]]+[r[k]['lift'][2] for k in ('initial','adapted','similar','actual')]
        print(f"{r['id']:>7} {r['times'][2]:9.1f} "+' '.join(f'{v:9.2f}' for v in values))
    print('Mean absolute error across the first five intervals in mm')
    for k,v in result['summary'].items():
        print(f"  {k} {v['mean']:.2f}")


if __name__=='__main__':
    main()
