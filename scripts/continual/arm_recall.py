"""CL1533. Causal protected recall across unannounced changes in arm response."""
from copy import deepcopy
import gzip
from io import StringIO
import json
from pathlib import Path

import numpy as np
from . import arm_profile as motor, servo_state, cross_axis, feedback_motion

ROOT = Path('artifacts/cl1533_arm_recall')
CAP = 12
ROLES = ('recall','equal','last','fresh','pooled','fixed','state','labelled')


def posterior(score):
    a = np.exp(score-max(score))
    return a/a.sum()


class Recall:
    """One working copy per retained response. Consolidate the best after each motion."""
    def __init__(self,prior):
        self.prior = prior
        self.memory = []
        self.closed = True

    def begin(self):
        if not self.closed:
            raise ValueError('Incomplete movement')
        self.copies = deepcopy(self.memory)+[cross_axis.Response(self.prior,'ordinary')]
        self.last = None
        self.taps = np.zeros((3,8))
        self.closed = False
        n = len(self.memory)
        weight = np.full(n+1,.25/max(1,n-1))
        weight[-1] = .25
        if n:
            weight[-2] = .5
        self.score = np.log(weight/weight.sum())

    def read(self,q):
        if self.closed:
            raise ValueError('No active movement')
        if self.last is not None and self.taps.any():
            delta = q-self.last
            error = abs(self.pending-delta)/cross_axis.STEP
            self.score -= np.minimum(error,5.).mean(1)
            for profile in self.copies:
                profile.update(self.taps,delta)
        self.last = q.copy()
        weights = posterior(self.score)
        response = np.array([p.w.reshape(3,8)[:,:3].sum(1) for p in self.copies])
        return weights@response,weights

    def issued(self,du):
        self.taps[:,1:] = self.taps[:,:-1].copy()
        self.taps[:,0] = du
        self.pending = np.array([p.predict(self.taps) for p in self.copies])
        return dict(recall=posterior(self.score)@self.pending,equal=self.pending.mean(0),
                    last=self.pending[-2 if self.memory else -1],fresh=self.pending[-1])

    def end(self):
        if self.closed or self.last is None:
            raise ValueError('Empty or closed movement')
        self.closed = True
        choice = int(self.score.argmax())
        # Older copies remain unchanged, no setup label is supplied.
        self.memory = (self.memory+[self.copies[choice]])[-CAP:]
        return choice


def stream(files):
    data = list(motor.logs.read(StringIO(motor.logs.recorded())))
    assert [int(k) for k,_ in data]==list(range(41,59))
    sim = []
    for g in range(4):
        p = ROOT.parent/'cl1519_preload_play'/f'base-{g}.json.gz'
        files.append(p)
        room = []
        for r in json.loads(gzip.decompress(p.read_bytes()))[:-1]:
            active = [t for t in r['trace'] if t['started']]
            start = active[0]
            tape = [(1000*(t['obs']['now']-start['obs']['now']),
                     np.subtract(t['issued'][1:4],r['prefix']['origin'][1:4]),
                     np.subtract(t['encoder'],start['encoder'])) for t in active]
            room.append((str(r['seed']),tape))
        sim.append(room)
    for block in range(3):
        for k,t in data[6*block:6*block+6]:
            yield block,'desk',k,t
        for i,room in enumerate(sim):
            for k,t in room[2*block:2*block+2]:
                yield block,'sim'+str(i),k,t


def run(records):
    prior = json.loads(motor.PRIOR.read_text())['broad']
    learner = Recall(prior)
    pooled = cross_axis.Response(prior,'ordinary')
    fixed = cross_axis.Response(prior,'ordinary')
    state = servo_state.Body(prior)
    separate = {}
    history = []
    seen = set()
    out = []
    for block,room,key,tape in records:
        token = motor.fingerprint(tape)
        assert token not in seen
        seen.add(token)
        oracle = separate.setdefault(room,cross_axis.Response(prior,'ordinary'))
        learner.begin()
        state.reset()
        last = pending = None
        x = np.zeros((3,8))
        old = np.zeros(3)
        losses,counts,weights = [],[],[]
        for _,target,enc in tape:
            q,u = np.array(enc),np.array(target)
            if last is not None:
                y = q-last
                losses.append([abs(y-pending[k]).tolist() for k in ROLES])
                counts.append(x.any().item())
                pooled.update(x,y)
                oracle.update(x,y)
            _,w = learner.read(q)
            weights.append(w.tolist())
            pending = learner.issued(u-old)
            x[:,1:] = x[:,:-1].copy()
            x[:,0] = u-old
            pending.update(pooled=pooled.predict(x),fixed=fixed.predict(x),labelled=oracle.predict(x),
                           state=state.tick(u,q)['adaptive'])
            last,old = q,u
        choice = learner.end()
        recalled = history[choice] if choice<len(history) else None
        history = (history+[room])[-CAP:]
        out.append(dict(block=block,room=room,key=key,errors=losses,motion=counts,weights=weights,
                        choice=choice,origin=recalled))
    return out


def summarize(rows):
    results = {}
    for source in ('desk','sim'):
        for label,keep in [('all',lambda r:True),('first',lambda r:r['block']==0),
                           ('return',lambda r:r['block']>0)]:
            data = [r for r in rows if r['room'].startswith(source) and keep(r)]
            errors = np.concatenate([r['errors'] for r in data])
            early = np.concatenate([r['errors'][:5] for r in data])
            mask = np.concatenate([r['motion'] for r in data])
            results[source+'_'+label] = dict(offers=len(data),n=len(errors),same=sum(
                r['room']==r['origin'] for r in data),fresh=sum(r['origin'] is None for r in data),
                all=errors.mean((0,2)).tolist(),early=early.mean((0,2)).tolist(),
                moving=errors[mask].mean((0,2)).tolist())
    return results


def main():
    from . import paired_lift_prefix, release_learning
    files = [Path(__file__),ROOT/'PROTOCOL.md',motor.PRIOR,
             *(Path(m.__file__) for m in (motor,servo_state,cross_axis,feedback_motion,motor.logs))]
    rows = run(stream(files))
    summary = summarize(rows)
    pins = paired_lift_prefix.pins(files)
    pins[motor.logs.SOURCE] = motor.sha256(motor.logs.recorded().encode()).hexdigest()
    for k,s in summary.items():
        print(k,np.round(s['all'],5),np.round(s['early'],4),s['same'],s['fresh'])
    with (ROOT/'results.json.gz').open('xb') as f:
        data = dict(roles=ROLES,rows=rows,summary=summary,pins=pins,cpu=release_learning.cpu())
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
