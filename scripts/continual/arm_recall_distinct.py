"""CL1536. Preserve different arm responses without knowing when a setup will return."""
import gzip
import json
from pathlib import Path

import numpy as np
from . import arm_recall as previous, arm_recall_action as action, stopping_room as motor
from . import paired_lift as checks

ROOT = Path('artifacts/cl1536_distinct_arms')
POLICIES = ('fifo','distinct','all')


def discard(profiles,kind):
    if kind=='all' or len(profiles)<=previous.CAP:
        return None
    if kind=='fifo':
        return 0
    if kind!='distinct':
        raise ValueError('Unknown strategy')
    x = np.stack([p.w for p in profiles])
    i,j = np.triu_indices(len(x),1)
    return int(i[np.argmin(np.linalg.norm(x[i]-x[j],axis=1))])


class Bank(previous.Recall):
    def __init__(self,kind,prior):
        super().__init__(prior)
        self.kind = kind

    def end(self):
        if self.closed or self.last is None:
            raise ValueError('Invalid state')
        self.closed = True
        chosen = int(self.score.argmax())
        self.memory.append(self.copies[chosen])
        removed = discard(self.memory,self.kind)
        if removed is not None:
            self.memory.pop(removed)
        return chosen,removed


def read(tape,bank):
    bank.begin()
    old = np.zeros(3)
    losses,weights = [],[]
    for _,target,enc in tape:
        u,q = np.array(target),np.array(enc)
        if bank.last is not None:
            losses.append(abs(predicted-(q-bank.last)).tolist())
        _,w = bank.read(q)
        weights.append(w)
        predicted = bank.issued(u-old)['recall']
        old = u
    return np.array(losses),np.array(weights)


def evaluate(records,kind):
    labels = []
    rows = []
    bank = Bank(kind,json.loads(previous.motor.PRIOR.read_text())['broad'])
    last = None
    for block,room,key,tape in records:
        err,weight = read(tape,bank)
        idx,removed = bank.end()
        mask = [i for i,label in enumerate(labels) if label==room]
        rows.append(dict(block=block,room=room,switched=last!=room,key=key,intervals=len(err),
              error=err.tolist(),size=len(labels),available=bool(mask),selected=idx in mask,
              final_mass=float(weight[-1,mask].sum()),removed=removed))
        labels.append(room)
        if removed is not None:
            labels.pop(removed)
        assert len(labels)==len(bank.memory)
        last = room
    return rows


def active(test,kind,files):
    from . import response_preload_feedback
    files.append(Path(response_preload_feedback.__file__))
    model = json.loads(motor.pitch.BASE.read_text())
    follow = json.loads(motor.pitch.FOLLOW.read_text())['w']
    session = action.Mixture('recall')
    session.memory = Bank(kind,session.memory.prior)
    rows = []
    last = None
    for block,room,r,z in action.mixed(files,'CL1519'):
        if room=='desk':
            action.desk(session,z)
        else:
            tape,log = motor.replay(session,r,z,model,follow)
            h = test(r['params'],tape[None])[0]
            n = int(np.cumprod((h[1:,0]>.05)&(h[1:,1]>=.045)).sum())
            q = checks.motion(np.array(r['params']),tape,r['start'],r['stop'])
            rows.append(dict(block=block,room=room,switched=last!=room,seed=r['seed'],hits=n,
                             rapid=q['measured']['rapid'],error=log['error'],
                             requests=log['requests'],contacts=h[h[:,3]>0].tolist()))
        session.end()
        last = room
    return rows


def summarize(records,actions):
    groups = {}
    for name in ('desk','sim'):
        for change in (True,False):
            key = name+('_switch' if change else '_follow')
            rows = [r for r in records if r['block'] and r['room'].startswith(name) and r['switched']==change]
            err = np.concatenate([r['error'] for r in rows])
            first = np.concatenate([r['error'][:5] for r in rows])
            groups[key] = dict(n=len(rows),available=sum(r['available'] for r in rows),
                              selected=sum(r['selected'] for r in rows),mae=float(err.mean()),
                              early=float(first.mean()))
    groups['control'] = dict(total=sum(r['hits'] for r in actions),rapid=sum(r['rapid'] for r in actions),
        changed=sum(r['hits'] for r in actions if r['block'] and r['switched']),
        continued=sum(r['hits'] for r in actions if r['block'] and not r['switched']))
    return groups


def main():
    previous_path = previous.ROOT/'results.json.gz'
    act_path = action.ROOT/'results.json'
    files = [Path(__file__),ROOT/'PROTOCOL.md',previous_path,act_path,Path(previous.__file__),
             Path(action.__file__),Path(motor.__file__),Path(checks.__file__),Path(motor.pitch.__file__),
             motor.source.PREFIX,motor.third.PREFIX,motor.pitch.BASE,motor.pitch.FOLLOW,
             motor.response.PRIOR,motor.pitch.fork.CONTACT,motor.pitch.fork.sim.CPP]
    cases = list(previous.stream(files))
    prior = json.loads(gzip.decompress(previous_path.read_bytes()))
    earlier = json.loads(act_path.read_bytes())['results']['CL1519']['rows']
    results = {}
    with motor.pitch.fork.runtime() as test:
        for kind in POLICIES:
            records = evaluate(cases,kind)
            actions = active(test,kind,files)
            if kind=='fifo':
                for a,b in zip(records,prior['rows'],strict=True):
                    np.testing.assert_array_equal(a['error'],np.array(b['errors'])[:,0])
                expected = [r['values']['recall'] for r in earlier if r['context']!='desk']
                for a,b in zip(actions,expected,strict=True):
                    assert a['requests']==b['requests'] and a['hits']==b['hits']
            stats = summarize(records,actions)
            print(kind,stats,flush=True)
            results[kind] = dict(rows=records,actions=actions,stats=stats)
    pins = motor.source.pins(files)
    pins[previous.motor.logs.SOURCE] = previous.motor.sha256(previous.motor.logs.recorded().encode()).hexdigest()
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(policies=results,cpu=motor.pitch.job.cpu(),pins=pins),
                                        allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
