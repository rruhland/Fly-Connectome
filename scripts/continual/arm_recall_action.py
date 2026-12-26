"""CL1534. Apply a protected arm response to the very next pitch decision."""
from io import StringIO
import json
from pathlib import Path

import numpy as np

from . import arm_recall as model, stopping_room as motor, paired_lift as checks

ROOT = Path('artifacts/cl1534_recalled_action')
MODES = ('recall','equal','instant','reset','fixed','labelled')


class Mixture:
    """Share state with the movement predictor. Access the arm only through receipts."""
    def __init__(self,mode):
        self.mode = mode
        self.memory = model.Recall(json.loads(model.motor.PRIOR.read_text())['broad'])

    def begin(self):
        self.memory.begin()
        self.errors = []
        self.pending = self.last = None
        self.history = []

    def read(self,q):
        if self.pending is not None and self.memory.taps.any():
            self.errors.append(abs(self.pending-(q-self.last)))
        a,w = self.memory.read(q)
        self.last = q
        self.history.append(w.tolist())
        if self.mode=='equal':
            return np.mean([p.w.reshape(3,8)[:,:3].sum(1) for p in self.memory.copies],axis=0)
        return a

    def accept(self,du):
        self.pending = self.memory.issued(du)[self.mode]

    def end(self):
        return self.memory.end()


def desk(session,tape):
    session.begin()
    old = np.zeros(3)
    for _,u,q in tape:
        session.read(np.array(q))
        session.accept(np.subtract(u,old))
        old = u
    return float(np.mean(session.errors))


def mixed(files,panel):
    cases = [r for name,*r in motor.cases(files) if name==panel]
    recording = list(model.motor.logs.read(StringIO(model.motor.logs.recorded())))
    for block in range(3):
        for key,tape in recording[block*6:block*6+6]:
            yield block,'desk',key,tape
        for j in range(4):
            for r,z in cases:
                if r['group']==j and r['offer']//2==block:
                    yield block,str(j),r,z


def run(test,panel,files):
    params = json.loads(motor.pitch.BASE.read_text())
    follow = json.loads(motor.pitch.FOLLOW.read_text())['w']
    labelled,output = {},[]
    pilots = {k:Mixture(k) if k in ('recall','equal') else motor.Session(k) for k in MODES[:-1]}
    for block,context,r,z in mixed(files,panel):
        active = dict(pilots,labelled=labelled.setdefault(context,motor.Session('instant')))
        by_mode = {}
        for mode,session in active.items():
            if context=='desk':
                by_mode[mode] = dict(error=desk(session,z))
            else:
                tape,log = motor.replay(session,r,z,params,follow)
                h = test(r['params'],tape[None])[0]
                n = int(np.cumprod((h[1:,0]>.05)&(h[1:,1]>=.045)).sum())
                motion = checks.motion(np.array(r['params']),tape,r['start'],r['stop'])
                by_mode[mode] = dict(hits=n,motion=motion,contacts=h[h[:,3]>0].tolist(),**log)
            if mode in ('recall','equal'):
                by_mode[mode].update(chosen=session.end(),last=session.history[-1])
        output.append(dict(block=block,context=context,seed=r if context=='desk' else r['seed'],values=by_mode))
    return output


def summarize(rows):
    summary = {}
    for m in MODES:
        data = [r['values'][m] for r in rows if r['context']!='desk']
        n = [d['hits'] for d in data]
        again = [r['values'][m] for r in rows if r['block'] and r['context']!='desk']
        desk_return = [r['values'][m]['error'] for r in rows if r['block'] and r['context']=='desk']
        summary[m] = dict(total=sum(n),opened=sum(x>0 for x in n),pairs=sum(x>=2 for x in n),
            again=sum(x['hits'] for x in again),error=float(np.mean([x['error'] for x in again])),
            recorded=float(np.mean(desk_return)),rapid=sum(x['motion']['measured']['rapid'] for x in data),
            jerk=float(np.mean([x['motion']['measured']['jerk_per_speed'] for x in data])),
            speed=float(np.mean([x['motion']['measured']['speed'] for x in data])))
    return summary


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(motor.__file__),Path(model.__file__),
             Path(motor.pitch.__file__),Path(checks.__file__),Path(motor.sim.__file__),
             Path(model.cross_axis.__file__),Path(model.motor.__file__),Path(model.motor.logs.__file__),
             motor.pitch.BASE,motor.pitch.FOLLOW,motor.third.PREFIX,motor.source.PREFIX,
             motor.response.PRIOR,motor.pitch.fork.CONTACT,motor.pitch.fork.sim.CPP,Path(motor.pitch.fork.__file__)]
    results = {}
    with motor.pitch.fork.runtime() as test:
        for panel in ('CL1519','CL1502'):
            rows = run(test,panel,files)
            summary = summarize(rows)
            results[panel] = dict(rows=rows,stats=summary)
            for k,d in summary.items():
                print(panel,k,d['total'],d['opened'],d['pairs'],d['again'],round(d['error'],5),d['rapid'],flush=True)
    pins = motor.source.pins(files)
    pins[model.motor.logs.SOURCE] = model.motor.sha256(model.motor.logs.recorded().encode()).hexdigest()
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(results=results,pins=pins,cpu=motor.pitch.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
