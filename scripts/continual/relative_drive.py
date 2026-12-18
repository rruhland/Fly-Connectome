"""CL525. Measure transfer of the encoder response under matched direct commands."""
from contextlib import closing
from itertools import product
from pathlib import Path
from time import process_time
import json
import sys
import numpy as np
from . import clock_controls,clock_transfer,exposure_clock,transfer_audit,drive_observer as sensor
from .scatter import study

ROOT = Path('artifacts/cl525_relative_drive')


class Detector:
    def __init__(self):
        self.last = self.before = self.d = self.prior = None
        self.num = np.zeros(2)
        self.den = np.zeros(2)
        self.n = np.zeros(2,int)

    def observe(self,q):
        now = np.rint(np.asarray(q[:5])/sensor.UNIT)
        if self.before is not None:
            eligible = (abs(self.d)>=3)&(abs(self.prior)<=1)&(self.last==self.before)
            for j,i in ((1,0),(2,0),(4,1)):
                if eligible[j]:
                    self.num[i] += self.d[j]*(now[j]-self.last[j])
                    self.den[i] += self.d[j]**2
                    self.n[i] += 1
        self.before,self.last = self.last,now
        if min(self.n)<2:
            return None
        prox,wrist = self.num/self.den
        return bool(wrist>prox)

    def issue(self,step):
        self.prior,self.d = self.d,np.rint(step/sensor.UNIT)


def trace(q,u,stride,early=False):
    gate = Detector()
    observed,active = [],[]
    for t in range(0,len(q),2):
        state = gate.observe(q[max(0,t-int(early))])
        if state is not None:
            observed.append(t)
            if state:
                active.append(t)
        gate.issue(u[t,:5]*stride)
    gain = [float(n/d) if d else None for n,d in zip(gate.num,gate.den)]
    return dict(first=min(active,default=None),ready=min(observed,default=None),samples=gate.n.tolist(),
                gain=gain,active=len(active),final=state)


def history(files):
    for root,slots in ((exposure_clock.ROOT,range(8)),(clock_transfer.ROOT,(0,1,4,5)),(clock_controls.ROOT,(0,4))):
        for slot in slots:
            path = root/f'online-{slot}.json.gz'
            files.add(path)
            data = transfer_audit.load(path)[0]
            rec = data['record']
            q = np.asarray([x[1] for x in rec['history']])
            u = np.asarray(rec['tape']['actions'])
            yield str(path),int(slot>=4),q,u


def report():
    sys.setrecursionlimit(6000)
    from . import achieved_drop as base
    from scripts.experimental import tt1064_clear_grasp as neck,tt1060_bounce_world as physics
    files = {ROOT/'PROTOCOL.md',Path(__file__),study.snapshot.ROOT/'table.npz'}
    files.update(Path(m.__file__) for m in (transfer_audit,sensor,base.w.world,neck,physics,study.snapshot))
    start = process_time()
    stride = study.snapshot.restore().stride
    sources = list(history(files))
    actual = [dict(path=path,rig=k,metrics=trace(q,u,stride)) for path,k,q,u in sources]
    rows = []
    for g,d,m in product((0,1),repeat=3):
        params = dict(gain=.91 if g else 1.,delay_steps=3*d,paddle_mass=1.33 if m else 1.)
        with neck.longer_neck():
            world = base.w.world.WristWorld(view='hybrid',physics=params)
        with closing(world):
            for i,(_,k,original,u) in enumerate(sources):
                world.reset(525)
                joint = []
                for step in u:
                    world.arena.ball[:] = physics.CENTER+[0.,0.,.5]
                    world.arena.velocity[:] = 0.
                    joint.append(world.arena.joints[:5].copy())
                    assert not world.step(step)
                assert not any(e['kind']=='contact' for e in world.arena.events)
                rows.append(dict(source=i,condition=[g,d,m],regular=trace(joint,u,stride),
                                 early=trace(joint,u,stride,True)))
    def count(group):
        return dict(n=len(group),ready=sum(r['ready'] is not None for r in group),
                    activated=sum(r['first'] is not None for r in group),end=sum(r['final'] is True for r in group))
    observed = [count([x['metrics'] for x in actual if x['rig']==k]) for k in (0,1)]
    print('actual',observed)
    summary,passed = {},{}
    for role in ('regular','early'):
        stats = {}
        for code in product((0,1),repeat=3):
            group = [x[role] for x in rows if x['condition']==list(code)]
            assert len(group)==14
            stats[''.join(map(str,code))] = count(group)
        passed[role] = all(stats['11'+m]['activated']>=11 and stats['00'+m]['activated']<=3 for m in '01')
        summary[role] = stats
        print(role,stats)
    out = dict(actual=actual,observed=observed,rows=rows,summary=summary,passed=passed,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(passed,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
