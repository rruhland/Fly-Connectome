"""CL453. Estimate the tool's residual roll from a public velocity discontinuity."""
from pathlib import Path
import gzip
import json
from time import process_time
import numpy as np
from . import snapshot_replay as snapshot,reciprocal

ROOT = Path('artifacts/cl453_effect_mount')


def mismatch(arm,q,prior,current):
    outgoing = current.copy()
    outgoing[2] *= -1
    change = outgoing-prior
    axis = arm.pose(q)[0,3:]
    tangent = arm.tangent(q)[3:,4]
    if change@axis<=0:
        return None
    return float(np.rad2deg(np.arctan2(change@tangent,change@axis)))


class Monitor(reciprocal.Player):
    def __init__(self,base):
        super().__init__(base.arm,np.stack((base.stride,base.lo,base.hi)),
                         base.model,base.effect,base.learn)
        self.history = []
        self.signal = None

    def step(self,x,q):
        self.history.append(q.copy())
        return super().step(x,q)

    def update(self,observed):
        deadline,_,incoming = observed
        if (self.signal is None and self.deadline is not None
                and deadline>self.deadline+6 and self.tick>self.deadline):
            # Each packet is delivered one tick after exposure on the base rig.
            j = max(0,round(self.deadline-1))
            degrees = mismatch(self.arm,self.history[j],self.cue[0],incoming)
            self.signal = dict(when=self.tick,sample=j,degrees=degrees)
        super().update(observed)


def attach(slow,cls=Monitor):
    instance = snapshot.restore(slow=slow)
    if slow:
        instance.player = cls(instance.player)
        return instance,instance.player
    model = cls(instance)
    return model,model


def report():
    start = process_time()
    files = [Path(__file__),ROOT/'PROTOCOL.md',Path(snapshot.__file__),Path(reciprocal.__file__),
             snapshot.ROOT/'table.npz',snapshot.ROOT/'checkpoint.json']
    rows = []
    for group,count,role in [('cl445_mount_view',3,'original'),('cl446_view_transfer',4,'original'),
                             ('cl442_reciprocal',2,'online')]:
        for i in range(count):
            path = Path('artifacts')/group/f'{role}-{i}.json.gz'
            files.append(path)
            with gzip.open(path) as f:
                d = json.load(f)
            driver,model = attach(group.startswith('cl446'))
            r = d['record']
            for (x,q,*_),expected in zip(r['history'],r['tape']['actions'],strict=True):
                u = driver.step(None if x is None else np.array(x),np.array(q))
                np.testing.assert_array_equal(np.r_[u,0.],expected)
            angle = (model.signal or {}).get('degrees') or 0.
            truth = d.get('twist',0.)
            rows.append(dict(path=str(path),truth=truth,signal=model.signal,error=abs(truth-angle)))
            print(group,i,truth,round(angle,2),round(abs(truth-angle),2))
    passed = rows[0]['error']<=1 and all(np.mean([r['error'] for r in rows if r['truth']==t])<abs(t)
                                                for t in (-3.,3.,-2.,4.))
    result = dict(rows=rows,passed=passed,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):snapshot.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('advance',passed)


if __name__=='__main__':
    report()
