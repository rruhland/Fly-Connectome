"""CL905. Learn the optical consequence of a familiar wrist appearance."""
from pathlib import Path
import numpy as np

from . import grip_play as play, grip_recall as archive
from .grip_play import audit

ROLES=('last','locked','cold','online')
ROLL=np.array([0.,.16,-.16])


def feature(rgb):
    angle,_,area=archive.handle.describe(rgb)
    return None if angle is None or area is None else [angle,area]


def practice(files):
    samples=[]
    files.update(Path(m.__file__) for m in (archive.handle,archive.handle.prior,
        archive.handle.prior.vision,archive.handle.prior.vision.v.cap))
    for src,role in ((archive.earlier.live,'carry'),(archive.earlier,'reset'),(archive,'reset')):
        summary=src.ROOT/'results.json'
        files.add(summary)
        report=play.job.worker._read(summary)
        for s in range(4):
            folder=src.folder(s,role)
            meta=folder/'fixed.json'
            files.add(meta)
            assert audit.digest(meta)==report['pins'][str(meta)]
            for i,sig in enumerate(play.job.worker._read(meta)['files']):
                path=folder/f'fixed-{i:02}.json.gz'
                files.update((path,folder/f'grip-{i:02}.npz'))
                assert audit.digest(path)==sig
                g=play.job.worker._read(path)
                z=feature(archive.handle.prior.frame(folder,i,g))
                impacts=[r['estimate'] for _,_,r in g['impulse']['updates'] if r['estimate'] is not None]
                if z is not None and impacts:
                    samples.append((z,float(np.median(impacts))))
    z,y=map(np.asarray,zip(*samples))
    mean,std=z.mean(0),z.std(0)
    x=np.column_stack((np.ones(len(z)),(z-mean)/std))
    beta=np.linalg.solve(np.eye(3)+x.T@x,x.T@y)
    return dict(n=len(z),center=mean.tolist(),scale=std.tolist(),coef=beta.tolist())


def action(v):
    return int(np.argmin(abs(ROLL+v)))


class Memory:
    def __init__(self,prior,role):
        if role not in ROLES:
            raise ValueError(role)
        self.role=role
        self.mean=np.array(prior['center'])
        self.std=np.array(prior['scale'])
        self.gram=2*np.eye(3)
        self.b=2*np.array(prior['coef']) if role in ('online','locked') else np.zeros(3)

    def key(self,z):
        return np.r_[1.,(z-self.mean)/self.std]

    def predict(self,z):
        if z is None or self.role=='last':
            return None
        return float(self.key(z)@np.linalg.solve(self.gram,self.b))

    def update(self,z,impact):
        if self.role in ('cold','online') and z is not None and impact is not None:
            x=self.key(z)
            self.gram+=np.outer(x,x)
            self.b+=x*impact

    def state(self):
        return dict(gram=self.gram.tolist(),b=self.b.tolist())

    def restore(self,state):
        self.gram,self.b=np.asarray(state['gram']),np.asarray(state['b'])


class Agent(play.Agent):
    def __init__(self,train,arm,shift,prior,role):
        super().__init__(train,arm,shift,dict(pooled=0),False)
        self.model=Memory(prior,role)

    def see(self,rgb):
        self.z=feature(rgb)
        self.forecast=self.model.predict(self.z)
        if self.forecast is not None:
            self.player.action=action(self.forecast)

    def finish(self):
        if self.history:
            super().finish()
            value=self.player.entry['observed']
            if value is not None:
                self.player.action=action(value)

    def learn(self):
        impacts=[q['revision']['observed'] for q in self.requests if q['revision']['observed'] is not None]
        label=float(np.median(impacts)) if impacts else None
        self.model.update(self.z,label)
        return dict(features=self.z,prediction=self.forecast,label=label,memory=self.model.state())

    def state(self):
        p=self.player
        return dict(gain=vars(p.gain),n=p.memory.n,action=p.action,model=self.model.state())

    def restore(self,state):
        p=self.player
        vars(p.gain).update(state['gain'])
        p.memory.n=state['n']
        p.action=state['action']
        self.model.restore(state['model'])
