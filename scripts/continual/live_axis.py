"""CL396. Learn from ordinary movement while rallying, without deliberate excitation."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import axis_evidence as memory, active_switch_trials as trial, active_switch_replay as replay
from .active_switch_trials import actor,digest,_read,_write

ROOT = Path('artifacts/cl396_live_axis')


class Mapping(memory.Store):
    compare = None

    def read(self):
        # The first six commands are always uncorrected.
        return np.eye(5)

    def update(self,*unused):
        pass


class Player(actor.Player):
    def __init__(self,arm,models,online):
        super().__init__(arm,models,False)
        self.estimate = Mapping()
        self.trained = models[0]
        self.role = 'carry' if online else 'current'

    def step(self,paid,x,q):
        if self.active and len(self.obs)==memory.CUT and len(self.u)==memory.CUT:
            observed = np.vstack([*self.obs,actor.memory.sensor.encoder(np.array(q[:5]))])
            limits = self.player.limits
            commands = np.stack(self.u)
            lesson = memory.sense(self.trained,limits,self.obs[0],commands,observed)
            self.transform = memory.Store.read(self.estimate,lesson,self.role)
            self.inverse = np.linalg.inv(self.transform)
            self.ref = memory.model.reconstruct(self.transform[None],commands,self.obs[0],limits)[0,-1]
            self.requests[-1].update(revision=self.t,mapping=self.transform.tolist())
            if self.role=='carry':
                self.estimate.write(lesson)
        return super().step(paid,x,q)


def prepare(arm,files,panel,online):
    path = trial.source(panel)
    files.add(path)
    deck = _read(path)['deck']
    data,_ = trial.job.practice.load(files)
    path = trial.job.ROOT/'case-0.json.gz'
    files.add(path)
    seen = set(data['launch'])|{r['launch'] for r in _read(path)['rows']}
    assert len({r['id'] for r in deck['assessment']}-seen)==16
    models = actor.memory.fit(data['q'][:,0],data['ref'])
    return deck,Player(arm,models,online)


@contextmanager
def context():
    def save(path,d):
        for m in (trial,replay,memory,memory.base,memory.model):
            d['pins'][str(Path(m.__file__).resolve().relative_to(Path.cwd()))] = digest(m.__file__)
        d['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(__file__)
        _write(path,d)
    with patch.multiple(trial,ROOT=ROOT,prepare=prepare,_write=save),patch.multiple(replay,ROOT=ROOT,_write=save):
        yield


if __name__=='__main__':
    s = int(sys.argv[1])
    with context():
        (trial.run if s<4 else replay.run)(s%4)
