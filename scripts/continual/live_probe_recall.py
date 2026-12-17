"""CL392. Learn once in a game and query a sensory memory while playing."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import probe_recall_trials as memory, active_switch_trials as trial,active_switch_replay as replay
from .active_switch_trials import actor,digest,_read,_write

ROOT = Path('artifacts/cl392_live_recall')


class Mapping:
    compare = None

    def __init__(self,files,carry):
        self.model = memory.controllers(files)['soft']
        self.role = 'soft' if carry else 'short'
        self.matrix = np.eye(5)
        self.n = 0

    def measure(self,counts):
        self.matrix = self.model.read(counts,self.role)
        self.n += int(len(counts)==33)

    def read(self):
        return self.matrix.copy()

    def update(self,*unused):
        # Intentionally no secondary estimates from the old CL328 observer.
        pass


class Player(actor.Player):
    def __init__(self,arm,models,online,files):
        super().__init__(arm,models,False)
        self.estimate = Mapping(files,online)

    def begin(self,sign):
        super().begin(sign)
        self.first_serve = True

    def point(self):
        super().point()
        self.probe = None
        if self.first_serve:
            self.first_serve = False
            self.samples = []
            if self.estimate.n==0:
                self.probe = memory.source.probe.commands()
                self.end = 32
            else:
                self.probe = memory.capture.short_commands()
                self.end = 4

    def step(self,paid,x,q):
        u = super().step(paid,x,q)
        if self.probe is None:
            return u
        # Preserve the ordinary public receipt detector even during calibration.
        # Check that probing and hitting never compete on this roster.
        assert not self.active and not u.any()
        tick = len(self.samples)
        self.samples.append(np.rint(np.array(q[:5])/memory.source.probe.COUNT).astype(int))
        command = self.probe[tick].copy()
        if tick==self.end:
            self.estimate.measure(self.samples)
            self.probe = None
        return command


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
    return deck,Player(arm,models,online,files)


@contextmanager
def context():
    def save(path,d):
        for m in (trial,replay,memory,memory.capture,memory.source,memory.source.probe,
                  memory.agent,memory.agent.base):
            d['pins'][str(Path(m.__file__).resolve().relative_to(Path.cwd()))] = digest(m.__file__)
        d['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(__file__)
        _write(path,d)
    with patch.multiple(trial,ROOT=ROOT,prepare=prepare,_write=save),patch.multiple(replay,ROOT=ROOT,_write=save):
        yield


if __name__=='__main__':
    s = int(sys.argv[1])
    with context():
        (trial.run if s<4 else replay.run)(s%4)
