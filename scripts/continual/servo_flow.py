"""CL540. Local velocity regression with contracting demonstrations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import episode_servo as archive
from .episode_servo import base, prior, game, replay, digest, _read, H

ROOT = Path('artifacts/cl540_servo_flow')
ROLES = ('online', 'frozen', 'reset', 'blind')
SOURCES = archive.SOURCES + prior.WARM
OPTICAL = np.array([.12, .14, .10, 1.2, 1.2, 2.])


def state(x, q, ref):
    valid = x is not None and x[4] < -.85
    return np.r_[x if valid else np.zeros(6), float(valid), q[:5], ref[:5]]


def sample(key, won, states, rates):
    n = min(H, len(states))
    assert len(states) == len(rates) and n
    z = np.repeat(states[n-1][None, :], H, axis=0)
    z[:n] = states[:n]
    z[n:, 6] = 0.
    u = np.zeros((H, 5))
    u[:n] = np.asarray(rates[:n])[:, :5]
    return np.r_[key, float(won)], z, u


def practice(observer):
    held = set(map(int, _read(prior.ALLOCATION)['deck']['fingerprints']))
    records = {}
    for path in SOURCES:
        data = _read(path)
        assert all(digest(k) == v for k, v in data['pins'].items())
        for g in data['games']:
            assert g['complete'] and len(g['requests']) == g['returns']+1
            assert all(p['card']['id'] not in held for p in g['points'])
            obs = [v for p in g['points'] for v in p['obs']]
            rates = [v for p in g['points'] for v in p['actions']]
            for j, r in enumerate(g['requests']):
                a = r['tick']
                b = min(a+H, r.get('recovery', len(obs)))
                f = observer.predict(*game.game.motor.cam.features(obs[a][1]))
                sign = r['sign']
                if j == 0 and path in prior.WARM[1:]:
                    sign = -sign if path == prior.WARM[1] else 0
                item = sample(np.r_[f, sign], j < g['returns'],
                              [state(*v[1:]) for v in obs[a:b]], rates[a:b])
                records[tuple(x.tobytes() for x in item)] = item
    return list(records.values())


class Flow:
    def __init__(self, records, key, stride, blind=False):
        keys = np.stack([v[0] for v in records])
        dx = (keys-np.r_[key, 1.])/np.r_[base.motor.SCALE, 1.]
        idx = np.argsort(np.sum(dx**2, axis=1), kind='stable')[:80]
        self.context = dx[idx]
        self.duration = keys[idx, 2]/key[2]
        self.z, self.u = (np.stack([records[i][k] for i in idx]) for k in (1, 2))
        self.stride, self.blind = stride, blind

    def step(self, j, obs):
        if j >= H:
            return np.zeros(5)
        t = np.minimum(H-1, j*self.duration)
        i, k = np.arange(len(t)), t.astype(int)
        a = (t-k)[:, None]
        def read(table):
            return (1.-a)*table[i, k]+a*table[i, np.minimum(k+1, H-1)]
        target = read(self.u)*self.duration[:, None]
        d = self.context
        if not self.blind:
            z = read(self.z)
            angles = z[:, 7:12]-obs[7:12]
            command = z[:, 12:]-obs[12:]
            # A displaced joint should tend back towards the demonstrated
            # flow in approximately six steps, even outside the sample cloud.
            target += (.65*command+.35*angles)/(6*self.stride)
            if obs[6]:
                delta = (z[:, :6]-obs[:6])/OPTICAL
                delta[z[:, 6] < .999] = 0.
                d = np.column_stack((d, np.clip(delta, -2., 2.)))
        cost = np.sum(d*d, axis=1)
        mass = np.exp(-.5*(cost-cost.min())/max(.2, .5*np.partition(cost, 12)[12]))
        phi = np.column_stack((np.ones(len(d)), d))
        gram = phi.T@(mass[:, None]*phi)+np.diag([0.]+[.18]*d.shape[1])
        w = mass*(phi@np.linalg.solve(gram, np.eye(len(gram))[0]))
        return np.clip(w@target/w.sum(), -.8, .8)


class Player(prior.Player):
    def __init__(self, mode, train):
        super().__init__('frozen', train)
        self.mode = mode
        self.records = practice(self.bank.observer)
        self.initial = len(self.records)

    def cue(self, h, sign):
        assert self.waiting is None
        f = self.bank.observer.predict(*game.game.motor.cam.features(h['x']))
        scores = self.ledger.preference(f)
        direction = int(prior.CHOICES[np.argmax(scores)])
        self.key = np.r_[f, direction]
        self.waiting = (f, direction)
        self.clock = 60.*f[2]
        self.states, self.rates = [], []
        self.policy = Flow(self.records, self.key, self.bank.limits[0, :5], self.mode == 'blind')
        self.log.append(dict(f=f.tolist(), key=direction, scores=scores.tolist(),
                             n=self.memory.n, examples=len(self.records)))

    def command(self, x, q, ref):
        z = state(x, q, ref)
        u = self.policy.step(len(self.rates), z)
        if len(self.rates) < H:
            self.rates.append(u.copy())
            self.states.append(z)
        return u

    def resolve(self, won):
        if self.waiting is not None and self.mode != 'frozen':
            self.records.append(sample(self.key, won, self.states, self.rates))
            self.memory.n += 1
        super().resolve(won)


class Rally(prior.Rally):
    def __init__(self, role, train):
        self.player = Player(role, train)

    def begin(self, sign):
        super().begin(sign)
        p = self.player
        if p.mode == 'reset':
            del p.records[p.initial:]
            p.memory.n = 0

    def step(self, receipt, x, q, ref):
        u = super().step(receipt, x, q, ref)
        p = self.player
        if self.recovering and p.waiting is not None:
            r = self.requests[-1]
            n = r['recovery']-r['tick']
            del p.states[n:]
            del p.rates[n:]
        return u


@contextmanager
def context():
    write = base._write
    def save(path, data):
        for f in (*SOURCES, Path(prior.earlier.__file__), Path(prior.__file__),
                  Path(archive.__file__), Path(__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path, data)
    with patch.object(game.allocation, 'ALLOCATION', prior.ALLOCATION), patch.multiple(
            base, ROOT=ROOT, ROLES=ROLES, Rally=Rally, _write=save), base.context():
        yield


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.run if slot < 4 else replay.run)(slot%4)
