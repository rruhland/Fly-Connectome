"""CL487. Retrieve a local joint control law at each observation."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import reply_value as prior
from .reply_value import base, game, replay, digest, _read

ROOT = Path('artifacts/cl487_episode_servo')
ROLES = ('frozen', 'blind', 'reset', 'online')
SOURCES = tuple(Path('artifacts')/s for s in (
    'cl349_center_panel/center/live-0.json.gz', 'cl349_center_panel/frozen/live-1.json.gz',
    'cl384_live_consensus/frozen/live-0.json.gz', 'cl384_live_consensus/empirical/live-1.json.gz',
    'cl384_live_consensus/robust/live-2.json.gz'))
H = 46


def episode(key, won, angles, rates):
    n = min(H, len(angles))
    assert len(rates)==len(angles) and n
    q = np.repeat(np.asarray(angles[n-1])[None,:5], H, 0)
    q[:n] = np.asarray(angles[:n])[:, :5]
    u = np.zeros((H,5))
    u[:n] = np.asarray(rates[:n])[:, :5]
    return np.r_[key, float(won)], q, u


def history(observer):
    held = set(map(int,_read(prior.ALLOCATION)['deck']['fingerprints']))
    records = {}
    for path in SOURCES:
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        for g in data['games']:
            assert g['complete'] and len(g['requests'])==g['returns']+1
            assert all(p['card']['id'] not in held for p in g['points'])
            obs = [v for p in g['points'] for v in p['obs']]
            rates = [v for p in g['points'] for v in p['actions']]
            for j, r in enumerate(g['requests']):
                a = r['tick']
                b = min(a+H, r.get('recovery',len(obs)))
                f = observer.predict(*game.game.motor.cam.features(obs[a][1]))
                item = episode(np.r_[f,r['sign']], j<g['returns'],
                               [v[2] for v in obs[a:b]], rates[a:b])
                records[tuple(x.tobytes() for x in item)] = item
    return list(records.values())


class Readout:
    def __init__(self, records, key, blind=False):
        keys = np.stack([v[0] for v in records])
        dx = (keys-np.r_[key,1.])/np.r_[base.motor.SCALE,1.]
        cost = np.sum(dx**2,axis=1)
        idx = np.argsort(cost,kind='stable')[:48]
        self.distance = dx[idx]
        self.weight = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2,cost[idx[11]]*.5))
        q,u = [np.stack([records[i][k] for i in idx]) for k in (1,2)]
        self.u = base.motor.align(u,keys[idx,2],key[2])
        phase = np.minimum(H-1,keys[idx,2,None]/key[2]*np.arange(H))
        lo = phase.astype(int)
        mix = (phase-lo)[:,:,None]
        i = np.arange(len(idx))[:,None]
        self.q = (1.-mix)*q[i,lo]+mix*q[i,np.minimum(lo+1,H-1)]
        self.blind = blind

    def step(self, j, q):
        if j>=H:
            return np.zeros(5)
        d = self.distance
        if not self.blind:
            d = np.column_stack((d,(self.q[:,j]-q[:5])/.25))
        basis = np.column_stack((np.ones(len(d)), d))
        gram = basis.T@(self.weight[:,None]*basis)+np.diag([0.]+[.15]*d.shape[1])
        w = self.weight*(basis@np.linalg.solve(gram,np.eye(len(gram))[0]))
        return np.clip((w@self.u[:,j])/w.sum(),-.8,.8)


class Player(prior.Player):
    def __init__(self, mode, train):
        super().__init__('frozen', train)
        self.mode = mode
        self.records = history(self.bank.observer)
        self.initial = len(self.records)

    def cue(self, h, sign):
        assert self.waiting is None
        f = self.bank.observer.predict(*game.game.motor.cam.features(h['x']))
        scores = self.ledger.preference(f)
        direction = int(prior.CHOICES[np.argmax(scores)])
        self.key = np.r_[f,direction]
        self.waiting = (f, direction)
        self.clock = 60.*f[2]
        self.angles, self.rates = [], []
        self.policy = Readout(self.records,self.key,self.mode=='blind')
        self.log.append(dict(f=f.tolist(), key=direction, scores=scores.tolist(), n=self.memory.n,
                             examples=len(self.records)))

    def command(self, x, q, ref):
        u = self.policy.step(len(self.rates), q)
        if len(self.rates)<H:
            self.rates.append(u.copy())
            self.angles.append(q[:5].copy())
        return u

    def resolve(self, won):
        if self.waiting is not None and self.mode!='frozen':
            self.records.append(episode(self.key, won, self.angles, self.rates))
            self.memory.n += 1
        super().resolve(won)


class Rally(prior.Rally):
    def __init__(self, role, train):
        self.player = Player(role, train)

    def begin(self, sign):
        super().begin(sign)
        p = self.player
        if p.mode=='reset':
            del p.records[p.initial:]
            p.memory.n = 0

    def step(self, receipt, x, q, ref):
        active = self.active
        u = super().step(receipt, x, q, ref)
        # The recovery wrapper can override an issued rate. Exclude this
        # segment from memory just as in the initial demonstration data.
        if active and self.recovering and self.player.waiting is not None:
            r = self.requests[-1]
            n = r['recovery']-r['tick']
            del self.player.rates[n:]
            del self.player.angles[n:]
        return u


@contextmanager
def context():
    write = base._write
    def save(path, data):
        for f in (*prior.WARM,*SOURCES,Path(prior.earlier.__file__),Path(prior.__file__),Path(__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,data)
    with patch.object(game.allocation,'ALLOCATION',prior.ALLOCATION), patch.multiple(
            base,ROOT=ROOT,ROLES=ROLES,Rally=Rally,_write=save),base.context():
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.run if slot<4 else replay.run)(slot%4)
