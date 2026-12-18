"""CL463. Writable outcome memory with one additional opportunity of credit."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import experience_attention as base,future_credit as earlier
from .experience_attention import game,replay,digest,_read,_write

ROOT = Path('artifacts/cl463_reply_value')
ALLOCATION = ROOT/'allocation.json'
ROLES = ('online','frozen','immediate','minus')
WARM = (base.ROOT/'fixed/live-1.json.gz',earlier.ROOT/'opposite/live-0.json.gz',
        earlier.ROOT/'neutral/live-1.json.gz')
CHOICES = np.array([-1,0,1])


def allocate():
    paths = [Path('artifacts')/f'tt{k}_roster/allocation.json' for k in ('2420_cl407','2421_cl428')]
    decks = [_read(p)['deck'] for p in paths]
    files = set(paths+[Path(__file__),ROOT/'PROTOCOL.md',game.allocation.ALLOCATION])
    cards = sum([d['assessment'][:12] for d in decks],[])
    extra = sum([d['continuation_ids'] for d in decks],[])
    ids = [c['id'] for c in cards]+extra
    known = _read(game.allocation.ALLOCATION)['deck']['fingerprints']
    assert set(ids).isdisjoint(map(int,known))
    assert set(ids).isdisjoint(base.fit.load(files)[0][:,0])
    def merge(key):
        return {k:v for d in decks for k,v in d[key].items() if int(k) in ids}
    deck = dict(assessment=cards,shots=merge('shots'),fingerprints=merge('fingerprints'),
                seed=31846300,continuation_ids=extra)
    assert len(set(deck['fingerprints'].values()))==len(set(ids))==56
    assert set(deck['fingerprints'].values()).isdisjoint(known.values())
    _write(ALLOCATION,dict(deck=deck,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


class Ledger:
    def __init__(self,immediate=False):
        self.keys,self.actions,self.scores = [],[],[]
        self.immediate = immediate
        self.link = None

    def observe(self,f,action,won):
        if self.link is not None:
            self.scores[self.link] = .5*(1.+float(won))
        self.keys.append(np.array(f))
        self.actions.append(action)
        self.scores.append(float(won))
        self.link = len(self.scores)-1 if won and not self.immediate else None

    def preference(self,f):
        if not self.keys:
            return np.zeros(3)
        delta = (np.asarray(self.keys)-f)/base.motor.SCALE[:6]
        distance = (delta**2).sum(1)
        weight = np.exp(-.5*(distance-distance.min()))
        y = np.asarray(self.scores)
        w = weight[:,None]*(np.asarray(self.actions)[:,None]==CHOICES)
        return (w.T@(y-np.average(y,weights=weight)))/(1.+w.sum(0))


def examples(observer):
    rows = []
    for path in WARM:
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        for g in d['games']:
            observations = [v for p in g['points'] for v in p['obs']]
            assert g['complete'] and len(g['requests'])==g['returns']+1
            for j,r in enumerate(g['requests']):
                x = observations[r['tick']][1]
                f = observer.predict(*game.game.motor.cam.features(x))
                assert r['clock']==60*f[2]
                sign = r['sign']
                if j==0 and path==WARM[1]:
                    sign = -sign
                if j==0 and path==WARM[2]:
                    sign = 0
                rows.append((f,sign,j<g['returns']))
    return rows


class Player(base.Player):
    def __init__(self,role,train):
        super().__init__('fixed',train)
        self.role = role
        self.ledger = Ledger(role=='immediate')
        if role!='minus':
            for row in examples(self.bank.observer):
                self.ledger.observe(*row)
            assert self.ledger.link is None
        self.waiting = None
        self.log = []

    def cue(self,h,sign):
        assert self.waiting is None
        f = self.bank.observer.predict(*game.game.motor.cam.features(h['x']))
        scores = self.ledger.preference(f)
        choice = int(CHOICES[np.argmax(scores)])
        self.waiting = (f,choice)
        self.log.append(dict(f=f.tolist(),key=choice,scores=scores.tolist(),n=self.memory.n))
        super().cue(h,choice)

    def resolve(self,won):
        if self.waiting is not None:
            if self.role in ('online','immediate'):
                self.ledger.observe(*self.waiting,won)
                self.memory.n += 1
            self.log[-1]['won'] = bool(won)
            self.waiting = None
        self.pending = None


class Rally(base.Rally):
    def __init__(self,role,train):
        self.player = Player(role,train)

    def step(self,receipt,x,q,ref):
        n = len(self.requests)
        u = super().step(receipt,x,q,ref)
        if len(self.requests)>n:
            self.requests[-1]['choice'] = self.player.log[-1].copy()
        return u


@contextmanager
def context():
    write = base._write
    def save(path,data):
        for p in (*WARM,Path(__file__),Path(earlier.__file__)):
            data['pins'][str(p.resolve().relative_to(Path.cwd()))] = digest(p)
        write(path,data)
    # The inherited correction buffer is never used by these fixed-rate queries.
    with patch.object(game.allocation,'ALLOCATION',ALLOCATION),patch.multiple(
            base,ROOT=ROOT,ROLES=ROLES,Rally=Rally,_write=save),base.context(),patch.object(
            base.Episodes,'read',lambda self,k:np.zeros((46,5))):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    if sys.argv[1]=='allocate':
        allocate()
    else:
        slot = int(sys.argv[1])
        with context():
            (game.run if slot<4 else replay.run)(slot%4)
