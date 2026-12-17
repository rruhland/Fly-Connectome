"""CL399. Isolate retained adaptation from a common two-game initialization."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import early_intent as prior
from .early_intent import game,replay,digest,_read,_write

ROOT = Path('artifacts/cl399_intent_transfer')
ROLES = ('continue','fixed','reset','wait')
WARM = prior.ROOT/'learn/live-0.json.gz'
ORIGINAL = game.allocation.ALLOCATION


def start():
    # Use only the first two games' recorded public feature and motor labels.
    model = prior.Teacher()
    for g in _read(WARM)['games'][:2]:
        for r in g['requests']:
            if 'lesson' in r:
                v = r['lesson']
                assert model.n==v['n']
                model.observe(np.asarray(v['x']),np.asarray(v['target']))
    return model


class Rally(prior.Rally):
    def __init__(self,arm,role):
        assert role in ROLES
        super().__init__(arm,'wait' if role=='wait' else 'learn')
        self.variant = role
        if role!='wait':
            self.policy = start()
        self.warm = deepcopy(self.policy)
        if role=='fixed':
            self.policy.observe = lambda f,y:None

    def begin(self,sign):
        if self.variant=='reset':
            self.policy = deepcopy(self.warm)
        super().begin(sign)


def check(arm,data,deck,ready):
    from scripts.experimental import tt462_streak_witness as feed
    assert data['feeds_sha256']==digest(feed.motor.G.FEEDS)
    agent = Rally(arm,data['role'])
    stride,lo,hi = agent.player.bank.limits[:,:5]
    assert len(data['games'])==len(deck['assessment'])==16
    for i,g in enumerate(data['games']):
        agent.begin((-1,1)[i%2])
        for k,p in enumerate(g['points']):
            card,shot = feed.required_serve(deck,i,k)
            assert p['card']==card and p['shot']==shot
            agent.point()
            ref = np.asarray(ready[:5])
            paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
            for j,((receipt,x,q,r),u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
                assert receipt==(j in paid)
                np.testing.assert_array_equal(ref,r)
                cmd = agent.step(receipt,x,np.array(q),ref)
                assert np.max(abs(cmd))<=.8
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
                ref = np.clip(ref+stride*cmd,lo,hi)
        assert g['requests']==agent.requests and g['history']==agent.player.memory.memory.n


def deck_for(panel,files):
    paths = [ORIGINAL,game.roster.source(0),game.roster.source(1)]
    files.update(paths)
    decks = [_read(p)['deck'] for p in paths]
    seen = {}
    for d in decks:
        f = d['fingerprints']
        assert set(f).isdisjoint(seen) and set(f.values()).isdisjoint(seen.values())
        seen.update(f)
    return decks[1+panel]


@contextmanager
def context(panel):
    folder = ROOT/str(panel)
    folder.mkdir(exist_ok=True)
    def deck(files):
        return deck_for(panel,files)
    def save(path,d):
        d['pins'].pop(str(folder/'PROTOCOL.md'),None)
        files = {Path(__file__),WARM,ROOT/'PROTOCOL.md',prior.ROOT/'results.json'}
        files.update(Path(m.__file__) for m in (game,prior,prior.fast,prior.fast.live,prior.fast.ensemble,
                   prior.fast.ensemble.job,prior.fast.ensemble.forecast,game.source,replay))
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    def sha(path):
        return digest(ROOT/'PROTOCOL.md' if Path(path)==folder/'PROTOCOL.md' else path)
    with (patch.multiple(game,ROOT=folder,ROLES=ROLES,player=Rally,deck_for=deck,_write=save,digest=sha),
          patch.multiple(replay,ROOT=folder,ROLES=ROLES,_write=save,check=check),
          patch.object(game.allocation,'ALLOCATION',game.roster.source(panel))):
        yield


if __name__=='__main__':
    s = int(sys.argv[1])
    panel,index = divmod(s,8)
    assert _read(prior.ROOT/'results.json')['passed']
    if panel:
        assert panel==1 and _read(ROOT/'0/results.json')['decision']['advance']
    with context(panel):
        (game.run if index<4 else replay.run)(index%4)
