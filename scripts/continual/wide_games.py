"""CL140. Fresh native matches with and without a single signed turn."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch
from . import wide_opening as guide, prepared_fresh as prior, opening as player, high_trace
from .opening import _read,_write,digest,live

ROOT = Path('artifacts/cl140_wide_games')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('stock','wide')
ORIGINAL = player.protocol
BASE = live.base.motion


class Deck:
    old = prior.old
    __file__ = __file__

    def __init__(self,k):
        assert k in (0,1)
        self.k = k
        self.SEED = 31640000+k*1000
        self.root = ROOT/f'panel-{k}'
        self.reserve = ROOT.parent/f'tt{2408+k}_cl140_roster'
        self.DECK = self.reserve/'allocation.json'

    def validate(self,deck):
        prior.validate(deck)
        b = deck['fingerprints']
        for path in ([prior.DECK,Deck(0).DECK] if self.k else [prior.DECK]):
            a = _read(path)['deck']['fingerprints']
            assert set(a).isdisjoint(b) and set(a.values()).isdisjoint(b.values())

    def allocate(self):
        from scripts.experimental import tt1126_wrist_fresh as alloc
        assert not self.DECK.exists()
        proof = ROOT/'panel-0'/'results.json' if self.k else guide.ROOT/'results.json'
        report = _read(proof)
        assert report['continue'] if self.k else report['passed']
        assert all(digest(f)==v for f,v in report['pins'].items())
        with patch.multiple(alloc,ROOT=self.reserve,SEED=self.SEED,N=16):
            deck,count,sources = alloc.allocate()
        self.validate(deck)
        self.root.mkdir(exist_ok=True)
        src = self.root/'sources.json.gz'
        _write(src,sources)
        self.reserve.mkdir(exist_ok=True)
        files = (src,PLAN,Path(__file__),Path(alloc.__file__),prior.DECK,proof,Path(guide.__file__))
        _write(self.DECK,dict(deck=deck,seed=self.SEED,allocator_files=count,study=str(PLAN),
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
        print(count,[r['id'] for r in deck['assessment']],flush=True)

    @contextmanager
    def context(self,role):
        from scripts.experimental import tt1730_approach_history as opt
        assert role in ROLES
        def motion(F,tick,limits,bank,amount):
            assert amount==0.
            x = opt.flight(tick['x'])[0]
            return BASE(F,tick,limits,bank,-.06*guide.correction(x))
        def protocol(slot,fixture):
            assert fixture=='stock'
            spec = ORIGINAL(slot,fixture)
            spec['gate'] = f'CL140 {role} panel {self.k}'
            spec['pins'][str(Path(opt.__file__).relative_to(Path.cwd()))] = digest(opt.__file__)
            return spec
        with (patch.multiple(player,ROOT=self.root/role,PLAN=PLAN,deck=self,protocol=protocol),
              patch.object(live.base,'motion',motion if role=='wide' else BASE)):
            yield


def worker(k,slot,role,replay):
    with Deck(k).context(role):
        if replay:
            os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
            with patch.object(high_trace.replay.rd,'ROOT',player.folder(slot,'stock').parent):
                high_trace.replay.capture('prepared')
        else:
            player.run(slot,'stock')


def batch(k):
    import multiprocessing as mp
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1730_approach_history,tt1188_switch_witness
    deck = Deck(k)
    assert deck.DECK.exists() and len(os.listdir('/proc/self/task'))==1
    for replay in (False,True):
        todo = []
        for role in (('wide',) if replay else ROLES):
            with deck.context(role):
                for i in range(4):
                    path = player.folder(i,'stock')
                    done = path.parent/'prepared.json' if replay else path/'fixed.json'
                    if not done.exists():
                        todo.append((k,i,role,replay))
        if todo:
            with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
                pool.starmap(worker,todo,chunksize=1)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    index = int(sys.argv[2])
    if sys.argv[1]=='allocate':
        Deck(index).allocate()
    else:
        assert sys.argv[1]=='play'
        batch(index)
