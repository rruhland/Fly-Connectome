"""CL136. Disjoint test for the two-stage stroke."""
from contextlib import contextmanager
import multiprocessing as mp
import os
from pathlib import Path
import sys
from unittest.mock import patch
from . import prepared_only as candidate, high_deck as prior
from .prepared_only import job, trace, ROLE, digest
from .high_deck import _read, _write, old

ROOT = Path('artifacts/cl136_prepared_fresh')
PLAN = ROOT/'PROTOCOL.md'
RESERVE = ROOT.parent/'tt2407_cl136_roster'
DECK = RESERVE/'allocation.json'
SOURCE = ROOT/'sources.json.gz'
SEED = 31636000


def validate(deck):
    prior.validate(deck)
    a = _read(prior.DECK)['deck']['fingerprints']
    b = deck['fingerprints']
    assert set(a).isdisjoint(b) and set(a.values()).isdisjoint(b.values())


def design():
    from scripts.experimental import tt1126_wrist_fresh as alloc
    assert not DECK.exists()
    proof = candidate.ROOT/'results.json'
    result = _read(proof)
    assert result['passed'] and all(digest(f)==h for f,h in result['pins'].items())
    with patch.multiple(alloc,ROOT=RESERVE,SEED=SEED,N=16):
        deck,count,sources = alloc.allocate()
    validate(deck)
    _write(SOURCE,sources)
    RESERVE.mkdir(exist_ok=True)
    files = (SOURCE,PLAN,Path(__file__),Path(alloc.__file__),prior.DECK,proof,job.face.DATA)
    _write(DECK,dict(deck=deck,seed=SEED,allocator_files=count,study=str(PLAN),
       pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(count,[r['id'] for r in deck['assessment']])


@contextmanager
def context():
    cfg = dict(ROOT=ROOT,PLAN=PLAN,deck=sys.modules[__name__])
    with (patch.multiple(job.stock,**cfg),
          patch.multiple(job,**cfg,Motor=candidate.Motor,Preparation=candidate.Preparation,
                         protocol=candidate.protocol)):
        yield


def worker(slot,role,action):
    with context():
        if action=='replay':
            trace.run(slot,role)
        elif role=='stock':
            job.stock.run(slot,role)
        else:
            job.run(slot,role)


def batch(action):
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1730_approach_history,tt1188_switch_witness
    assert action in ('play','replay') and len(os.listdir('/proc/self/task'))==1
    jobs = []
    with context():
        for role in (('stock',ROLE) if action=='play' else (ROLE,)):
            for slot in range(4):
                path = job.folder(slot,role)
                done = path/('fixed.json' if role=='stock' else 'choices.json')
                if action=='replay':
                    done = path.parent/'prepared.json'
                if not done.exists():
                    jobs.append((slot,role,action))
    if jobs:
        with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
            pool.starmap(worker,jobs,chunksize=1)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    design() if sys.argv[1]=='allocate' else batch(sys.argv[1])
