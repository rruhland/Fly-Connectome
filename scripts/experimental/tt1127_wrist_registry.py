"""Account for TT562's internal additions to TT1126's supplied exclusion list."""
from pathlib import Path
from unittest.mock import patch

from . import tt1126_wrist_fresh as N
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1127_wrist_registry')
REPORT = ROOT/'summary.json'


def audit():
    p = N.checked()
    supplied = _read(N.ROOT/'sources.json.gz')
    assert all(_hash(Path(k))==v for k,v in supplied.items())
    registry = set(map(Path,supplied))
    # TT562 adds earlier stock games in addition to the supplied manifest set.
    # Reconstruct those additions without changing the sealed TT1126 plan.
    internal = {f for d in ROOT.parent.glob('tt[45][0-9][0-9]_*')
                for f in d.glob('**/fresh-*-stock.json.gz')} - registry
    assert len(registry)+len(internal)==p['allocator_files']
    alloc = N.C.source.J.F.F.A.roster
    scan = alloc.S.C.NEAR.source.G
    with (patch.multiple(alloc,ROOT=N.ROOT,SEED=N.SEED,NEW={'panel':N.N}),
          patch.object(scan,'manifests',lambda before:sorted(registry|internal))):
        decks,count = alloc.fresh_decks()
    assert count==p['allocator_files'] and decks['panel']==p['deck']
    ROOT.mkdir(exist_ok=True)
    _write(REPORT,dict(protocol=_hash(N.PLAN),auditor=_hash(Path(__file__)),
                       supplied=len(registry),total=count,identical=True,
                       internal={str(f):_hash(f) for f in sorted(internal)}))
    print('reproduced',len(registry),len(internal),count,flush=True)


if __name__=='__main__':
    audit()
