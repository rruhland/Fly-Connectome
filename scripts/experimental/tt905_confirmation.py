"""Confirm TT892 on 48 additional disjoint launches with no intervening practice."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt892_fresh_adjustment as C
from .tt4_transfer_trial import _read,_write,_hash

E,A,J = C.E,C.A,C.J
ROOT = Path('artifacts/tt905_confirmation')
PLAN = ROOT/'protocol.json'
LAST = C.ROOT/'carry-23.json.gz'
AUDIT = C.ROOT/'audit-carry.json'
SEED = 905121226
N = 48
ROLES = C.ROLES


def allocate():
    alloc = J.F.F.A.roster
    scan = alloc.S.C.NEAR.source.G
    original = scan.manifests
    def expanded(before):
        files = set(original(before=811))
        for folder in ROOT.parent.glob('tt[456789][0-9][0-9]_*'):
            if folder==ROOT:
                continue
            for pat in ('**/*protocol.json','*plan.json','*deck*.json','*allocation*.json',
                        '*starts.json','**/streak-*.json.gz','*enrollment.json'):
                files.update(folder.glob(pat))
        return sorted(files)
    with (patch.multiple(alloc,ROOT=ROOT,SEED=SEED,NEW={'panel':N}),
          patch.object(scan,'manifests',expanded)):
        decks,count = alloc.fresh_decks()
    return decks['panel'],count


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    with C.context():
        p = E.check()
        audit = _read(AUDIT)
        assert audit['protocol']==_hash(C.PLAN) and audit['auditor']==_hash(Path(A.__file__))
        s = audit['result']
        sources = [E.path('carry',i) for i in range(C.N)]
        assert [_hash(f) for f in sources]==s['files']
        assert len(s['scores'])==s['counts']['live']==24 and s['median']>=30 and s['zeros']<=1
    start = _read(LAST)['end']
    assert start['n']==s['end'] and len(start['lessons'])==s['lessons']
    deck,count = allocate()
    ids = [c['id'] for c in deck['assessment']]+deck['continuation_ids']
    assert len(set(ids))==len(set(deck['fingerprints'].values()))==N+16
    for d in _read(E.D.PLAN)['decks']+_read(E.X.PLAN)['decks']+[_read(E.PLAN)['deck'],p['deck']]:
        assert not set(deck['fingerprints'].values()).intersection(d['fingerprints'].values())
    assert all(c['exposure']==('compact' if i%2==0 else 'lateral') for i,c in enumerate(deck['assessment']))
    files = [Path(__file__),Path(C.__file__),C.PLAN,AUDIT,*sources]
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(seed=SEED,deck=deck,allocator_files=count,start=start,roles=ROLES,
        rule=p['rule'],pins=pins,controls=p['controls'],
        method='Start immediately from TT892 carry endpoint on 48 new measured '
        'starts with unchanged movement, correction and learning rules. '
        'Alternate compact and lateral TT478 in order. Live primary with '
        'online timing and competence throughout. Every legal near return '
        'adds one, opponent misses preserve the count, serves score zero, '
        'play to actual arm failure. No training or filtering between starts. '
        'Keep the broader workspace assessment separate.',
        gate='Median >=30 over all 48, at most two immediate failures, at '
        'most one in first 24. Report both halves separately. Measure replies '
        'against 99% and actual contact coverage. Compare carried vs cold '
        'over the first half by median, total and matched first change net. '
        'Keep results separate from TT892.'))
    print(count,_hash(PLAN),start['n'],flush=True)


@contextmanager
def context():
    with (patch.multiple(C,ROOT=ROOT,PLAN=PLAN,SEED=SEED,N=N,LAST=LAST),C.context()):
        yield


def report():
    A.report()
    f = ROOT/'summary.json'
    s = _read(f)
    q = s['results']['carry']
    s['panel_pass'] = q['median']>=30 and q['zeros']<=2 and q['halves'][0]['zeros']<=1
    print('48-start confirmation',s['panel_pass'],q['median'],q['zeros'],flush=True)
    _write(f,s)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with context():
            if cmd=='audit':
                A.run(sys.argv[2],int(sys.argv[3]),'follow' in sys.argv)
            elif cmd=='report':
                report()
            else:
                E.run(cmd,int(sys.argv[2]),'follow' in sys.argv)
