"""Mixed practice on fresh assignments continuing the TT934 online player."""
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import sys
from . import tt934_early_games as Y,tt905_confirmation as D
from .tt4_transfer_trial import _read,_write,_hash

G = Y.G
ROOT = Path('artifacts/tt957_mixed_practice')
PLAN = ROOT/'protocol.json'
N = 24
SEED = 957121226


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(Y.PLAN)
    last = Y.ROOT/'early-23.json.gz'
    report = Y.ROOT/'early.json'
    assert _hash(last)==_read(report)['files'][-1]
    files = [Y.PLAN,report,last,D.PLAN,Path(__file__),Path(D.__file__),Path(Y.__file__)]
    with patch.multiple(D,ROOT=ROOT,SEED=SEED,N=N):
        deck,count = D.allocate()
    ids = [c['id'] for c in deck['assessment']]+deck['continuation_ids']
    assert len(set(ids))==len(set(deck['fingerprints'].values()))==N+16
    for source in (p,D.C.PLAN,D.PLAN):
        old = source if isinstance(source,dict) else _read(source)
        assert not set(deck['fingerprints'].values()).intersection(old['deck']['fingerprints'].values())
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(seed=SEED,deck=deck,allocator_files=count,pins=pins,
        start=_read(last)['end'],indices=list(range(N)),roles=['early'],
        method='24 fresh practice starts in order continuing the TT934 '
        'early endpoint, online updates on every approach. TT817 full '
        'rotating continuous mixed course, native physical replies with '
        'fallback. Opponent misses preserve, no serve score, through '
        'actual arm loss. Public verification. Separate from TT478.',
        decision='Inspect the share of right cues among faults with '
        'TT919 right eligibility. Count high using TT934 energy flag '
        'and left by route. For at least eight failures in a family '
        'pursue a targeted acquisition study. Otherwise prioritize '
        'shared skills. Practice only, no qualification.'))
    print(count,_hash(PLAN),flush=True)


def report():
    p = _read(PLAN)
    s = _read(ROOT/'early.json')
    assert s['protocol']==_hash(PLAN) and len(s['files'])==N
    state = p['start']
    groups = Counter()
    misses = Counter()
    faults = []
    for i,h in enumerate(s['files']):
        f = ROOT/f'early-{i:02}.json.gz'
        assert _hash(f)==h
        g = _read(f)
        assert g['start']==state and g['complete']
        state = g['end']
        for j,pt in enumerate(g['points']):
            for k,c in enumerate(pt['credit']):
                v = c.get('eligibility') or {}
                group = next((r for r in ('early','right','route') if v.get(r)),'other')
                groups[group] += 1
                if not c['legal']:
                    misses[group] += 1
                    faults.append([i,j,k,group])
    assert len(faults)==N and sum(groups.values())==N+s['stats']['total']
    result = dict(protocol=_hash(PLAN),report=_hash(ROOT/'early.json'),
                  groups=dict(groups),failed=dict(misses),faults=faults)
    print(s['stats'],s['coverage']['reply_rate'],s['coverage']['actual'],groups,misses)
    _write(ROOT/'summary.json',result)


if __name__=='__main__':
    if sys.argv[1]=='run':
        with patch.multiple(Y,ROOT=ROOT,PLAN=PLAN,ROLES=('early',),INDICES=list(range(N))),Y.context():
            G.run('early',int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
