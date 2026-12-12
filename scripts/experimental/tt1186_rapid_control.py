"""Fresh, matched broad-practice starts for the TT817 and rapid partners."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt994_mixed_reflex as T,tt1126_wrist_fresh as A,tt1185_switch_audit as metrics
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1186_rapid_control')
PLAN = ROOT/'protocol.json'
G = T.G
N = 12


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    with patch.multiple(A,ROOT=ROOT,SEED=11861212,N=N):
        deck,count,sources = A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    last = T.ROOT/'prior-23.json.gz'
    assert _hash(last)==_read(T.ROOT/'prior.json')['files'][-1]
    p = _read(T.PLAN)
    files = [Path(__file__),Path(T.__file__),Path(A.__file__),Path(metrics.__file__),metrics.PLAN,
             ROOT/'sources.json.gz',last,T.PLAN,T.ROOT/'prior.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    for path in (A.PLAN,A.T.PLAN,T.PLAN,Path('artifacts/tt1170_shared_streaks/protocol.json')):
        assert not set(deck['fingerprints'].values()).intersection(_read(path)['deck']['fingerprints'].values())
    _write(PLAN,dict(deck=deck,pins=p['pins'],indices=list(range(N)),roles=['prior'],
        allocator_files=count,start=_read(last)['end'],
        method='12 fresh starts, incumbent direct motor from TT994 prior endpoint. '
        'TT817 reactive mixed partner. Continuous memory through actual failures '
        'only, partner misses preserve and serves unpaid. Exclude wrist games. '
        'Compare with a separately pinned partner using the same deck, '
        'camera and body, same starting memory, separate online experience. '
        'Neither panel is qualification. All new assignment and continuation '
        'IDs are practice after enrollment.',
        gate='Evaluate received changes with TT1185. A new partner must '
        'preserve openings, increase multiple-change share by >=10 percentage '
        'points, include both side crossings and pace changes, and answer '
        '>=99% to promote. Check actual high and lateral touches and '
        'repeated changes separately. Report all 12 complete scores.'))


def run(slot):
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,N=N,ROLES=('prior',)):
        T.run('prior',int(slot))


def report():
    p = _read(PLAN)
    receipt = _read(ROOT/'prior.json')
    games = []
    for i,h in zip(p['indices'],receipt['files'],strict=True):
        f = ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        g = _read(f)
        assert g['start']==(games[-1]['end'] if games else p['start'])
        assert g['protocol']==_hash(PLAN)
        games.append(g)
    s = metrics.summarize(metrics.records(games))
    print(receipt['stats'],s['multiple'],s['cross'],s['repeated'],receipt['coverage']['reply_rate'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=_hash(ROOT/'prior.json'),
        stats=receipt['stats'],switches=s,rate=receipt['coverage']['reply_rate']))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
