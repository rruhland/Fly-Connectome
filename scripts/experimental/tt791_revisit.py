"""Freeze earlier and later learned states and replay complete earlier rosters."""
from pathlib import Path
from time import process_time
import sys
from . import tt790_memory_audit as A, tt788_combined as B
from .tt4_transfer_trial import _read,_write,_hash

M,C,X = A.M,A.C,A.X
ROOT = Path('artifacts/tt791_revisit')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = A.ROOT/'summary.json'
    assert _read(src)['stable']
    files = [Path(v.__file__) for v in (A,B,M,C,X,M.G,C.H)]
    files += [Path(__file__),A.PLAN,src,C.PLAN,X.PLAN,M.PLAN]
    for name in B.ROSTERS:
        files += [B.baseline(name,i) for i in range(24)]
    last = [paths[-1] for paths in A.archives()]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files+last},
        memory=[_read(f)['end'] for f in last],
        method='TT790 found two changes in earlier activation decisions after 72 games. '
        'Compare frozen memory immediately after each historical roster to final memory. '
        'Reconstruct all active commands for all 24 complete games on each earlier deck. '
        'Original physical recordings may only be used on full equality. Replay differences '
        'live from launch. No learning on revisits, no score credited as fresh or online.',
        gate='For behavioral retention require no median decline or extra zero, at least '
        '95% earlier total on both panels. Report every changed game including losses.'))


def run(idx):
    name = B.ROSTERS[idx]
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    deck = _read((C.PLAN,X.PLAN)[idx])['deck']
    M.S.C.worker([idx])
    M.S.M.WORLD[0][0].max_steps = 1000000
    motor = M.G.L.D.Field()
    start = process_time()
    reports = []
    for when in (idx,2):
        state = p['memory'][when]
        mem = M.Clock('locked',state)
        games,sources = [],[]
        for i in range(24):
            base = B.baseline(name,i)
            files = [base]+sorted(ROOT.glob(f'{name}-{i:02}-*.json.gz'))
            for f in files:
                g = _read(f)
                check = C.verify(g,motor,mem)
                if check is not None:
                    break
            else:
                g = X.native(i,deck,motor,mem)
                assert g['start']==g['end']==state
                check = C.verify(g,motor,mem,True)
                f = ROOT/f'{name}-{i:02}-{when}.json.gz'
                _write(f,dict(g,protocol=_hash(PLAN),trace=check[1]))
            assert check[0].state()==mem.state()==state
            assert g['complete'] and M.S.match.verify_stream(g,deck,i)==g['returns']
            count = 0
            for pt in g['points']:
                w = C.R.W.W
                count = w.validate_record(dict(stats=w.native_stats(pt['events'])),pt,count)['closing']
            assert count==g['returns']
            games.append(count)
            sources.append(dict(file=str(f),sha256=_hash(f),original=f==base))
        reports.append(dict(**C.R.brief(games),sources=sources))
    old,new = reports
    ok = new['median']>=old['median'] and new['zeros']<=old['zeros'] and new['total']>=.95*old['total']
    print(name,ok,old['median'],new['median'],old['total'],new['total'],
          [(i,a,b) for i,(a,b) in enumerate(zip(old['scores'],new['scores'])) if a!=b])
    _write(ROOT/f'{name}.json',dict(protocol=_hash(PLAN),earlier=old,later=new,stable=ok,cpu=process_time()-start))


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with M.context():
            run(int(sys.argv[1]))
