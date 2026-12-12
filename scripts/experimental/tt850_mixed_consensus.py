"""Transfer the trio to two historical mixed decks outside the four discovery rosters."""
from pathlib import Path
from time import process_time
import sys
from . import tt848_lateral_consensus as M
from .tt4_transfer_trial import _read,_write,_hash

E,J,W = M.E,M.J,M.W
ROOT = Path('artifacts/tt850_mixed_consensus')
PLAN = ROOT/'protocol.json'
ROLES = M.ROLES
NAMES = ('TT614','TT708')
N = 12


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    f = M.ROOT/'pilot.json'
    pilot = _read(f)
    assert not pilot['advance'] and pilot['results']['trio']['replies']==381
    warm = J.ROOT/'carry-23.json.gz'
    start = _read(warm)['end']
    assert start['n']==[96,3082]
    files = [f,warm,Path(__file__),M.PLAN,Path(M.__file__),W.PLAN,E.PLAN,J.PLAN,
             Path(J.__file__),Path(J.F.X.__file__),Path(J.C.__file__),Path(J.S.match.__file__)]
    seen = set().union(*(set(d['fingerprints'].values()) for d in _read(M.PLAN)['decks']))
    decks = []
    for name in NAMES:
        src, = ROOT.parent.glob(name.lower()+'_*/protocol.json')
        d = _read(src)['deck']
        ids = set(d['fingerprints'].values())
        assert len(ids)==40 and not ids.intersection(seen)
        seen |= ids
        assert all(v['exposure']==('compact' if i%2==0 else 'lateral')
                   for i,v in enumerate(d['assessment']))
        decks.append(d)
        files.append(src)
    _write(PLAN,dict(start=start,names=NAMES,decks=decks,n=N,roles=ROLES,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT848 lateral pilot doubled returns, median up 9.5, missed '
        'reply criterion by 0.04 percentage points. No TT848 extension. '
        'Assess distribution transfer and opponent reliability separately '
        'on first twelve alternating starts in two different historical '
        'mixed decks, no launch overlap with discovery. Both arms and both '
        'decks start from TT811 endpoint and carry independently through '
        'twelve full games per block. Direct TT847 trio vs TT806, same '
        'public timing learner, all live, no controller or opponent edits. '
        'Assess both widths and report each arm fully. Not qualification.',
        gate='Consider a new preassigned fresh panel if aggregate median >=25, '
        '>=4 higher than old, >=10 reaching 30, higher lateral median and '
        'no drop in games reaching 30. Require <=1 immediate, no more than '
        'old, >=99% replies across the 24 and >=99% pooled with TT848 trio. '
        'Report paired first differences and action verification separately.'))


def check():
    p = _read(PLAN)
    for f in (PLAN,W.PLAN,M.PLAN,E.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    return p


def path(n,i,role):
    return ROOT/f'{role}-{n}-{i:02}.json.gz'


def run(slot):
    p = check()
    n,role = slot//2,ROLES[slot%2]
    J.S.C.worker([slot])
    J.S.M.WORLD[0][0].max_steps = 1000000
    m = M.Motor() if role=='trio' else M.D.Motor()
    deck,state = p['decks'][n],p['start']
    for i in range(N):
        f = path(n,i,role)
        now = process_time()
        if f.exists():
            g = _read(f)
            assert g['protocol']==_hash(PLAN) and g['role']==role and g['panel']==n
        else:
            g = J.F.X.native(i,deck,m,J.C.Memory('carry',state))
            g.update(protocol=_hash(PLAN),role=role,panel=n)
        assert g['start']==state and g['index']==i
        assert J.S.match.verify_stream(g,deck,i)==g['returns']
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        copy,trace = J.verify(g,m,J.C.Memory('carry',state),True)
        state = copy.state()
        assert state==g['end']
        if f.exists():
            assert g['trace']==trace
        else:
            _write(f,dict(g,trace=trace,cpu=process_time()-now))
        print(n,i,role,g['returns'],state['n'],flush=True)


def report():
    p = check()
    results,files,cpu = {},{},0.
    for role in ROLES:
        total,panels = [],[]
        replies = faults = 0
        for n,deck in enumerate(p['decks']):
            state = p['start']
            scores = []
            for i in range(N):
                f = path(n,i,role)
                files[f.name] = _hash(f)
                g = _read(f)
                assert g['start']==state and g['protocol']==_hash(PLAN)
                assert g['panel']==n and g['index']==i and g['role']==role
                assert J.S.match.verify_stream(g,deck,i)==g['returns']
                assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
                for pt in g['points']:
                    for o in J.C.rally_outcomes(pt['events']):
                        replies += int(o['powered'])
                        faults += int(not o['legal'])
                cpu += g['cpu']
                state = g['end']
                scores.append(g['returns'])
            panels.append(E.stats(scores))
            total.extend(scores)
        assert faults==len(total)
        results[role] = dict(E.stats(total),panels=panels,replies=replies,rate=replies/sum(total))
    a,b = (results[r] for r in ROLES)
    old = _read(M.ROOT/'pilot.json')['results']['trio']
    rate = (a['replies']+old['replies'])/(a['total']+old['total'])
    ok = (a['median']>=max(25,b['median']+4) and a['lateral']>b['lateral']
          and a['reached']>=max(10,b['reached']) and a['zeros']<=min(1,b['zeros'])
          and min(rate,a['rate'])>=.99)
    print(a,b,rate,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results,files=files,
                                   cpu=cpu,combined_rate=rate,advance=ok))


if __name__=='__main__':
    arg = sys.argv[1]
    if arg in ('design','report'):
        globals()[arg]()
    else:
        with J.context():
            run(int(arg))
