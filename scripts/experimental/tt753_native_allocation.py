"""Native matched test of joint allocation on the historical TT708 course."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt752_bounded_response as L
from .tt4_transfer_trial import _read,_write,_hash

H,V = L.H,L.H.V
S,A,O = H.S,H.A,H.O
ROOT = Path('artifacts/tt753_native_allocation')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    L.check()
    src = L.ROOT/'summary.json'
    z = _read(src)
    assert z['advance']
    keys = [r['key'] for r in z['rows']['practice']]
    cases = []
    files = [Path(__file__),Path(L.__file__),L.PLAN,src,H.M.ROOT/'summary.json']
    for i,digest in enumerate(_read(H.M.ROOT/'summary.json')['results']['drive']['files']):
        f = H.M.ROOT/f'drive-{i:02}.json.gz'
        assert _hash(f)==digest
        files.append(f)
        for j,p in enumerate(_read(f)['points']):
            legs = [k for a,b,k in keys if i==a and j==b]
            if legs:
                cases.append(dict(parent=i,point=j,legs=legs,file=str(f),
                                  cost=p['windows'][legs[-1]]['t']+350*len(legs)))
    assert sum(len(c['legs']) for c in cases)==len(keys)==23
    _write(PLAN,dict(jobs=V.assign(cases),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All 23 flagged TT708 drive approaches from TT752. Native responses not yet '
        'seen for any correction there. Reissue original, globally scaled TT750, bounded '
        'TT752, matched norm TT752. Evaluate legal, openings and signed height changes. '
        'For limited compute reissue every new tape once more from its saved state. Same '
        'historical controls and nominal TT752 evidence already observed.',
        gate='Require bounded method to gain >=4 net over drive with <=1 lost, >=1 net '
        'over global scaling and >=5 mm median ball center lift before prioritizing that '
        'allocation for online study. Report retention of any original or scaled wins.'))


def check():
    p = _read(PLAN)
    L.check()
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


def branch(m,pt,leg):
    a = S.M.WORLD[0][0]
    w,c = pt['windows'][leg],pt['credit'][leg]
    t = w['t']+10
    d = pt['placements']['delivered'][leg]
    case = dict(leg=leg,arrival=A.receipts.arrival(pt['events'],d))
    drive = np.asarray(w['drive'])
    h,z,q = m.predict(w['x'],w['q'],w['prev'],w['ref'],drive)
    assert h<=H.CUT
    delta,lift = L.alternatives(m,z,q)
    state = O.save(a)
    results = []
    for j in (0,1,3,4):
        rec = V.N.execute(case,state,[dict(q=w['prev']),w],drive+delta[j],m.actor,True)
        rec['contact'] = L.V.contact(a.events,t)
        if not j:
            n = min(len(w['ticks']),len(rec['tape']))
            assert n>0 and rec['tape'][:n]==pt['actions'][t:t+n]
            assert rec['legal']==c['legal'] and rec['contact']==L.V.contact(pt['events'],t)
            if c['legal']:
                assert list(rec['landing'])==[e['location'] for e in pt['events']
                    if e['kind']=='legal_return' and e['side']==1][leg+1]
        results.append(rec)
    O.load(a,state)
    return dict(case,first=leg==0 and pt['opening_count']==0,h=h,time=z,lift=lift.tolist(),results=results)


def run(part):
    p = check()
    S.C.worker([part])
    m = H.Height()
    for c in p['jobs'][part]:
        f = ROOT/V.path(c).name
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]),patch.object(V,'branch',branch):
            rows,ticks = V.trial(m,c)
        _write(f,dict(protocol=_hash(PLAN),source=c,rows=rows,ticks=ticks,cpu=process_time()-start))
        print(c['parent'],len(rows),flush=True)


def report():
    p = check()
    files = [ROOT/V.path(c).name for c in sum(p['jobs'],[])]
    chunks = [_read(f) for f in files]
    assert all(z['protocol']==_hash(PLAN) for z in chunks)
    rows = sum((z['rows'] for z in chunks),[])
    paid = np.array([[a['legal'] for a in r['results']] for r in rows])
    z = np.array([[a['contact'] for a in r['results']] for r in rows],float)
    first = np.array([r['first'] for r in rows])
    lost = (paid[:,:1]&~paid).sum(0)
    change = z-z[:,:1]
    lift = np.nanmedian(change,axis=0)
    wins = paid.sum(0)
    stats = dict(legal=wins.tolist(),saves=(~paid[:,:1]&paid).sum(0).tolist(),lost=lost.tolist(),
        lost_scaled=(paid[:,1:2]&~paid).sum(0).tolist(),opening=paid[first].sum(0).tolist(),
        lift=lift.tolist(),paired=np.isfinite(change[:,:,0]).sum(0).tolist(),
        cpu=sum(a['cpu'] for a in chunks),
        advance=bool(wins[2]>=wins[0]+4 and lost[2]<=1 and wins[2]>wins[1] and lift[2,0]>=.005))
    print(len(rows),stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,files={f.name:_hash(f) for f in files}))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
