"""Measure the combined net and endline responses in complete online play."""
from pathlib import Path
from time import process_time
from statistics import median
from collections import Counter
import sys
import numpy as np
from . import tt836_clearance_memory as Q
from .tt4_transfer_trial import _read,_write,_hash

J,N = Q.J,Q.N
T,D,H = N.T,N.D,N.H
ROOT = Path('artifacts/tt837_flight_envelope')
PLAN = ROOT/'protocol.json'


def flight(m,x,q,prev,ref,d):
    _,path,off,_ = N.W.feature(m,x,q,prev,ref,d)
    if np.linalg.norm(off)>=.070:
        return
    z = N.B.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
    if H.forecast(x,z)<H.CUT:
        return N.response(m,x,q,prev,ref,d)
    if N.B.estimate(x,z)[0]>1.31:
        return T.response(m,x,q,prev,ref,d)


class Motor(D.Motor):
    def readout(self,memory,x,q,prev,ref,d):
        d,e = super().readout(memory,x,q,prev,ref,d)
        if isinstance(memory,J.C.Memory):
            r = flight(self,x,q,prev,ref,d)
            if r is not None:
                u,note = r
                assert note['role'] in ('lift','long')
                return d+u,dict(e,flight=note)
        return d,e


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(N.ROOT/'summary.json')
    assert not s['advance'] and s['physical']['saved'][1]==4
    files = [Path(m.__file__) for m in (Q,J,J.F,J.F.X,N,N.W,N.W.L,N.R,T,H,D,D.M,J.C,J.G,J.T,J.S.match)]
    files += [Path(__file__),J.PLAN,D.PLAN,H.L.PLAN,D.P.H.MODEL,J.G.L.D.BANK,D.P.G.B.BANK,
              *[v for m in (N,T,D,J,H) for v in (m.ROOT/'summary.json',m.PLAN)]]
    p,q = _read(D.PLAN),_read(J.PLAN)
    names = list(D.NAMES)+['TT811']
    decks = [p['decks'][k] for k in D.NAMES]+[q['deck']]
    starts = [p['starts'][k] for k in D.NAMES]+[q['start']]
    _write(PLAN,dict(names=names,decks=decks,starts=starts,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='New joint test after TT818 and TT835 missed individual gates. '
        'Historical TT806 and TT811, development results known including '
        'physical subset and overlap. Use fixed TT835 lift on physical net '
        'height <1.06 m, otherwise TT818 braking for long depth >1.31 m, '
        'only with predicted radius <70 mm. No strength tuning or learned '
        'net trigger. TT775 online timing and original start state per roster '
        'with continuous updates. Every altered game live through arm fault '
        'including opponent misses and scoreless new serves. Reuse unchanged '
        'trajectories only after all commands and activations checked. No '
        'planner, no fresh qualification. First 12 in each roster for pilot.',
        gate='Extend to 24 each if pooled pilot has positive net first changes, '
        'no new immediate losses, >=99% powered replies, and at least as many '
        'reaching 30 as old with no drop in median OR at least two additional '
        'games reaching 30, under same safety and net requirements. Final '
        'require >=4 net first gains, >=99% replies, no new immediate losses, '
        'higher median pooled and lateral and >=4 additional reaching 30. '
        'Report all individual roster scores, medians and totals.'))


def check():
    for f in (PLAN,H.L.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    return _read(PLAN)


def path(n,i):
    return ROOT/f'game-{n}-{i:02}.json.gz'


def first(a,b):
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        assert p['shot']==q['shot'] and p['card']==q['card']
        if p['actions']==q['actions']:
            assert p['events']==q['events'] and p['placements']==q['placements']
            continue
        t = next(t for t,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y)
        k = max(k for k,w in enumerate(p['windows']) if w['t']<=t)
        v,w = p['windows'][k],q['windows'][k]
        n = t-v['t']+1
        assert n>=7 and v['t']==w['t'] and v['pre']==w['pre'] and v['ticks'][:n]==w['ticks'][:n]
        c,d = [r['credit'][k] for r in (p,q)]
        def receipt(r):
            return N.W.A.receipts.arrival(r['events'],r['placements']['delivered'][k])
        assert receipt(p)==receipt(q)
        role = (c['eligibility'] or {}).get('flight',{}).get('role')
        if role is None:
            assert bool((c['eligibility'] or {}).get('slow'))!=bool((d['eligibility'] or {}).get('slow'))
        return dict(j=j,k=k,role=role or 'clock',delta=int(c['legal'])-int(d['legal']),
                    paid=[c['legal'],d['legal']],count=p['opening_count']+k)
    assert a['returns']==b['returns'] and len(a['points'])==len(b['points'])


def run(n,limit):
    p = check()
    if limit==24:
        assert _read(ROOT/'pilot.json')['advance']
    J.S.C.worker([n])
    J.S.M.WORLD[0][0].max_steps = 1000000
    deck = p['decks'][n]
    mem = J.C.Memory('carry',p['starts'][n])
    m = Motor()
    for i,source in enumerate(_read(H.L.PLAN)['sources'][n][:limit]):
        old = _read(Path(source))
        f = path(n,i)
        now = process_time()
        initial = mem.state()
        if f.exists():
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['start']==initial and z['source']==_hash(Path(source))
            g = z['live'] or old
        else:
            candidate = J.verify(old,m,mem)
            live = None if candidate else J.F.X.native(i,deck,m,mem)
            if live:
                live['protocol'] = _hash(PLAN)
            z = dict(protocol=_hash(PLAN),start=initial,source=_hash(Path(source)),live=live)
            g = live or old
        assert J.S.match.verify_stream(g,deck,i)==g['returns']
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        copy,trace = J.verify(g,m,J.C.Memory('carry',initial),bool(z['live']))
        if z['live']:
            assert copy.state()==g['end']
            if not f.exists():
                assert copy.state()==mem.state()
        mem = copy
        delta = first(g,old)
        record = dict(trace=trace,change=delta,end=mem.state(),index=i,panel=n,
                      score=g['returns'],base=old['returns'])
        if f.exists():
            assert all(z[k]==v for k,v in record.items())
        else:
            _write(f,dict(z,**record,cpu=process_time()-now))
        print(n,i,g['returns'],old['returns'],bool(z['live']),delta and delta['delta'],flush=True)


def stats(scores):
    return dict(scores=scores,median=median(scores),total=sum(scores),zeros=scores.count(0),
                reached=sum(v>=30 for v in scores),lateral=median(scores[1::2]),compact=median(scores[::2]))


def report(limit):
    p = check()
    sources = _read(H.L.PLAN)['sources']
    games,base,panels,files = [],[],[],{}
    changes,counts = [],Counter()
    cpu = 0.
    for n in range(4):
        scores,earlier = [],[]
        state = p['starts'][n]
        for i in range(limit):
            f = path(n,i)
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['start']==state and z['index']==i and z['panel']==n
            state = z['end']
            src = Path(sources[n][i])
            assert _hash(src)==z['source']
            g = z['live'] or _read(src)
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            assert J.S.match.verify_stream(g,p['decks'][n],i)==z['score']
            assert g['points'][0]['card']['exposure']==('lateral' if i%2 else 'compact')
            for pt in g['points']:
                for c,o in zip(pt['credit'],J.C.rally_outcomes(pt['events']),strict=True):
                    assert c['legal']==o['legal']
                    counts['answers'] += int(o['powered'])
                    counts['faults'] += int(not o['legal'])
                    a = (c['eligibility'] or {}).get('flight')
                    if a:
                        counts[a['role']] += 1
                        counts[a['role']+'_legal'] += int(o['legal'])
            if z['change']:
                changes.append(dict(z['change'],panel=n,index=i))
            scores.append(z['score'])
            earlier.append(z['base'])
            files[f.name] = _hash(f)
            cpu += z['cpu']
        games.extend(scores)
        base.extend(earlier)
        panels.append(dict(old=stats(earlier),new=stats(scores)))
    assert counts['faults']==len(games)
    a,b = stats(games),stats(base)
    net = sum(v['delta'] for v in changes)
    rate = counts['answers']/a['total']
    safe = rate>=.99 and not any(y and not x for x,y in zip(games,base,strict=True))
    gain = a['reached']-b['reached']
    if limit==12:
        ok = safe and net>0 and (gain>=2 or gain>=0 and a['median']>=b['median'])
    else:
        ok = safe and net>=4 and gain>=4 and a['median']>b['median'] and a['lateral']>b['lateral']
    print(a,b,net,rate,ok)
    _write(ROOT/('pilot.json' if limit==12 else 'summary.json'),dict(protocol=_hash(PLAN),new=a,old=b,
        panels=panels,counts=counts,changes=changes,net=net,rate=rate,advance=ok,files=files,cpu=cpu))


if __name__=='__main__':
    arg = sys.argv[1]
    if arg=='design':
        design()
    elif arg=='report':
        report(int(sys.argv[2]))
    else:
        with J.context():
            run(int(arg),int(sys.argv[2]))
