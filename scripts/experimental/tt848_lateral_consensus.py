"""Native lateral comparison of the TT847 prediction ensemble against TT806."""
from pathlib import Path
from time import process_time
from statistics import median
import sys
import numpy as np
from . import tt847_projection_consensus as V, tt837_flight_envelope as E
from .tt4_transfer_trial import _read,_write,_hash

W,D,J = V.W,V.D,E.J
ROOT = Path('artifacts/tt848_lateral_consensus')
PLAN = ROOT/'protocol.json'
ROLES = ('trio','old')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(V.ROOT/'summary.json')['best']==4
    files = [Path(m.__file__) for m in (V,W,E,D,J,J.F,J.F.X,J.C,J.G,J.T,J.S.match)]
    files += [Path(__file__),V.PLAN,V.ROOT/'summary.json',W.PLAN,W.L.PLAN,E.PLAN]
    p = _read(E.PLAN)
    _write(PLAN,dict(decks=p['decks'],starts=p['starts'],names=p['names'],
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='First four lateral starts in each historical panel. New continuous '
        'timing branches from the original per-panel initials without intervening '
        'compact games. TT847 trio vs TT806. Both replay or verify every moved '
        'joint and slow activation before using an existing control game. Trio '
        'always live. First camera projected |x| >.20 activates three equal '
        'direct predictions through +10. Usual timing at +6 and usual TT806 '
        'readout at +10. Include every serve through actual arm fault. '
        'Previously seen assignments, pilot only.',
        gate='For remaining lateral starts require aggregate median increase '
        '>=3, no new immediate failures, no decrease reaching 30, >=99% '
        'replies, and positive median gain on at least two panels. At 48 '
        'require >=5 higher pooled median, >=4 additional reaching 30, '
        'no added zeros and >=99% replies for mixed play.'))


class Policy:
    def __init__(self,m):
        self.old = m.policy
        self.models = W.bank(m)[0]
        self.active = False

    def read(self,j,x):
        d,raw = self.old.read(j,x)
        if j==0:
            v = W.L.view(x)
            self.active = v is not None and abs(v[1])>.20
        if not self.active:
            return d,raw
        _,b,c = self.models[j]
        z = W.L.V.W.key(x)
        one,two = W.T.Q.decode(np.stack([b.predict(z),c.predict(z)]))
        return (d+one+two)/3,raw


class Motor(D.Motor):
    def __init__(self):
        super().__init__()
        self.policy = Policy(self)


def check():
    for f in (PLAN,W.L.PLAN,W.PLAN,E.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    return _read(PLAN)


def path(n,i,role):
    return ROOT/f'{role}-{n}-{i:02}.json.gz'


def indices(limit):
    assert limit in (4,12)
    if limit==12:
        assert _read(ROOT/'pilot.json')['advance']
    return range(1,2*limit,2)


def run(n,limit):
    p = check()
    J.S.C.worker([n])
    J.S.M.WORLD[0][0].max_steps = 1000000
    deck = p['decks'][n]
    models = dict(trio=Motor(),old=D.Motor())
    sources = _read(W.L.PLAN)['sources'][n]
    states = {r:p['starts'][n] for r in ROLES}
    for i in indices(limit):
        for role,m in models.items():
            f = path(n,i,role)
            initial = states[role]
            src = Path(sources[i])
            if f.exists():
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['start']==initial and z['source']==_hash(src)
                g = z['live'] or _read(src)
            else:
                now = process_time()
                mem = J.C.Memory('carry',initial)
                old = _read(src)
                live = None if role=='old' and J.verify(old,m,mem) else J.F.X.native(i,deck,m,mem)
                if live:
                    live['protocol'] = _hash(PLAN)
                z = dict(protocol=_hash(PLAN),start=initial,source=_hash(src),live=live)
                g = live or old
            assert J.S.match.verify_stream(g,deck,i)==g['returns']
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            copy,trace = J.verify(g,m,J.C.Memory('carry',initial),bool(z['live']))
            if z['live']:
                assert copy.state()==g['end'] and initial==g['start']
            states[role] = copy.state()
            r = dict(panel=n,index=i,role=role,trace=trace,end=states[role],score=g['returns'])
            if f.exists():
                assert all(z[k]==v for k,v in r.items())
            else:
                _write(f,dict(z,**r,cpu=process_time()-now))
            print(n,i,role,g['returns'],bool(z['live']),flush=True)


def stats(v):
    return dict(scores=v,median=median(v),total=sum(v),zeros=v.count(0),reached=sum(x>=30 for x in v))


def report(limit):
    p = check()
    files,results,cpu = {},{},0.
    for role in ROLES:
        panels,all_scores = [],[]
        replies = faults = used = 0
        for n in range(4):
            state = p['starts'][n]
            scores = []
            for i in indices(limit):
                f = path(n,i,role)
                files[f.name] = _hash(f)
                z = _read(f)
                assert z['start']==state and z['protocol']==_hash(PLAN) and z['role']==role
                state = z['end']
                src = Path(_read(W.L.PLAN)['sources'][n][i])
                assert _hash(src)==z['source'] and (role=='old' or z['live'])
                g = z['live'] or _read(src)
                assert J.S.match.verify_stream(g,p['decks'][n],i)==z['score']
                assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
                assert g['points'][0]['card']['exposure']=='lateral'
                for pt in g['points']:
                    for w,o in zip(pt['windows'],J.C.rally_outcomes(pt['events']),strict=True):
                        replies += int(o['powered'])
                        faults += int(not o['legal'])
                        v = W.L.view(w['ticks'][0]['x'])
                        used += int(v is not None and abs(v[1])>.20)
                scores.append(z['score'])
                cpu += z['cpu']
            all_scores.extend(scores)
            panels.append(stats(scores))
        assert faults==len(all_scores)
        results[role] = dict(stats(all_scores),panels=panels,replies=replies,
                             rate=replies/sum(all_scores),eligible=used)
    a,b = (results[r] for r in ROLES)
    safe = a['rate']>=.99 and not any(y and not x for x,y in zip(a['scores'],b['scores'],strict=True))
    gain = a['median']-b['median']
    above = sum(x['median']>y['median'] for x,y in zip(a['panels'],b['panels'],strict=True))
    count = a['reached']-b['reached']
    ok = safe and (gain>=3 and count>=0 and above>=2 if limit==4 else gain>=5 and count>=4)
    print(a,b,ok)
    _write(ROOT/('pilot.json' if limit==4 else 'summary.json'),dict(protocol=_hash(PLAN),
        results=results,files=files,cpu=cpu,advance=ok))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    elif cmd=='report':
        report(int(sys.argv[2]))
    else:
        with J.context():
            run(int(cmd),int(sys.argv[2]))
