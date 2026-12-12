"""Do new right demonstrations disrupt the ordinary motion?"""
from pathlib import Path
from time import process_time
import sys
from . import tt899_right_generalization as G, tt888_direct_credit as Q
from . import tt887_credit_transfer as archive
from .tt4_transfer_trial import _read,_write,_hash

L,E,K = G.L,Q.E,Q.K
D,U,V = L.D,L.U,L.V
ROOT = Path('artifacts/tt901_right_retention')
PLAN = ROOT/'protocol.json'
ROLES = ('original','insertion','adjust','both')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(G.ROOT/'summary.json')['advance']
    files = [Path(v.__file__) for v in (G,G.X,L,archive,E,E.D,Q,K,V,V.A,V.A.R,G.R)]
    files += [Path(__file__),G.PLAN,G.ROOT/'summary.json',Q.PRIOR,Q.PLAN,E.PLAN,E.ROOT/'summary.json',
              E.D.PLAN,E.D.ROOT/'summary.json',G.H.PLAN,G.H.ROOT/'summary.json',L.PLAN]
    groups = [[E.path('carry',i) for i in range(24)],
              [E.D.path(n,i) for n in range(4) for i in E.D.INDICES],
              [G.X.B.source(i) for i in range(12)],[G.path('base',i) for i in range(12)]]
    p = _read(E.D.PLAN)
    for f in groups[1]:
        if not _read(f)['physical']:
            _,n,i = f.stem.split('.')[0].split('-')
            files.append(Path(p['groups'][int(n)][int(i)]))
    files += sum(groups,[])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        groups=[[str(f) for f in group] for group in groups],roles=ROLES,
        method='Ordinary TT872 and TT865 plus TT894 and TT899 base. Every '
        'right cue outside 30 cm except slow decisions. Simulate the TT848 '
        'movement alone, TT899 insertion alone, TT888 adjustment alone and '
        'the combined policy. Fixed camera and propagated encoders in nominal '
        'rehearsal. Right cue and failure counts known. All historical. '
        'Do not use evaluation games from TT892 or select a new trigger.',
        gate='Need original fidelity >=85% in both distributions. Require '
        'combined to improve right practice over adjustment by >=4 with '
        '<=2 losses and ordinary aggregate within one of adjustment with '
        '<=2 wins lost and no lost opening. Also report isolated insertion '
        'against original by the same criteria. Stop failed combinations.'))


def stream(p):
    for n,group in enumerate(p['groups']):
        for i,f in enumerate(group):
            z = _read(Path(f))
            if n==1:
                z = archive.source(Path(f))
            for j,pt in enumerate(z.get('points',[z.get('point')])):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    e = c['eligibility']
                    if not e or e.get('slow') or not G.R.right(w['ticks'][0]['x']):
                        continue
                    assert not (e.get('route') or {}).get('use')
                    h = w['pre']+w['ticks'][:11]
                    yield dict(n=n,i=i,j=j,k=k,paid=c['legal'],lateral=True,
                        first=pt.get('opening_count',0)+k==0),h


def stats(rows):
    s = V.A.R.stats(rows)
    for i in (1,3):
        pairs = [(bool(r['grades'][i-1][1]),bool(r['grades'][i][1]),r['first']) for r in rows]
        s[ROLES[i]] = dict(delta=sum(int(b)-int(a) for a,b,_ in pairs),lost=sum(a and not b for a,b,_ in pairs),
                          opening=sum(a and not b and f for a,b,f in pairs))
    return s


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    now = process_time()
    m = G.R.T.X.M.Motor()
    u = L.extend(m,list(L.lessons(m)))
    a = Q.Motor(_read(Q.PRIOR)['rule'])
    U.E.F.compiled()
    U.init()
    rows = []
    for r,h in stream(p):
        ds = [D.drive(b,h) for b in (m,u)]
        rows.append(dict(r,grades=[V.A.grade(b,h,d.copy()) for b in (m,a) for d in ds]))
    ordinary,practice = [stats([r for r in rows if r['n']//2==j]) for j in (0,1)]
    def gate(name):
        v,w = ordinary[name],practice[name]
        return (all(s['agree']>=.85*s['n'] for s in (ordinary,practice)) and
                v['delta']>=-1 and v['lost']<=2 and not v['opening'] and
                w['delta']>=4 and w['lost']<=2)
    ok = [name for name in ('insertion','both') if gate(name)]
    print(ordinary,practice,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,ordinary=ordinary,
        practice=practice,advance=ok,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
