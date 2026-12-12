"""Reissue original and coupled intercept movements on matched native arrivals."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt804_attempt_memory as K
from .tt4_transfer_trial import _read,_write,_hash

R = K.R
M,C,E,W = R.M,R.C,R.E,R.M.W
ROOT = Path('artifacts/tt805_native_intercept')
PLAN = ROOT/'protocol.json'
original = W.branch


def source(name,i):
    if name=='TT786':
        with E.D.context():
            f = M.path('combined',i)
            return M.baseline('combined',i) if _read(f)['donor'] else f
    f = M.path(name,i)
    return M.baseline(name,i) if _read(f)['donor'] else f


def response(m,x,q,prev,ref,d):
    t,path,off,depth = W.feature(m,x,q,prev,ref,d)
    r = np.linalg.norm(off)
    width = x[0]+x[3]*(-1.53-x[1])/x[4]
    if r>=.07 and K.physical(depth,width):
        u = R.solve(m,x,t,path,off,depth)
        return u,dict(role='wide' if abs(width)>.30 else 'short',
                      radius=float(r),depth=float(depth),width=float(width))


def decode(m,w):
    a,b = w['ticks'][9:11]
    x,body = b['x'],(b['q'],a['q'],b['ref'])
    d,e = m.readout(C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
    u,s = response(m,x,*body,d)
    return d,e,u,s


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    f = K.ROOT/'summary.json'
    s = _read(f)
    assert s['fixed'] and not s['carry']
    files = [Path(v.__file__) for v in (K,R,M,C,E,W,W.V,W.V.N)]
    files += [Path(__file__),f,E.PLAN,K.PLAN,R.PLAN,R.H.MODEL]
    tasks = []
    for n,name in enumerate(E.PANELS):
        for i in range(24):
            rows = [r for r in s['rows'] if r['panel']==name and r['i']==i and r['actions'][2]]
            if not rows:
                continue
            f = source(name,i)
            files.append(f)
            for j,p in enumerate(_read(f)['points']):
                legs = [r['k'] for r in rows if r['j']==j and p['opening_count']+r['k']<30]
                if legs:
                    tasks.append(dict(file=str(f),parent=24*n+i,panel=name,i=i,point=j,legs=legs,
                        cost=p['windows'][legs[-1]]['t']+400*len(legs)))
    _write(PLAN,dict(jobs=W.V.assign(tasks),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT788 and TT792 combined. TT804 fixed comparator triggered '
        'inside first 30 opportunities of a streak. Actual command prefix to +10, '
        'then original and both signs of TT803 coupled action. Reissue changed tapes. '
        'Selection informed by physical failures and modeled results. Action depends '
        'only on the public camera, body and current direct movement. No new games.',
        gate='Require >=4 net native rescues including >=2 net lateral, <=1 lost win, '
        'no opening win lost, ahead of reverse and positive net on two or more panels. '
        'Stop fixed rule if it fails.'))
    print(len(tasks),sum(len(r['legs']) for r in tasks),flush=True)


def branch(m,pt,k):
    row = pt['credit'][k]
    e = {key:v for key,v in row['eligibility'].items() if key!='clock'}
    credit = list(pt['credit'])
    credit[k] = dict(row,eligibility=e)
    r = original(m,dict(pt,credit=credit),k)
    r.update(first=k==0 and not pt['opening_count'],lateral=pt['card']['exposure']=='lateral')
    return r


def report():
    p = W.check()
    jobs = sum(p['jobs'],[])
    files = [ROOT/W.V.path(c).name for c in jobs]
    trials = [_read(f) for f in files]
    for z,c in zip(trials,jobs,strict=True):
        assert z['source']==c and z['protocol']==_hash(PLAN) and c['legs']==[r['leg'] for r in z['rows']]
    rows = [dict(r,panel=t['source']['panel']) for t in trials for r in t['rows']]
    def stats(rows):
        s = W.stats(rows,False)
        del s['advance']
        s['net'] = s['legal'][1]-s['legal'][0]
        return s
    s = stats(rows)
    panels = {k:stats([r for r in rows if r['panel']==k]) for k in E.PANELS}
    first = stats([r for r in rows if r['first']])
    side = stats([r for r in rows if r['lateral']])
    advance = (s['net']>=4 and side['net']>=2 and s['lost'][1]<=1 and first['lost'][1]==0 and
               s['legal'][1]>s['legal'][2] and sum(v['net']>0 for v in panels.values())>=2)
    print(s,side,first,panels,advance)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),pooled=s,panels=panels,lateral=side,
        first=first,advance=advance,files={f.name:_hash(f) for f in files},cpu=sum(t['cpu'] for t in trials)))


if __name__=='__main__':
    arg = sys.argv[1]
    with patch.multiple(W,ROOT=ROOT,PLAN=PLAN,decode=decode,branch=branch),patch.object(W.P,'Motor',M.Motor):
        globals()[arg]() if arg in ('design','report') else W.run(int(arg))
