"""Is there a useful corrective joint signal left at +10 on broad left receipts?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt918_left_depth as B, tt666_active_demonstrations as A
from .tt4_transfer_trial import _read,_write,_hash

Q,U = B.Q,B.Z.U
ROOT = Path('artifacts/tt920_left_authority')
PLAN = ROOT/'protocol.json'
ACTIONS = np.vstack([np.zeros(5),np.eye(5),-np.eye(5)])*.12


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    files = [Path(__file__),ROOT/'first-protocol.json',Path(B.__file__),Path(A.__file__),Path(A.F.__file__),
         Path(U.__file__),Path(U.E.D.T.fast.__file__),U.E.F.CPP,B.PLAN,B.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(actions=ACTIONS.tolist(),method='Every TT918 non-slow left cue. '
        'Reconstruct the actual ordinary or specialist movement from the '
        'public camera and encoder packet at ten. Check original commands. '
        'In TT656 rehearsal apply a constant positive or negative 0.12 '
        'drive change to each active joint separately through control 19. '
        'No issued commands changed. Measure availability of a legal '
        'movement on native failures, including protected wins and '
        'native agreement. Retrospective maximum, no deployable oracle.',
        gate='On TT859 plus TT864 require >=85% agreement and a true '
        'nominal change to legal on >=8 actual failures. Require >=80% '
        'and >=6 analogous saves on TT877 and TT873. If sufficient learn '
        'action effects across nearby public histories with no rehearsal '
        'in deployment. No magnitude sweep.')
    p.update(repair='First implementation stopped at first action mismatch. '
        'Explicitly activate TT848 trio at onset before reconstructing '
        'the tenth joint command. Recheck all commands and repeat TT918 '
        'forecast under its unchanged gate with the correct drives.')
    _write(PLAN,p)


def drives(m,w,wing):
    a,b = w['ticks'][9:11]
    x = b['x']
    q,prev,ref = map(np.array,(b['q'],a['q'],b['ref']))
    if wing:
        d = m.wing.read(10,x)[:10]
    else:
        m.policy.read(0,w['ticks'][0]['x'])
        d,_ = m.readout(Q.E.J.C.Memory('carry'),x,q,prev,ref,m.policy.read(10,x)[0][10:])
    return d,(q,prev,ref)


def stats(rows):
    y = np.array([r['legal'] for r in rows],dtype=bool)
    actual = np.array([r['paid'] for r in rows],dtype=bool)
    saved = (~actual)&(~y[:,0])&np.any(y,axis=1)
    return dict(n=len(rows),agree=int(sum(actual==y[:,0])),paid=int(sum(actual)),
        legal=y.sum(0).tolist(),saves=int(sum(saved)),
        long=sum(bool(b) and r['fault']=='long_past_endline' for b,r in zip(saved,rows,strict=True)),
        cost=(y[:,0,None]&~y).sum(0).tolist())


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    A.F.compiled()
    U.init()
    m = Q.E.motor('carry')
    now = process_time()
    rows = []
    forecasts = []
    locked,cold,carry = B.Residual(),B.Residual(),B.Residual()
    source = _read(B.ROOT/'summary.json')
    last = None
    for (r,w),record in zip(B.samples(p['groups']),source['rows'],strict=True):
        assert all(r[k]==record[k] for k in r)
        f = p['groups'][r['n']][r['i']]
        if f!=last:
            z = _read(Path(f))
            last = f
        pt = z.get('points',[z.get('point')])[r['j']]
        d,body = drives(m,w,r['wing'])
        action = m.actor.act('optical',d[0],*body,m.limits)
        assert action.tolist()==pt['actions'][w['t']+10]
        depth,key = B.feature(m,w,r['wing'])
        y = B.target(w)
        forecasts.append(dict(r,physical=depth,locked=locked.predict(depth,key),
                 cold=cold.predict(depth,key),carry=carry.predict(depth,key),target=y))
        carry.add(depth,key,y)
        (locked if r['n']<2 else cold).add(depth,key,y)
        h = w['pre']+w['ticks'][:11]
        U.E.D.T.fast.load_state(U.T.grader,h,24)
        grades = A.grade(U.T.grader,d[None]+ACTIONS[:,None,:],m.actor.gain,*body,m.limits[0])
        rows.append(dict(r,legal=grades[:,1].astype(bool).tolist(),grades=grades.tolist()))
    a,b = [stats([r for r in rows if r['n']//2==j]) for j in range(2)]
    ok = (a['agree']>=a['n']*.85 and b['agree']>=b['n']*.8 and a['saves']>=8 and b['saves']>=6)
    s = B.stats([r for r in forecasts if r['n']>=2])
    print(a,b,ok,s)
    _write(ROOT/'depth.json',dict(protocol=_hash(PLAN),rows=forecasts,stats=s))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,earlier=a,later=b,
          advance=ok,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
