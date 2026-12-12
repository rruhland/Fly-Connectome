"""Insert short coached strokes into the continually refreshed optical field."""
from copy import copy
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt992_target_space as A, tt1020_referee_cache as Fast
from .tt4_transfer_trial import _read, _write, _hash

T,Y = A.T,A.Y
U = Y.L.U
ROOT = Path('artifacts/tt995_coached_field')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    files = [Path(m.__file__) for m in (T,Y,U,U.D.Q,U.R.G,Fast,Fast.F)]
    files += [Path(__file__),T.PLAN,Fast.F.PLAN,Fast.F.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],jobs=p['jobs'],lessons=p['lessons'],
        method='Each of nine successful TT990 repairs supplies every full ten-command '
        'block with an incoming cue. Add these rows to the TT934 early high field. '
        'Refresh drive from +6 on every archived camera update to TT767 release. '
        'Rehearse in TT1020 with live joint feedback. Include both the unaugmented '
        'early motor and cyclically misplaced labels. Test on the 53 unusual TT969 '
        'approaches, no shared launches. Fixed optical histories are approximate.',
        gate='Require >=4 net over historical, >=3 over each control and '
        'no lost opening. Otherwise stop insertion.'))


def lessons(m,files):
    x,y = [],[]
    for name in files:
        z = _read(Path(name))
        assert z['replay']['legal']
        h = z['history']
        d = T.drive(m,h,14,z['tape'])
        for i in range(min(15,len(z['tape'])-9)):
            r = h[14+i]['x']
            if r is not None and r[4]<-.85:
                x.append(r)
                y.append(d[i:i+10].ravel())
    return U.D.Q.project(np.array(x))/U.D.Q.SCALE,np.array(y)


def insert(m,x,y):
    a = copy(m)
    a.field = type(m.field)(np.vstack([m.field.x,x]),np.vstack([m.field.y,y]))
    return a


def drive(m,w):
    s = U.R.G.Slow(m)
    tape = []
    for j,v in enumerate(w['ticks'][6:],6):
        u = s.command(j,v['x'],np.array(v['q']),np.array(w['ticks'][j-1]['q']),
                       np.array(v['ref']),m.limits)
        tape.append(u)
    return T.drive(m,w['ticks'],6,tape)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    m = Y.motor('early')
    base = m.early
    x,y = lessons(m,p['lessons'])
    fields = [base,insert(base,x,y),insert(base,x,np.roll(y,len(y)//2,axis=0))]
    rows,drives = [],[]
    for b in p['jobs']:
        pt = _read(Path(b['f']))['points'][b['j']]
        for c in b['cases']:
            k = c['k']
            w = pt['windows'][k]
            assert T.project(w).tolist()==c['key']
            ds = [T.original(m,pt,k)[0]]+[drive(a,w) for a in fields]
            drives.append(ds)
            rows.append([c['paid'],not k])
    result = np.array(Fast.evaluate('tt991',drives,1),int)
    paid,opening = np.array(rows,int).T
    assert (result[:,0]==paid).sum()==52
    totals = result.sum(0)
    gains = (1-paid)@result
    losses = paid@(1-result)
    lost = (paid*opening)@(1-result)
    advance = totals[2]>=paid.sum()+4 and totals[2]>=max(totals[1],totals[3])+3 and lost[2]==0
    stats = dict(totals=totals.tolist(),gains=gains.tolist(),losses=losses.tolist(),
                 opening=lost.tolist(),samples=len(x),advance=bool(advance),cpu=process_time()-t)
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,result=result.tolist(),stats=stats))


if __name__=='__main__':
    globals()[sys.argv[1]]()
