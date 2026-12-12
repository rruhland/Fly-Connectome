"""Would a change in projected next-stroke rim distance give useful delayed credit?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt852_reply_memory as V, tt851_transfer_audit as H
from .tt4_transfer_trial import _read,_write,_hash

B,M,C = V.B,H.M,H.C
U = M.W.U
ROOT = Path('artifacts/tt853_margin_credit')
PLAN = ROOT/'protocol.json'
ROLES = ('setup','width','speed','margin')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = V.ROOT/'summary.json'
    assert not _read(src)['advance']
    files = [Path(__file__),src,Path(V.__file__),Path(H.__file__),Path(M.__file__),M.PLAN,M.W.PLAN,
             Path(M.D.N.W.__file__),M.ROOT/'pilot.json',H.ROOT/'lateral.json',B.PLAN,U.E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Fresh Sol proposal. For TT582 paired sibling flights, project '
        'next rim distance after the TT848 direct ordinary stroke. All 32 '
        'roots, four common reply seeds per root. Use each branch own public '
        'incoming stream and initial body, nominal reissue from cue with '
        'feedback. No slow clock. Compare ordering the next award by '
        'smaller predicted offset, smaller projected width at +10, lower '
        'lateral speed at cue, deeper and central preceding shot. Actual '
        'native labels from older TT553 reported separately. Matched '
        'TT848 first changes that both scored and had next attempts as '
        'a small direction check. Two arms on those have different policies. '
        'This is a test of credit only, no action tuning or qualifications.',
        gate='Use margin for motor authority test if >=8 net nominal next '
        'gains, better than all three alternatives on that grade, positive '
        'on both widths, more positive than negative roots and >=0 native '
        'net on TT553 and TT848 pairs. Report number of roots seeing '
        'consistent motor direction across seeds.'))


def trial(m,h):
    d = [m.policy.read(j,r['x'])[0] for j,r in enumerate(h[14:])]
    def act(j,x,q,prev,ref):
        return m.actor.act('optical',d[j][j],q,prev,ref,m.limits)
    body = U.R.prepare(U.T.grader,h,m.limits,act)
    x = h[24]['x']
    end = m.readout(C.Memory('carry'),x,*body,d[10][10:])[0]
    paid = U.E.grade(U.T.grader,end[None],m.actor.gain,*body,m.limits[0])[0,1]
    radius = np.linalg.norm(M.D.N.W.feature(m,x,*body,end)[2])
    return bool(paid),[abs(M.W.L.view(x)[1]),abs(h[14]['x'][3]),float(radius)]


def paired(m):
    for r,h in B.pairs():
        a,b = [trial(m,s) for s in h]
        v = _read(B.S.PAIRS/f"branch-{r['i']:02}-{B.S.MODES[0]}-{r['j']}.json.gz")
        sign = 1 if B.extract(v)['setup']==r['setup'][1] else -1
        direction = [1]+np.sign(np.subtract(a[1],b[1])).astype(int).tolist()
        yield dict(r,sign=sign,direction=direction,values=[a[1],b[1]],rolling=[a[0],b[0]])


def check(m):
    results = []
    src = _read(M.W.L.PLAN)['sources']
    for idx,c in enumerate(_read(H.ROOT/'lateral.json')['changes']):
        if not c or not all(c['paid']):
            continue
        n,i = idx//4,2*(idx%4)+1
        points = []
        for role in M.ROLES:
            z = _read(M.path(n,i,role))
            points.append((z['live'] or _read(Path(src[n][i])))['points'][c['j']])
        k = c['k']+1
        if any(k>=len(p['windows']) for p in points):
            continue
        h = [p['windows'][k] for p in points]
        v = [trial(m,w['pre']+w['ticks'][:11])[1] for w in h]
        signs = np.sign(np.subtract(*v)).astype(int)
        y = [p['credit'][k]['legal'] for p in points]
        results.append(dict(n=n,i=i,y=y,values=v,net=(signs*(int(y[1])-int(y[0]))).tolist()))
    return results


def run():
    for f in (PLAN,B.PLAN,M.W.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    U.E.F.compiled()
    U.init()
    t = process_time()
    m = M.Motor()
    rows = list(paired(m))
    s = V.stats(rows)
    widths = {k:V.stats([r for r in rows if r['width']==k]) for k in ('compact','lateral')}
    probe = check(m)
    net = np.sum([r['net'] for r in probe],0).tolist()
    delta = np.array([(r['values'][0][-1]-r['values'][1][-1])*r['sign'] for r in rows]).reshape(32,4)
    same = [int((np.min(delta*sign,1)>0).sum()) for sign in (1,-1)]
    a = s['rolling']
    ok = (a['net'][-1]>=8 and a['net'][-1]>max(a['net'][:-1]) and
          a['positive'][-1]>a['negative'][-1] and all(u['rolling']['net'][-1]>0 for u in widths.values())
          and s['stock']['net'][-1]>=0 and net[-1]>=0)
    print(s,widths,len(probe),net,same,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=s,widths=widths,
        consistent=same,probe=probe,net=net,rows=rows,advance=ok,cpu=process_time()-t))


if __name__=='__main__':
    with patch.object(V,'ROLES',ROLES):
        globals()[sys.argv[1]]()
