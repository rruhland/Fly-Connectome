"""Cross teacher corrections within matched pairs and across independent practice games."""
from time import process_time
from pathlib import Path
from multiprocessing import get_context
import sys
import numpy as np
from . import tt793_matched_lessons as J, tt794_protected_cues as H
from .tt4_transfer_trial import _read,_write,_hash

A = H.A
ROOT = Path('artifacts/tt796_lesson_crossover')
PLAN = ROOT/'protocol.json'
ROLES = ('base','teacher','half','paired','paired_difference','nearest','average')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = J.ROOT/'summary.json'
    s = _read(src)
    assert s['advance']
    files = [Path(m.__file__) for m in (A,J,H,A.T.P,A.U.R)]
    files += [Path(__file__),A.PLAN,H.PLAN,J.PLAN,src,A.U.E.F.CPP]
    for i,h in enumerate(s['files']):
        f = J.ROOT/f'lesson-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Do the matched TT793 wins and faults need similar teacher changes? '
        'TT779 full and half residuals on their own trajectories. Swap teacher minus '
        'baseline within each pair at half strength. Also take half the difference '
        'between own and partner residual as a diagnostic for removing common style. '
        'Across games use nearest of 13 earlier TT778 rescue residuals and mean of all, '
        'both at half strength. Nearest by TT794 onset cue. TT670 ordinary preparation '
        'from cue to +10 then TT754 activation on the attained body. Selection of '
        'controls, same-pair corrections and own teacher all use hindsight.',
        gate='Check rehearsal matches >=14/18 unchanged and teacher >=15/18. Require '
        'paired swap to gain >=4 nominal repairs and lose <=1 nominal win to support '
        'sharing across nearby circumstances. Require nearest prior to gain >=3 and '
        'lose none with >=2 net above mean. Report pair distances vs nearest prior.'))


def rows():
    m = J.X.G.L.D.Field()
    data = []
    for i,r in enumerate(J.material()):
        z = _read(J.ROOT/f'lesson-{i:02}.json.gz')
        c,h = r['case'],r['history']
        assert z['case']==c and z['replay']['legal'] and z['history'][:15]==h[:15]
        d = A.drive(m,h)
        body = h[-1]['q'],h[-2]['q'],h[-1]['ref']
        original = np.vstack([d[:10],A.finish(m,d[10:],h[-1]['x'],body)])
        teacher = A.T.P.encode(z['history'][13:34],z['tape'][:20],m.actor.gain)
        cue = H.cue(dict(pre=h[:14],ticks=h[14:]))
        data.append((c,h,d,teacher-original,cue))
    bank = []
    for v,h,d,s,delta in A.samples():
        if v['won']:
            bank.append((v['i'],H.cue(dict(pre=h[:14],ticks=h[14:])),delta))
    average = np.mean([b[2] for b in bank],axis=0)
    for i,(c,h,d,diff,x) in enumerate(data):
        other,neighbor = data[i^1][3:]
        who,q,earlier = min(bank,key=lambda r:np.linalg.norm(x-r[1]))
        changes = np.stack([np.zeros_like(d),diff,.5*diff,.5*other,.5*(diff-other),.5*earlier,.5*average])
        r = dict(i=i,paid=c['paid'],parent=c['parent'],earlier=who,prior_distance=float(np.linalg.norm(q-x)),
                 pair_distance=float(np.linalg.norm(neighbor-x)),cosine=float(np.vdot(other,diff)/
                 (np.linalg.norm(other)*np.linalg.norm(diff))))
        yield r,(h,d,changes)


def grade(task):
    h,d,changes = task
    start = process_time()
    y = []
    for delta in changes:
        body = A.prepare(h,d[:10]+delta[:10])
        last = A.finish(A.motor,d[10:],h[-1]['x'],body)+delta[10:]
        y.append(A.grades(body,[last])[0])
    return np.stack(y).tolist(),process_time()-start


def run():
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    A.check()
    start = process_time()
    data = list(rows())
    prep = process_time()-start
    A.U.E.F.compiled()
    with get_context('fork').Pool(3,initializer=A.init) as pool:
        result = pool.map(grade,[a for _,a in data],chunksize=1)
    z = [dict(r,grades=g) for (r,_),(g,_) in zip(data,result,strict=True)]
    y = np.array([r['grades'] for r in z])[:,:,1].astype(bool)
    agree = int((y[:,0]==[r['paid'] for r in z]).sum())
    wins = y.sum(0)
    gains = (~y[:,:1]&y).sum(0)
    lost = (y[:,:1]&~y).sum(0)
    valid = agree>=14 and wins[1]>=15
    s = dict(agree=agree,wins=wins.tolist(),gains=gains.tolist(),lost=lost.tolist(),
             faults=y[::2].sum(0).tolist(),controls=y[1::2].sum(0).tolist(),
             paired=bool(valid and gains[3]>=4 and lost[3]<=1),
             nearest=bool(valid and gains[5]>=3 and not lost[5] and wins[5]>=wins[6]+2),
             medians={k:float(np.median([r[k] for r in z])) for k in ('cosine','prior_distance','pair_distance')})
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=s,rows=z,prep=prep,cpu=sum(t for g,t in result)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
