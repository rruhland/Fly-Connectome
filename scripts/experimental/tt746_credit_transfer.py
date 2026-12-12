"""Test acquisition, forward transfer and retention by demonstration editing."""
from pathlib import Path
from multiprocessing import get_context
from time import process_time
import sys
import numpy as np
from . import tt745_example_credit as E
from .tt4_transfer_trial import _read,_write,_hash

A,T,R,U = E.A,E.T,E.R,E.U
ROOT = Path('artifacts/tt746_credit_transfer')
PLAN = ROOT/'protocol.json'
SRC = E.ROOT/'summary.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    E.check()
    assert _read(SRC)['stats']['advance']
    files = [Path(__file__),Path(E.__file__),SRC,E.PLAN,T.H.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT710 historical transfer. TT742 unchanged, TT745 frozen, carry TT745 into '
        'chronological TT710 practice and reset before TT710 practice. Same 24 trials per '
        'actual rehearsal miss. Grade first attempts and endpoint. Grade both resulting '
        'learners on TT708 again. Reconstruct TT745 success accumulator and all edits from '
        'the practice record. Include ordinary TT708 regraded by the same model. No new games.',
        gate='Require carried first attempts >=3 net over reset and >=3 net over TT742, '
        'no net opening loss vs TT742 and at least 336 on old TT708 after TT710. A gain '
        'only on repeated shots is acquisition without demonstrated forward benefit.'))


def check():
    E.check()
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def restore(p,rows,src):
    w = np.ones(960)
    paid = np.zeros_like(w)
    events = {e['i']:e for e in src['events']}
    for i,r in enumerate(rows):
        if src['grades'][i][1][1]:
            assert i not in events
            paid += E.exposure(p,r[0],w)
            continue
        v = events[i]
        e = E.exposure(p,r[0],w)
        ix,o = E.changes(w,e)
        assert ix[:12].tolist()==v['ids']
        a,b = E.select(ix,o,np.array(v['scores']),paid+e)
        assert (a,b)==(v['choice'],v['cheapest'])
        if a is not None:
            w = o[a].copy()
            paid += E.exposure(p,r[0],w)
    np.testing.assert_array_equal(w,src['weights'][0])
    return w,paid


def course(p,rows,pool,initial):
    w,paid = (v.copy() for v in initial)
    cpu = 0.
    stream,events = [],[]
    for i,(h,*_) in enumerate(rows):
        drive = A.resample(p,h,w[None])
        (score,),sec = pool.apply(R.trial,((h,drive),))
        cpu += sec
        stream.append(score)
        e = E.exposure(p,h,w)
        if score[1]:
            paid += e
            continue
        ix,o = E.changes(w,e)
        alt = A.resample(p,h,o)
        y,times = zip(*pool.map(R.trial,[(h,v) for v in np.split(alt,8)],chunksize=1))
        cpu += sum(times)
        y = np.vstack(y)
        a,_ = E.select(ix,o,y,paid+e)
        events.append(dict(i=i,ids=ix[:12].tolist(),choice=a,scores=y.tolist()))
        if a is not None:
            w = o[a].copy()
            paid += E.exposure(p,h,w)
    return np.stack(stream),events,w,cpu


def ordinary(item):
    h,base,d,*_ = item
    start = process_time()
    limits = T.M.D.prior.limits()
    body = U.R.prepare(U.T.grader,h,limits,lambda j,*_:np.array(base[j]))
    grade = U.E.grade(U.T.grader,d[3:4,10:],U.actor.gain,*body,limits[0])
    return grade[0],process_time()-start


def run():
    check()
    start = process_time()
    p = T.Policy()
    src = _read(SRC)
    old = list(T.cases('practice'))
    new = list(T.cases('transfer'))
    assert not {r[-2]['arrival'] for r in old}&{r[-2]['arrival'] for r in new}
    prior = np.ones(960),np.zeros(960)
    initial = restore(p,old,src)
    first = np.array([r[-1] for r in new])
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        drive,times = zip(*pool.map(ordinary,new,chunksize=2))
        c,ce,cw,cs = course(p,new,pool,initial)
        r,re,rw,rs = course(p,new,pool,prior)
        final,test = E.assess(p,new,np.stack([prior[0],initial[0],cw,rw]),pool)
        held,repeat = E.assess(p,old,np.stack([cw,rw]),pool)
    y = np.stack([final[:,0],final[:,1],c,r,final[:,2],final[:,3],np.stack(drive)],axis=1)
    for j,events in enumerate([re,ce]):
        end = events[0]['i']+1
        np.testing.assert_allclose(y[:end,j],y[:end,3-j],atol=1.e-9,rtol=0.)
    old_y = np.concatenate([np.array(src['grades'])[:,[0,2]],held],axis=1)
    ok = y[:,:,1].astype(bool)
    keep = old_y[:,:,1].astype(bool)
    stats = R.stats(ok)
    stats.update(opening=R.stats(ok[first]),old=R.stats(keep[:,[1,0,2,3]]),
                 ordinary=sum(times),carry=cs,reset=rs,test=test,repeat=repeat,main=process_time()-start)
    stats['advance'] = bool(ok[:,2].sum()>=max(ok[:,3].sum(),ok[:,0].sum())+3 and
                            ok[first,2].sum()>=ok[first,0].sum() and keep[:,2].sum()>=336)
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,grades=y.tolist(),
        roles=['refresh','frozen','carry','reset','after_carry','after_reset','drive'],
        old=old_y[:,[1,0,2,3]].tolist(),old_roles=['TT745','refresh','after_carry','after_reset'],
        events=[ce,re],weights=[cw.tolist(),rw.tolist()]))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
