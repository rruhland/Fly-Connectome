"""CL1848. Compare each direct actuator against a paired unfiltered reissue."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import arm_kernel_action as action, response_shape_play as motor
from . import kernel_recall_film as film, pitch_slew_fit as quality
from .kernel_recall_film import recall,base,score,src,pair,STEP,SIZE

ROOT = Path("artifacts/cl1848_response_shape_play")
ROLES = ('ready','match','reverse','exchange','first')
CPP = pair.run.CPP


def source():
    text = CPP.read_text()
    prev = 'double du[3][8]={};'
    old = 'd[i]=clamp(delta,lo,hi);'
    hide = '+a[8]*h+a[9]*v[i]*h/8.+a[10]*u[i]*h/24.;'
    assert all(text.count(k)==1 for k in (prev,old,hide))
    return text.replace(prev,prev+' double proposal[3][3]={};').replace(hide,';').replace(old,"""
            double want=clamp(delta,lo,hi), correction=0;
            double prior=want;
            for(int k=0;k<3;k++){
                double next=proposal[i][k];
                correction+=a[8+k]*(prior-next);
                proposal[i][k]=prior;
                prior=next;
            }
            d[i]=clamp(std::floor(want+correction+.5),lo,hi);""")


@contextmanager
def runtime():
    with TemporaryDirectory() as directory:
        path = Path(directory)/'shape.cpp'
        path.write_text(source())
        with patch.object(pair.run,'CPP',path),pair.runtime() as engines:
            yield engines


def memory(state,banks,g,initial):
    here = banks[g]
    options = {'ready':np.zeros((3,3))}
    donors = {}
    for role in ROLES[1:]:
        a = here[role]
        b = recall.recall(state,a)[0]
        if role=='exchange':
            w = recall.weights(state,a)
            for j in range(1,len(banks)):
                idx = (g+j)%len(banks)
                other = [t[1] for t in banks[idx]['ready']]
                if all(t is not None or y==0 for t,y in zip(other,w,strict=True)):
                    donors['exchange'] = idx
                    b = score.kernel.combine(state,other,w)
                    break
            else:
                raise ValueError("No earlier complete donor")
        ref,actual = (initial,state) if role=='first' else (state,b)
        if role=='reverse':
            ref,actual = actual,ref
        options[role] = motor.design(motor.impulse(ref),motor.impulse(actual))
    return options,donors


def reissue(e,r,banks,g,initial,play,sim):
    w,donors = memory(e['state'],banks,g,initial)
    x = np.repeat(e['landing'][None],len(w),axis=0)
    for k in range(3):
        assert not np.any(x[:,:,10+k::11])
        x[:,:,10+k::11] = np.stack(list(w.values()))[:,None,:,k]
    u,q = play(e['p'][0],e,x,np.repeat(e['state'][None],len(w),axis=0),detail=True)
    action.record(e,u,q[:,:,:3],sim,r)
    n,high = pair.common.grade(sim,e,u)
    detail = {}
    if e['frames']:
        lo,hi = e['r']['start']-1,min(e['stop']+1,u.shape[1])
        real = np.repeat(np.array([t['measured'] for t in r['trace'][16:]])[None],len(w),axis=0)
        real[:,:,1:4] = q[:,:,:3]
        for role,tape in [('issued',u*STEP),('real',real)]:
            speed,jerk,rapid = quality.metrics(tape[:,lo:hi])
            detail[role] = [dict(speed=a,jerk=b,rapid=int(c)) for a,b,c in zip(speed,jerk,rapid,strict=True)]
        tail = pair.common.base.motion.motion(e,q[:,:,:3],u)[-1]
    else:
        tail = np.zeros(len(w))
    output,lessons = {},{}
    ordinary = score.move(r)
    for j,k in enumerate(ROLES):
        m = film.replay(e,u,q,j)
        if not j and m is not None:
            np.testing.assert_array_equal(m.u,ordinary.u)
            np.testing.assert_array_equal(m.q,ordinary.q)
        lessons[k] = recall.record(e['state'],m)
        change = np.flatnonzero((u[j]!=u[0]).any(1))
        when = r['trace'][16+int(change[0])]['obs']['now'] if len(change) else None
        grade = motor.grade(m,e['state'],ordinary)
        before = [bool(when is not None and i<len(r['contacts']) and when<r['contacts'][i]['time'])
                  for i in range(2)]
        if not w[k].any():
            assert not len(change)
        output[k] = dict(grade=grade,n=int(n[6,j]),floor=int(n[:,j].min()),high=int(high[6,j]),
                         strong=int(high[:,j].min()),tail=tail[j],before=before,when=when,
                         w=w[k],issued=u[j,:,1:4].astype(int),measured=q[j,:,:3],
                         motion={s:v[j] for s,v in detail.items()})
    return output,lessons,donors


def panel(name,files,play,sim,original):
    groups,width = SIZE[name]
    params,_ = film.records(name,files)
    banks = [{k:[] for k in ROLES} for _ in range(groups)]
    initial = pair.run.start(1)[0]
    rows = []
    for t in range(width):
        pending = []
        for g in range(groups):
            i = g*width+t
            r = action.read(name,i,files)
            e = film.build(name,i,r,params[i])
            results,learned,donor = reissue(e,r,banks,g,initial,play,sim)
            for k in ('n','high','floor','strong'):
                assert results['ready'][k]==original[i]['play']['ready'][k]
            rows.append(dict(i=i,slot=t,seed=r['seed'],group=g,results=results,donor=donor,
                             length=min(len(e['tape']),e['stop']+1)-e['r']['start'] if e['frames'] else 0))
            pending.append(learned)
        for bank,lessons in zip(banks,pending,strict=True):
            for k in ROLES:
                bank[k].append(lessons[k])
    return sorted(rows,key=lambda r:r['i'])


def summary(rows):
    results = {}
    lengths = [r['length'] for r in rows if r['length']]
    def slot(k):
        return np.array([r['results'][k]['n'] for r in rows])
    for k in ROLES:
        z = [r['results'][k] for r in rows]
        d = slot(k)-slot('ready')
        by = [int(d[[r['group']==g for r in rows]].sum()) for g in sorted({r['group'] for r in rows})]
        o = dict(gain=int(d.clip(min=0).sum()),loss=int((-d).clip(min=0).sum()),by=by,
                 displaced=int(((slot(k)==0)&(slot('ready')>0)).sum()),
                 changed=sum(r['when'] is not None for r in z),before=np.sum([r['before'] for r in z],0),
                 tail=max(r['tail'] for r in z),**{v:sum(r[v] for r in z) for v in ('n','high','floor','strong')})
        for tag in ('issued','real'):
            v = [r['motion'][tag] for r in z if r['motion']]
            o[tag] = dict(rapid=sum(r['rapid'] for r in v),
                          **{name:np.average([r[name] for r in v],weights=lengths) for name in ('speed','jerk')})
        for label,select in [('all',lambda r:True),('changed',lambda r:r['results']['match']['when'] is not None)]:
            a = [r['results'][k]['grade'] for r in rows if select(r) and r['results'][k]['grade']]
            o[label+'_error'] = {t:np.mean([b[t] for b in a if b[t] is not None]) for t in ('early','all','pair')}
        results[k] = o
    return results


def main():
    ref = film.ROOT/'results.json.gz'
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(motor.__file__),Path(quality.__file__),
             Path(film.__file__),ref,CPP,pair.run.brake.response.PRIOR,*film.inputs()]
    original = pair.read(ref)
    data = {}
    with runtime() as (play,sim):
        for name in SIZE:
            rows = panel(name,files,play,sim,original['panels'][name]['rows'])
            data[name] = dict(rows=rows,stats=summary(rows))
            for k,v in data[name]['stats'].items():
                print(name,k,v,flush=True)
    base.write(ROOT/'results.json.gz',dict(pins=src.pins(files),cpu=pair.cpu(),panels=data))


if __name__=='__main__':
    main()
