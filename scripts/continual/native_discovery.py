"""CL178. Teacher-only search on full native command branches."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import encoder_trials as trial, exit_signal as flight
from .encoder_trials import advance,stand,cap,LEAD,digest,_write,_read

ROOT = Path('artifacts/cl178_native_discovery')
BATCH = 16
STEPS = 5
ROLES = ('fixed','adaptive')


def moves(u,clock,stride,codes):
    # Difference two smooth position profiles to produce joint increments.
    x = np.arange(len(u)+1)-LEAD
    window = np.clip((x-6.)/max(1.,clock-10.),0.,1.)
    window = window**2*(3.-2.*window)
    ramp = np.clip((x-clock)/4.,-1.,1.)
    z = np.clip(np.asarray(codes),-2.,2.)
    pos = z[:,None,:5]*np.array([.040,.045,.055,.065,.080])
    speed = z[:,None,5:]*np.array([.042,.050,.050,.060,.060])
    profile = window[None,:,None]*(pos+ramp[None,:,None]*speed)
    return np.clip(u+np.diff(profile,axis=1)/stride,-.8,.8)


def grade(legal,approach,exit):
    if not np.isfinite(approach[0]):
        return -50.
    if approach[18]!=1 or not exit[1]:
        return -3.-min(2.,exit[0]/.12)
    radius = exit[8]/.076
    if exit[3]<=0.:
        return -2.-min(.9,radius*.4)
    x,y,h = flight.project(exit[[5,6,7,2,3,4]])
    h = .78+y if h is None else h
    cost = (.5*radius**2+abs(x)/1.5+abs(y-.58)/1.37+
            max(0.,1.02-h)*3+max(0.,abs(x)-.68)*2)
    return (5. if legal else 1.)-min(2.8,cost)


def quality(y,a,e):
    return np.array([grade(p,q,r) for p,q,r in zip(y,a,e,strict=True)])


def initial(d,b):
    high = (b['approach'][:,0,18]==0)&(b['observation'][:,3]>0)
    def combine(k):
        return np.concatenate([b[k],d[k][:,1:3]],axis=1)
    bank = {k:combine(k) for k in ('outcome','approach','exit','u')}
    take = high&~bank['outcome'].all(2).any(1)
    assert high.sum()==51 and take.sum()==23
    return bank,np.flatnonzero(take)


def proposal(noise,past,score,adaptive):
    if not adaptive or len(past) <= 1:
        return noise
    elite = past[np.argsort(-score,kind='stable')[:4]]
    return .9*elite.mean(0)+noise*np.maximum(.25,elite.std(0))


def search(index,d,b,bank,measure,stride):
    initial_score = quality(bank['outcome'][index,:,0],bank['approach'][index],bank['exit'][index])
    seed = int(np.argmax(initial_score))
    u = bank['u'][index,seed]
    clock = 60*b['onset'][index,2]
    draws = np.random.default_rng(178000+int(index)).normal(size=(STEPS,BATCH,10))
    x = [np.zeros((1,10)) for _ in ROLES]
    scores = [np.array([initial_score[seed]]) for _ in ROLES]
    labels = [np.array([bank['outcome'][index,seed,0]]) for _ in ROLES]
    for j,z in enumerate(draws):
        codes = [proposal(z,g,h,k==1) for k,(g,h) in enumerate(zip(x,scores))]
        common = j==0
        params = np.vstack([x[0],codes[0]]) if common else np.vstack(codes)
        batch = moves(u,clock,stride,params)
        np.testing.assert_array_equal(batch[:,:LEAD+6],np.broadcast_to(u[:LEAD+6],batch[:,:LEAD+6].shape))
        out = measure(batch,0.)
        if common:
            for name in ('approach','exit'):
                np.testing.assert_array_equal(out[name][0],bank[name][index,seed])
            assert out['legal'][0]==labels[0][0]
        value = quality(out['legal'],out['approach'],out['exit'])
        for k in range(2):
            sel = slice(1,None) if common else slice(k*BATCH,(k+1)*BATCH)
            x[k] = np.vstack([x[k],codes[k]])
            scores[k] = np.r_[scores[k],value[sel]]
            labels[k] = np.r_[labels[k],out['legal'][sel].astype(bool)]
    ids = np.argsort(-np.stack(scores),axis=1,kind='stable')[:,:4]
    best = np.stack(x)[np.arange(2)[:,None],ids]
    tape = moves(u,clock,stride,best.reshape(-1,10))
    signed = np.stack([measure(tape,z)['legal'].reshape(2,4) for z in (-.001,.001)],axis=2)
    return dict(i=index,seed=seed,clock=clock,scores=np.stack(scores),legal=np.stack(labels),
                x=np.stack(x),top=ids,signed=signed.astype(bool),u=tape.reshape(2,4,*u.shape))


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    d,b,_,_,files = trial.archives()
    files.update([Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(o.__file__) for o in (long,t,advance,advance.a,trial,flight,stand,cap))
    bank,ix = initial(d,b)
    memory = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in ix[slot::4]:
            s = memory[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            pad = b['start_pad'][i]
            def measure(u,dz):
                case = t.A.shifted(a,c,dz) if dz else c
                return advance.extended(a,sim,case,bool(s['latch']),u[:,pad:])[0]
            with patch.object(advance,'LEAD',LEAD-pad):
                rows.append(search(i,d,b,bank,measure,m.limits[0,:5]))
            print(slot,len(rows),round(process_time()-start,2),flush=True)
    a.close()
    stock.close()
    data = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(data,stride=m.limits[0,:5],**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(data)
    _write(data.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
