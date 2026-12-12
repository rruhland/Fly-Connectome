"""Do translated training flights yield additional physically useful movements?"""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import tt1040_shared_swing as X, tt1037_practice_cuts as P, tt830_low_sighting as Flight
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt1041_movement_yield')
PLAN=ROOT/'protocol.json'
BANK=ROOT/'practice.npz'
AUDIT=ROOT/'audit.npz'


def shifts():
    train=np.array([[x,y] for x in range(-2,3) for y in range(-2,3)])*.03
    test=np.array([[x,y] for x in (-3,-1,1,3) for y in (-3,-1,1,3) if abs(x)!=abs(y)])*.015
    return train,test


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(X.ROOT/'summary.json')['advance']
    files=[Path(__file__),Path(X.__file__),X.CPP,X.PLAN,X.ROOT/'summary.json',
           Path(P.__file__),P.PLAN,P.OBS,P.REF,Path(Flight.__file__)]
    train,test=shifts()
    _write(PLAN,dict(pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in files},
        seed=10411212,train=train.tolist(),test=test.tolist(),
        method='TT957 unusual 45 historical +6 approaches, disjoint from TT969. '
        'For each arm and optical history, practice the recorded feedback drive '
        'and 16 smooth changes (8 paired draws with optical timing) across 25 '
        'horizontal translations. Audit all central labels in TT951 and test one '
        'extra predicted-winning shift for every movement lacking a central '
        'win. Count unique physically different executed first five-command '
        'prefixes among wins in both groups. Exclude setup and audit cost when '
        'comparing proposed movements per CPU, separately report with audit. '
        'On eight other offsets per root compare prior, highest overall training '
        'award, kernel-weighted local training awards and reversed offset using '
        'TT951. A teacher exercise with known family and synthetic translations '
        'of public camera xy. No live player, partner or new camera render.',
        gate='Require >=1.5x as many distinct TT951-winning interventions as central '
        'only, >=1.5x that rate per proposal CPU, >=95% precision on extras, and '
        '>=20 net held-shift wins over both the prior and the best family-wide '
        'movement. Stop on failure. Report reversal and precise denominators.'))


def proposals(seed,x,d):
    time=max(4.,Flight.view(x)[0])
    phase=(np.arange(32)+.5)/time
    basis=np.cos(np.outer(phase,np.pi*np.arange(3)))
    basis*=np.clip((1.25-phase)*4.,0.,1.)[:,None]
    rng=np.random.default_rng(seed)
    z=rng.normal(size=(8,3,5)) * np.repeat([.045,.105],4)[:,None,None]
    z=np.concatenate([np.zeros((1,3,5)),z,-z])
    return d+basis@z


def select(y,train,test):
    # Available labels only. Ties favor the original movement.
    common=np.argmax(y.sum(1))
    def choose(query):
        distance=np.sum((train[None]-query[:,None])**2,2)
        return np.argmax(np.exp(-.5*distance/.022**2)@y.T,1)
    return np.column_stack([np.zeros(len(test),int),np.full(len(test),common),choose(test),choose(-test)])


def unique(rates,ok):
    return len(np.unique(np.round(rates[ok,:5],6).reshape(-1,25),axis=0))


def run():
    p=_read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    train,test=map(np.array,(p['train'],p['test']))
    mid=int(np.flatnonzero(np.all(train==0.,axis=1))[0])
    with np.load(P.OBS) as f,np.load(P.REF) as g:
        public,ref=dict(f),dict(g)
    a=X.F._world(4)
    X.compiled()
    cpu=np.zeros(4)
    credit,held,menu,central,extra,signed,counts=[],[],[],[],[],[],[]
    with P.H.U.Y.course(a),P.H.S.C.NEAR.local.partner.enabled([]):
        env=X.F._env(a)
        for i,d in enumerate(ref['prior']):
            args=P.restore(a,i,1,public,ref)
            start=process_time()
            D=proposals(p['seed']+i,public['observations'][i,7,:6],d[6:])
            y=X.measure(env,args,D,train)[:,:,0]>0
            cpu[0]+=process_time()-start
            start=process_time()
            exact=X.reference(env,args,D,train[mid])
            cpu[1]+=process_time()-start
            central.append(exact['legal'])
            rates=exact['rates'][:,:5].copy()
            assert central[-1][0]==ref['legal'][i]
            start=process_time()
            # Audit the closest noncentral predicted win for every remaining drive.
            dist=np.sum(train**2,1)
            dist[mid]=np.inf
            more=np.full(len(y),-1,dtype=int)
            won=central[-1].copy()
            for j in np.flatnonzero(~won):
                cost=np.where(y[j],dist,np.inf)
                if not np.isfinite(cost).any():
                    continue
                k=int(np.argmin(cost))
                trial=X.reference(env,args,D[j:j+1],train[k])
                more[j]=k if trial['legal'][0] else -k-2
                won[j]=trial['legal'][0]
                rates[j]=trial['rates'][0,:5]
            cpu[2]+=process_time()-start
            counts.append([unique(rates[1:],m[1:]) for m in (central[-1],won)])
            signed.append(rates)
            extra.append(more)
            start=process_time()
            idx=select(y,train,test)
            labels=[]
            for shift,choices in zip(test,idx):
                ids,inverse=np.unique(choices,return_inverse=True)
                labels.append(X.reference(env,args,D[ids],shift)['legal'][inverse])
            cpu[3]+=process_time()-start
            menu.append(idx)
            held.append(labels)
            credit.append(y)
    np.savez_compressed(BANK,credit=credit,xy=train)
    np.savez_compressed(AUDIT,labels=held,menu=menu,central=central,extra=extra,commands=signed,counts=counts)
    H,E,C,Q=map(np.array,(held,extra,central,credit))
    n,m=np.sum(counts,0)
    ratio=float(m/n)
    speed=ratio*cpu[1]/cpu[0]
    precision=np.sum(E>=0)/np.sum(E!=-1)
    h=H.sum((0,1)).tolist()
    stats=dict(protocol=_hash(PLAN),bank=_hash(BANK),audit=_hash(AUDIT),cpu=cpu.tolist(),roots=len(H),
        central_agree=int((C==Q[:,:,mid]).sum()),central_n=C.size,
        screen_legal=int(Q.sum()),screen_n=Q.size,extra_verified=int((E>=0).sum()),
        extra_checked=int((E!=-1).sum()),extra_precision=float(precision),
        unique_changed=[int(n),int(m)],central_rate=n/cpu[1],proposed_rate=m/cpu[0],
        audited_rate=m/cpu[:3].sum(),movement_yield=ratio,speedup=speed,
        held=h,held_n=int(H[:,:,0].size),wins_per_root=H.sum(1).tolist(),
        changed_held=int(np.any(np.stack(menu)[:,:,2:]!=0,axis=2).sum()),
        advance=bool(ratio>=1.5 and speed>=1.5 and precision>=.95 and h[2]>=max(h[:2])+20))
    _write(ROOT/'summary.json',stats)
    print({k:v for k,v in stats.items() if k!='wins_per_root'})


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
