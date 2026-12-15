"""CL220. Matched native low returns from an inverse roll teacher."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import low_edge as previous, native_roll as native
from .low_edge import impact,advance,stand,trial,cap,LEAD,_read,_write,digest
from .native_roll import inverse,drive,window

ROOT = Path('artifacts/cl220_low_aim')


def proposals(rows,speed,arm,limits):
    x,v,n = rows[:,1:4],rows[:,4:7],rows[:,15:18]
    maximum,_ = inverse.speed_caps(rows,arm,limits,speed)
    best = np.full(len(x),np.inf)
    lateral,need = np.zeros((2,len(x)))
    vin = speed.dot(v,n)
    for value in np.arange(5,43)*.05:
        o = v+1.935*(value-vin)[:,None]*n+[0.,.25,-.27]
        dt = (o[:,2]+np.sqrt(o[:,2]**2+19.62*(x[:,2]-.78)))/9.81
        land = x[:,:2]+o[:,:2]*(dt/(1+.09*dt*speed.norm(o)))[:,None]
        net = -x[:,1]/np.maximum(.01,o[:,1]-.10)
        height = x[:,2]+net*(o[:,2]-4.905*net)
        ok = (value<=maximum)&(height>.9325)&(land[:,1]>0.)&(land[:,1]<1.37)
        cost = (((land[:,1]-.62)/.65)**2+(np.maximum(0.,1.065-height)/.11)**2+
                (rows[:,18]/.076)**2+.15*value**2)
        use = ok&(cost<best)
        best[use] = cost[use]
        lateral[use] = land[use,0]
        need[use] = value
    keep = np.isfinite(best)
    return np.column_stack([rows,need,maximum,best,lateral])[keep]


def bins(pool):
    return np.floor(pool[:,[0,18,19]]/[2./60,.020,.4]+1.e-10).astype(int)


def select(pool,clear):
    scores = pool[:,21]
    keys = bins(pool)
    queues = {}
    for j in np.argsort(scores,kind='stable'):
        queues.setdefault(tuple(keys[j]),[]).append(j)
    checked = {}
    def valid(j):
        if j not in checked:
            checked[j] = clear(pool[j])
        return checked[j]
    first = []
    for options in queues.values():
        j = next((k for k in options if valid(k)),None)
        if j is not None:
            first.append((j,options))
    pairs = []
    for j,options in sorted(first,key=lambda e:scores[e[0]])[:16]:
        aim = sorted(options,key=lambda k:scores[k]+(pool[k,22]/.64)**2)
        pairs.append((j,next(k for k in aim if valid(k))))
    return np.array(pairs,int).reshape(-1,2)


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2190_speed_envelope as speed
    from scripts.experimental import tt29_partner_fast as physics
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    d,b,bank,files = impact.load()
    files.update([Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp'),
                  speed.body.MODEL,Path(physics.__file__).with_suffix('.cpp')])
    files.update(Path(o.__file__) for o in (long,t,t.A,advance,advance.a,trial,stand,cap.cap,speed,
                 speed.body,previous,inverse,inverse.study,window,drive.T,drive.T.u,physics))
    ix = previous.roster(files)
    memory = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    guard = ArmClearance(a.model)
    flight = physics.NativeBallFlight(a)
    arm = speed.body.Arm()
    arm.coef[:3,0] += stand.DELTA
    sample = tuple(r[:2**18] for r in speed.sample(arm,*m.limits[1:,:5]))
    tree = inverse.cKDTree(sample[1])
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in ix[slot::4]:
            s = memory[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            c.restore(a)
            path = flight.path(a.ball,a.velocity,a.spin,1,bounced=bool(s['received']),horizon=1.1)
            pad = b['start_pad'][i]
            path[:,0] -= (LEAD-pad)/60
            path = path[(path[:,0]*60>=3.)&(path[:,0]*60<=32.)&(path[:,2]>=-1.92)]
            faces = list(inverse.faces(arm,sample,tree,m.limits,path))
            hits = np.vstack(faces) if faces else np.empty((0,19))
            lead = int(b['lead'][i])
            reachable = hits[advance.travel(hits,b['at_cue'][i,:5],lead/60,speed.SPEED)]
            pool = proposals(reachable,speed,arm,m.limits)
            def clear(r):
                return drive.T.u.static(a,guard,r[7:12],r[12:15],r[15:18])[0]>=-.003
            pairs = select(pool,clear)
            n = 2*len(pairs)
            original = bank['u'][i,:,pad:]
            u = original
            targets = pool[pairs.ravel()]
            if n:
                rates = np.stack([drive.T.drive(arm,r) for r in targets])
                with patch.object(window,'LEAD',LEAD-pad):
                    proposed = window.movement(s['ref'],m.limits,original[0,:LEAD-pad],targets,rates,lead)
                prefix = LEAD-pad-lead
                assert np.all(proposed[:,:prefix]==original[0,:prefix])
                u = np.concatenate([original,proposed])
            assert abs(u).max()<=.800000001
            with patch.object(advance,'LEAD',LEAD-pad):
                out,pre = advance.extended(a,sim,c,bool(s['latch']),u)
                np.testing.assert_array_equal(out['approach'][:11],bank['approach'][i])
                y = np.zeros((len(u),3),bool)
                y[:,0] = out['legal']
                keep = np.r_[0:11,11+np.flatnonzero(y[11:,0])]
                for j,dz in enumerate((-.001,.001),1):
                    if len(keep):
                        cut = t.A.shifted(a,c,dz)
                        y[keep,j] = advance.extended(a,sim,cut,bool(s['latch']),u[keep])[0]['legal']
                np.testing.assert_array_equal(y[:11],bank['outcome'][i])
            rows.append(dict(index=np.full(len(u),i),target=np.vstack([np.full((11,23),np.nan),targets]),
                        count=np.tile([len(hits),len(reachable),len(pool),len(pairs)],(len(u),1)),
                        u=np.pad(u,((0,0),(pad,0),(0,0))),pre=pre,exit=out['exit'],
                        approach=out['approach'],outcome=y))
            print(i,rows[-1]['count'][0],y[11:,0].reshape(-1,2).sum(0),round(process_time()-start,2),flush=True)
    a.close()
    stock.close()
    data = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(data,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    files.add(data)
    _write(data.with_suffix('.json'),dict(cpu=process_time()-start,
        pins={str(Path(f).resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
