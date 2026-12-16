"""CL353. Training-only physical search; never imported by the player."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import altered_cuts as cuts,archive_trials as archive
from .altered_cuts import ROOT,digest,_read,_write,source
from .opening_drop import game,center,study
from .archive_trials import native,access,half_table

STD = np.array([.055,.075,.075,.065,.065,.013,.010,.010,.008,.005,1.6])


def examples(slot,files):
    for i,(s,p,t,_,r,h) in enumerate(cuts.cases(slot,files)):
        tick,y = game.motor.cam.measurement([x[1] for x in p['obs'][t:]])
        yield s,h,dict(group='opening',i=i*4+slot,launch=p['card']['id'],level=max(p['damping']),
                       sign=r['sign'],tick=tick,y=y.tolist())
    states = {r['launch']:s for _,s,r,_,_ in archive.source.inputs(files)}
    for i,(launch,h,labels) in enumerate(archive.memory.inputs(files)):
        if i%4==slot:
            level = (65,53)[i%2]
            tick,y = labels[level]
            yield states[launch],h,dict(group='earned',i=i,launch=launch,level=level,
                                       sign=(-1,1)[i%2],tick=tick,y=np.asarray(y).tolist())


def targets(player,h,r):
    bank = player.bank
    f,d = game.policy.table.forecast(bank,h)
    y = np.asarray(r['y'])
    one = study.Estimates('last')
    one.write(f,d,y,None)
    _,theta = one.read(f,d)
    goals = []
    for label,e in ((f,np.zeros(2)),(y,theta)):
        q,v,t = game.policy.request(bank,player.arm,h,f,label,e,'empirical',r['sign'])
        delta = center.motor.change(player.arm,player.shift,label,q,v,t,bank.limits,r['sign'])[-1]
        goals.append(np.r_[q+delta[:5],v,t+delta[5]])
    j = game.motor.path.retrieve(bank.params,y,np.r_[h['q'][:5],h['ref'][:5]],'metric')[0]
    depth = bank.params['x'][[j],1]
    _,vel,_ = game.motor.path.project(y,depth)
    lo,hi = bank.limits[1:,:5]
    outside = np.maximum(0,np.maximum(lo-goals[1][:5],goals[1][:5]-hi))
    return goals,dict(depth=float(depth[0]),vz=float(vel[0,2]),source_vz=float(bank.params['v'][j,2]),
                      outside=outside.tolist(),demo_rate=bank.params['rate'][j].tolist())


def commands(player,h,goals):
    u = np.stack([game.policy.movement(player.bank,g[:5],g[5:10],g[10],h['ref']) for g in goals])
    assert np.max(abs(u))<=.8
    return u


def proposals(base,info,history,rng):
    z = rng.normal(size=(16,11))
    z = np.vstack((z,-z))
    if not history:
        sample = base+z*STD
        sample[:4] = base
        sample[:4,10] += [-2,-1,1,2]
        sample[4] = base
        sample[4,5:10] = info['demo_rate']
        return sample
    ranked = sorted(history,key=lambda d:-d['score'])
    best = np.array([k['goal'] for k in ranked[:5]])
    step = np.maximum(.22*STD,np.minimum(STD,best.std(axis=0)+.15*STD))
    sample = best.mean(0)+step*z
    sample[:8] = best[0]+step*z[:8]*.55
    return base+np.clip(sample-base,-3*STD,3*STD)


def outcomes(out,goals,sign):
    from scripts.experimental import tt2161_face_audit as face
    y,ap = out['award'],out['approach']
    sides = half_table.outcome(y[:,0],out['landing'])
    feat = face.features(ap,out['pre'])
    for i,g in enumerate(goals):
        row,post = ap[i],out['departure'][i]
        hit = bool(row[18]==1)
        speed = radius = depth = clock = error = None
        gap = float(np.linalg.norm(row[1:4]-row[4:7]))
        if not np.isfinite(gap):
            gap = None
        if hit:
            speed,radius = float(feat['speed'][i]),float(feat['radial'][i])
            depth,clock = float(row[2]),float(60*row[0])
            assert np.isfinite([speed,radius,depth,clock]).all()
            if post[1]==1:
                expected = game.policy.flight.goal(post[5:8],sign,'gravity')
                error = float(np.linalg.norm(post[2:5]-expected))
                assert np.isfinite(error)
        if y[i,0]:
            assert hit
            score = 30+10*int(y[i].all())+int(sides[i]==sign)-radius
        elif hit:
            score = 20-min(9.,error if error is not None else 9.)-radius
        else:
            score = -(gap if gap is not None else 10.)
        yield dict(goal=g.tolist(),hit=hit,speed=speed,radius=radius,depth=depth,clock=clock,
                   gap=gap,error=error,side=int(sides[i]),award=y[i].tolist(),score=float(score))


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,game.motor.BANK,center.motor.forecast.optics.gap.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(k.__file__) for k in (cuts,cuts.prior,source,study,game,game.motor,game.motor.path,
        game.motor.cam,game.policy,game.policy.table,game.policy.flight,game.policy.control,game.policy.servo,
        center,center.motor,center.motor.job,center.motor.forecast,archive,archive.memory,archive.source,
        archive.source.live,access,access.stand,native,native.source,native.old,native.advance,native.advance.a,
        half_table,t,t.A,long,body,face))
    player = center.Player(body.Arm(),False)
    a,hand,sim,stock,guard = access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for s,h,r in examples(slot,files):
                access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                np.testing.assert_allclose(np.r_[s['q'][:5],s['ref'][:5]],np.r_[h['q'][:5],h['ref'][:5]],rtol=0.,atol=1.e-10)
                def evaluate(level,goals):
                    u = commands(player,h,goals)
                    with native.source.surface(a,sim,level):
                        out = native.branch(t,long,a,sim,hand,s,14,u)
                    return list(outcomes(out,goals,r['sign']))
                goals,info = targets(player,h,r)
                ordinary, = evaluate(24,goals[:1])
                frozen,crossing = evaluate(r['level'],goals)
                search = []
                rng = np.random.default_rng(353000+r['launch'])
                while len(search)<96 and not any(all(x['award']) for x in [crossing]+search):
                    batch = proposals(goals[1],info,search,rng)
                    search.extend(evaluate(r['level'],batch))
                rows.append(dict(**r,info=info,frozen=frozen,ordinary=ordinary,crossing=crossing,search=search))
                print(slot,len(rows),len(search),sum(all(x['award']) for x in [crossing]+search),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
