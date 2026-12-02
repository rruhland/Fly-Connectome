"""Add a short consequence-selected strike velocity to TT254's newly earned touch."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import lsq_linear

from . import tt254_consequence_strike as trial

b=trial.bench
ROOT=trial.ROOT
PLAN=ROOT/'drive-protocol.json'
CONTROL=ROOT/'played.json.gz'
N=6


def seal():
    archive=trial._read(CONTROL)
    if (len(archive['rows'])!=trial.BUDGET+2 or sum(r['strike']['feedback']['touch'] for r in archive['rows'])<3
            or any(r['strike']['feedback']['paid'] for r in archive['rows'])):
        raise ValueError('Drive probes only address a repeated reached-but-unpaid contact')
    p=trial._read(trial.PLAN)
    book=dict(assessment=p['assessment'][:N]+[p['assessment'][-3]],
            inputs={str(x):trial._hash(x) for x in (CONTROL,trial.PLAN,
                    Path(__file__).resolve().relative_to(Path.cwd()))},
            design='Up to six additional actual attempts on the same real unchanged 12387 after all eight pose choices touched but none legally landed. Add a single short kinetic drive to the shorter public geometric path, learning its pace/phase and signed elevation from previous actual outcomes and any RGB view of the ball leaving. Do not query the native future, event positions, teacher or a private rollout. Stop learning only after these fixed probes, freeze an actual paid and legally answered choice if any, then make one shot at the independent unchanged broad 8599 draw versus actual stock. Low 4563 remains an untouched-commands negative control. Every issued action and natural point counts.')
    if PLAN.exists() and trial._read(PLAN)!=book:
        raise ValueError('Changed drive assignment')
    trial._write(PLAN,book)


class Drive(trial.Reach):
    def __init__(self,*a,policy,**kw):
        self.policy=policy
        super().__init__(*a,choose=self.pose_choice,**kw)

    def pose_choice(self):
        self.settings=self.policy()
        return None if self.settings is None else self.settings[:3]

    def begin(self):
        super().begin()
        self.afx=None

    def step(self,tick,eye,x,q,ref,base):
        n=len(self.trace)
        goal=super().step(tick,eye,x,q,ref,base)
        e=eye.latest
        if (self.active and not self.afx and e is not None and tick*trial.DT-e.time<.055
                and e.velocity[1]>1. and tick-self.active['tick']>12):
            p,v=e.advance(tick*trial.DT)
            if -1.58<p[1]<-.24 and .78<p[2]<1.62:
                eta=(v[2]+np.sqrt(v[2]**2+19.62*(p[2]-.78)))/9.81
                self.afx=dict(tick=tick,p=p.tolist(),v=v.tolist(),predicted_landing_y=float(p[1]+.925*eta*v[1]))
        if len(self.trace)==n:
            return goal
        amp,lead=self.settings[3:]
        age=(tick-self.active['eta_tick'])*trial.DT
        if age<-.25:
            return goal
        end=np.array(goal[:5])
        _,R,J,W=self.kin.frame(end,True)
        oriented=np.cross(W.T,R[:,2]).T
        desired=np.array([0.,amp,.40*amp])
        residual=np.vstack((J,.075*oriented,.021*np.eye(5)))
        speed=lsq_linear(residual,np.r_[desired,np.zeros(8)],bounds=(-4.5,4.5),
                         max_iter=9,tol=2e-4).x
        phase=np.clip(age+lead,-.080,.120)
        scale=np.clip((age+.25)/.105,0.,1.)
        qd=np.clip(end+speed*phase*scale,self.kin.low,self.kin.high)
        goal=goal.copy()
        goal[:5]=qd
        self.trace[-1].update(goal=goal.tolist(),drive_qdot=speed.tolist(),drive_phase=float(phase),
                              requested_seam_mps=desired.tolist())
        return goal


def rank(r):
    s=r['drive']
    afx=s['outgoing']
    gain=-1.8 if afx is None else -abs(.42-afx['predicted_landing_y'])
    return (*trial.rank(r)[:3],gain,trial.rank(r)[-1])


def choose(rows):
    if not rows:
        return np.array([0., .13, 0., .86, .055])
    best=max(rows,key=rank)
    v=np.asarray(best['drive']['param'])
    results={tuple(r['drive']['param']) for r in rows}
    seen=best['drive']['outgoing']
    # Uphill changes follow a short outgoing flight measured with public RGB.
    extra=.30 if seen is None or seen['predicted_landing_y']<.45 else -.30
    lead=.033
    directions=[(3,extra),(4,lead),(4,-lead),(1,.10),(1,-.10),(3,-extra),(2,.09),(0,.024)]
    if not best['strike']['feedback']['touch']:
        directions=[(4,-lead),(4,lead),(3,-.30),(0,.027)]+directions
    for j,m in directions:
        q=v.copy();q[j]+=m
        q=np.round(np.clip(q,[-.06,-.10,-.09,.40,.012],[.06,.35,.09,1.62,.13]),6)
        if tuple(q) not in results:
            return q
    raise ValueError('No new bounded probe remains')


def run(held=False):
    p=trial._read(PLAN)
    if any(trial._hash(Path(k))!=v for k,v in p['inputs'].items()):
        raise ValueError('Drive inputs changed')
    out=ROOT/('drive-held.json.gz' if held else 'drive.json.gz')
    if held:
        src=trial._read(ROOT/'drive.json.gz')
        winner=max(src['rows'][:N],key=rank)
        if not winner['strike']['feedback']['answered']:
            print('TT254 drive never earned an answered return. Held release untested.',flush=True)
            return
        manifest=ROOT/'drive-held-protocol.json'
        c=trial._read(trial.PLAN)['assessment'][-1]
        trial._write(manifest,dict(assessment=[c,c],receipt=trial._hash(ROOT/'drive.json.gz'),
                                   chosen=winner['drive']['param']))
        n=2
        def policy():
            return np.asarray(winner['drive']['param']) if rows else None
    else:
        manifest=PLAN
        n=N+1
        def policy():
            return choose(rows) if len(rows)<N else np.asarray(max(rows,key=rank)['drive']['param'])
    rows=trial._read(out)['rows'] if out.exists() else []
    if len(rows)==n:
        return
    old=trial._read(trial.prior.NEIGHBORS)
    truth={c['id']:r for c,r in zip(old['cards'],old['rows'],strict=True)}
    core=b.prior.mpc.play
    def factory(*a,**k):
        return Drive(*a,policy=policy,**k)
    def instrument(*a,**k):
        r=core(*a,**k)
        ctrl=a[10]
        trial.check(r,truth[a[7]['id']])
        r['strike']=dict(param=None if ctrl.param is None else ctrl.param.tolist(),
                         feedback=trial.result_flags(r),first_forecast=ctrl.outer_forecast,
                         closest=ctrl.closest,controls=ctrl.trace)
        r['drive']=dict(param=None if ctrl.settings is None else ctrl.settings.tolist(),outgoing=ctrl.afx)
        rows.append(r)
        print('TT254 real drive',len(rows),a[7]['id'],r['drive'],r['strike']['feedback'],flush=True)
        return r
    args=Namespace(n=n,mode='frozen',deck='assessment',cap=b.CAP,feeds=b.FEEDS,resume=out.exists())
    with trial.fast.enabled(),patch.object(b.prior.mpc,'play',instrument):
        b.evaluate(args,b.SOURCE,manifest,out,actor=factory)


def report():
    rows={}
    for name in ('drive','drive-held'):
        path=ROOT/(name+'.json.gz')
        if not path.exists():
            continue
        d=trial._read(path)
        vals=[]
        for c,r in zip(d['cards'],d['rows'],strict=True):
            vals.append(dict(id=c['id'],arm=r['score']['learner'],far=r['score']['opponent'],motor=r['drive'],
                             flags=r['strike']['feedback'],act=len(r['strike']['controls'])))
        rows[name]=dict(receipt=trial._hash(path),rows=vals)
    trial._write(ROOT/'drive-results.json',rows)
    print('TT254 drive results',rows,flush=True)


def verify():
    proof=[]
    for name in ('drive','drive-held'):
        f=ROOT/(name+'.json.gz')
        if not f.exists():
            continue
        d=trial._read(f)
        cand=[max(range(N),key=lambda i:rank(d['rows'][i])),N] if name=='drive' else [0,1]
        with trial.fast.enabled(),patch.object(trial.replay,'arena',b.full.arena):
            for i in cand:
                c,r=d['cards'][i],d['rows'][i]
                v=trial.replay.replay_case(d['ready'],'random',c,r)
                if v['event_sha256']!=trial.digest_json(r['events']):
                    raise ValueError('Drive witness physically changed')
                proof.append(dict(kind=name,index=i,proof=v))
    trial._write(ROOT/'drive-witnesses.json',dict(proofs=proof))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','run','held','report','verify','all'))
    a=p.parse_args()
    if a.stage=='all':
        seal()
        run()
        run(True)
        report()
        verify()
    elif a.stage=='held':
        run(True)
    else:
        globals()[a.stage]()
