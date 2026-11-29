"""Use earned arm dynamics to arrive at the same receiving angle still moving."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt114_coupled_receiver as base
from . import tt88_inverse_body as motor
from . import tt88_mount_transfer as mounted
from .tt4_transfer_trial import _hash, _read, _write

tt,mpc,school=base.tt,base.mpc,base.school
ROOT=Path('artifacts/tt117_moving_receipt')
PLAN=ROOT/'protocol.json'
DEVELOPMENT=ROOT/'development.json.gz'
HELD=ROOT/'held.json.gz'
GAMES=ROOT/'games.json.gz'
POSITION=-1.60
VELOCITY=-1.45
HANDOFF=base.HANDOFF
QA=.039
RA=.105
DVA=-.70
TICKS=mpc.DT
ANCHORS=(4875,2977,5818,9971)
ARMS=('ordinary','still','moving')


def contract():
    ROOT.mkdir(parents=True,exist_ok=True)
    src=_read(base.PLAN)
    scout=_read(base.SCOUT)
    calibration={c['id']:c for c in src['practice']}
    pair=dict(phase_y=HANDOFF,position=POSITION,velocity=VELOCITY,
              max_elbow_delta_rad=QA,max_any_joint_delta_rad=RA,min_velocity_delta_rad_s=DVA,
              full_pitch_only_after_rgb_inbound=True)
    d=dict(schema='attained-positional-match-velocity-1',
           practice=_hash(base.PRACTICE),practice_plan=_hash(base.PLAN),
           neutral=_hash(base.SCOUT),plant=_hash(mounted.MODEL),feed=_hash(tt.FEEDS),
           development=[calibration[i] for i in ANCHORS],cases=scout['cases'],
           games=src['games'],pair=pair,
           rule='Four prior TT114 practice releases for measured mechanism only, no claims of held transfer. '
                'The original twelve never-played neutral held cards stay out of learning and choose neither '
                'a motor parameter nor a bias. Calibration phase is forced on both alternative arms. In held '
                'and games, the public early low flag controls activation, including ordinary fallback before '
                'committing. Require a same-ball answered hard rescue versus both alternatives and no '
                'lost routine first return, with matched attained phase (q,dq), before whole games.')
    if not PLAN.exists():_write(PLAN,d)
    if _read(PLAN)!=d:raise ValueError('Moving receiver inputs or preregistered state contrast have changed')
    return d


class Kinetic(base.Receiver):
    def __init__(self,*a,mode,force,ordinary_memory,**kw):
        super().__init__(*a,preparation='ordinary',**kw)
        self.mode,self.force=mode,force
        self.moving_memory,self.ordinary_memory=self.memory,ordinary_memory
        self.plant=motor.PlantFit(motor.Body(self.engine.twin),mounted.MODEL) if mode=='moving' else None
        self.stride,self.lo,self.hi=tt.library.limits(self.engine.twin)

    def begin(self):
        super().begin()
        self.choice=None
        self.activated=[]
        self.motion=[]

    def kinetic(self,x,q,ref,desired):
        # Use encoders, their measured difference and our PREVIOUS reference.
        # The learned plant is fitted on native body-only babbling, not ball truth.
        eta=float(np.clip((HANDOFF-x[1])/min(-.96,x[4]),0.,.42))
        n=int(np.clip(np.round(eta/TICKS),1,5))
        t=eta-n*TICKS
        target=min(-1.28,POSITION-VELOCITY*t)
        vmatch=VELOCITY if target< -1.31 else 0.
        drives=np.linspace(-.8,.8,17)
        u=np.tile(np.clip((np.clip(desired,self.lo,self.hi)-ref)/self.stride,-.8,.8)[:5],(len(drives),1))
        u[:,2]=drives
        s=np.broadcast_to(np.r_[q[:5],self.qd[:5],ref[:5]],(len(drives),15)).copy()
        for _ in range(n):s=self.plant.next(s,u)
        cost=((s[:,2]-target)/.022)**2+.47*((s[:,7]-vmatch)/.72)**2 + .025*drives**2
        j=int(np.argmin(cost))
        return float(np.clip(ref[2]+self.stride[2]*drives[j],self.lo[2],self.hi[2]))

    def step(self,tick,eye,x,q,ref,floor):
        if x is not None and x[4]>.9:
            self.choice=None
        if self.mode!='ordinary' and self.choice is None and x is not None and x[4]<-.96 and -.05<x[1]<base.EARLY:
            h=school.low(x)
            eta=(HANDOFF-x[1])/x[4]
            self.choice=bool(self.force or (.865<=h<1.034 and eta>=.165))
            self.activated.append(dict(tick=tick,choice=self.choice,h=float(h),eta=float(eta)))
        self.memory=self.moving_memory if self.choice else self.ordinary_memory
        active=self.choice and x is not None and x[4]<-.96 and -1.00<x[1]<base.EARLY
        if active and self.mode=='still':
            floor=floor.copy()
            a=float(np.clip((-.64-x[1])/.35,0.,1.))
            floor[2]=(1.-a)*min(POSITION,floor[2])+a*floor[2]
        desired=super().step(tick,eye,x,q,ref,floor)
        if active and -.49<x[1]<base.EARLY:
            v=desired.copy()
            if self.mode=='still':
                v[2]=min(POSITION,v[2])
            elif self.mode=='moving':
                v[2]=self.kinetic(x,q,ref,v)
            self.motion.append(dict(tick=tick,y=float(x[1]),q=q.tolist(),qd=self.qd.tolist(),reference=ref.tolist(),
                                    command=float(v[2])))
            return v
        return desired


def attained(row):
    r=next((a for a in row['preparation'] if -.61<a['y']<=HANDOFF),None)
    fired=next((a for a in row['activated'] if a['choice']),None)
    return None if r is None or fired is None or r['tick']-fired['tick']>38 else r


def compare(res):
    a,b=[attained(res[k]) for k in ('still','moving')]
    if a is None or b is None:return dict(eligible=False)
    e=np.asarray(b['q'])-a['q']
    v=np.asarray(b['dq'])-a['dq']
    timing=bool(abs(a['tick']-b['tick'])<=1 and abs(a['y']-b['y'])<.079)
    return dict(eligible=bool(abs(e[2])<=QA and np.max(abs(e[:5]))<=RA and v[2]<=DVA and timing),
                timing=timing,ticks=[a['tick'],b['tick']],y=[a['y'],b['y']],
                q=[a['q'],b['q']],qd=[a['dq'],b['dq']],ref=[a['ref'],b['ref']],
                elbow_error=float(e[2]),elbow_rate_difference=float(v[2]),
                joint_max_error=float(np.max(abs(e[:5]))))


def analyze(d):
    arms=d['rows'][0]['results'].keys() if d['rows'] else []
    scores={a:sum(r['results'][a]['score']['learner'] for r in d['rows']) for a in arms}
    rescues=[r['id'] for r in d['rows'] if r.get('kind')=='hard' and r['same'] and r['phase']['eligible']
             and r['answered']['moving'] and not r['legal']['ordinary'] and not r['legal']['still']
             and all(not a['cad']['penetration_samples'] for a in r['results'].values())]
    losses=[r['id'] for r in d['rows'] if r.get('kind')=='routine' and r['legal']['ordinary']
            and not r['legal']['moving']]
    unsafe=[r['id'] for r in d['rows'] if any(a['cad']['penetration_samples'] for a in r['results'].values())]
    ready=len(d['rows'])==12 and bool(rescues) and not losses and not unsafe and all(r['same'] for r in d['rows'])
    return dict(points=len(d['rows']),scores=scores,
                contrasts=[r['id'] for r in d['rows'] if r['phase']['eligible'] and r['same']],
                rescues=rescues,routine_lost=losses,penetration=unsafe,ready=ready)


def run(stage,maximum):
    p=contract()
    if stage=='plan':return
    path={'development':DEVELOPMENT,'held':HELD,'games':GAMES}[stage]
    seq=p['development'] if stage=='development' else p['cases'] if stage=='held' else p['games']
    if stage=='held':
        health=analyze(_read(DEVELOPMENT))
        if health['points']<len(ANCHORS) or len(health['contrasts'])<2:
            raise ValueError(f'Did not attain enough position-matched differing speeds: {health}')
    if stage=='games' and not analyze(_read(HELD))['ready']:
        raise ValueError('No released physical held rescue with ordinary coverage')
    sig=dict(protocol=_hash(PLAN),deck=stage,training_deck=_hash(DEVELOPMENT) if stage!='development' else None)
    doc=_read(path) if path.exists() else dict(**sig,rows=[])
    if any(doc[k]!=v for k,v in sig.items()):
        raise ValueError('A frozen motor or run input changed')
    fixed=_read(base.PRACTICE)
    slots=[credit for row in fixed['rows'] for credit in row['results']['folded']['credit']][-96:]
    ordinary=[credit for row in fixed['rows'] for credit in row['results']['ordinary']['credit']][-96:]
    acquired=[]
    if stage!='development':
        for row in _read(DEVELOPMENT)['rows']:
            if row['phase']['eligible']:
                acquired.extend(row['results']['moving'].get('credit',[]))
    n=min(len(ordinary),len(slots))
    learned={'ordinary':ordinary[-n:],'still':slots[-n:],'moving':(slots+acquired)[-n:]}
    used={r['id'] for r in p['development']+p['games']}|{r['card']['id'] for r in p['cases']}
    shots=mpc.measured_launches(tt.FEEDS)
    m,ready,reg=tt.material(); ready=np.asarray(ready)
    with np.load(mpc.BANK) as f:raw=tt.mount.LocalField(mpc.DeepField(f,'local'),reg)
    rank=tt.SEASON.fresh.shot.Coverage(_read(tt.SEASON.fresh.RISK))
    with tt.school.enabled(),tt.system.installed(m['v'],m['mount']),mpc.centered(ready):
        a=mpc.arena();cam,rig,*_=mpc.resources(a);cad=mpc.arena(width=64,height=48,detail='cad')
        guard=tt.school.physical.GripClearance(cad.model,stock=True)
        coach=school.Coach(a) if stage=='development' else None
        try:
            for cell in seq[len(doc['rows']):maximum]:
                c=cell['card'] if stage=='held' else cell
                results={}
                for mode in ARMS if stage!='games' else ('ordinary','moving'):
                    with patch.object(mpc,'Fragments',lambda b,e:tt.mount.Carried(
                            b,e,practice=[tt.COURSE.PRACTICE],held=used)):
                        actor=Kinetic(mpc.BANK,raw,register=reg,variant='elastic',budget=28,coverage=rank,
                                      mode=mode,force=stage=='development',memory=base.Replay(learned[mode]),
                                      ordinary_memory=base.Replay(learned['ordinary']))
                    try:
                        actor.priors.home=ready.copy();school.restored(actor)
                        r,opt,entered=base.point(a,cam,rig,ready,c,shots[c['id']],raw,actor,
                                                 capture=stage=='development',first_only=stage!='games')
                        r['activated']=actor.activated
                        r['motion']=actor.motion
                        r['cad']=base.cad_check(cad,guard,c,r)
                        if stage=='development' and mode=='moving':
                            r['lessons']=base.teach(a,cam,guard,coach,c,r,opt,entered)
                            r['credit']=base.credit(a,ready,r)
                        results[mode]=r
                    finally:actor.engine.twin.close()
                phase=compare(results) if 'still' in results else dict(eligible=False)
                deliveries=[r['placements']['delivered'] for r in results.values()]
                same=bool(all(deliveries) and all(deliveries[0][0][k] and all(
                    school.same_trace(deliveries[0][0][k],o[0][k]) for o in deliveries[1:])
                    for k in ('far_contact','near_bounce')))
                if stage=='held':same=same and all(base.matched_actual(r,cell) for r in results.values())
                doc['rows'].append(dict(id=c['id'],phase=phase,same=same,results=results,
                                        kind=cell.get('kind'),legal={k:base.first_legal(r) for k,r in results.items()},
                                        answered={k:base.first_score(r) for k,r in results.items()}))
                _write(path,doc)
                print('TT117',stage,len(doc['rows']),c['id'],phase.get('elbow_error'),phase.get('elbow_rate_difference'),
                      phase['eligible'],{k:base.first_score(r) for k,r in results.items()},flush=True)
        finally:
            cam.close();cad.close();a.close()
    print(analyze(doc),flush=True)


def report():
    p=contract()
    out=dict(protocol=_hash(PLAN))
    for path in (DEVELOPMENT,HELD,GAMES):
        if not path.exists():continue
        d=_read(path)
        flat=[]
        counts={}
        for row in d['rows']:
            grouping=row['kind'] or path.name.split('.')[0]
            arms=counts.setdefault(grouping,{})
            accepted={}
            for k,r in row['results'].items():
                a=arms.setdefault(k,dict(legal=0,answered=0,first_active=0,active_any=0))
                a['legal']+=int(row['legal'][k])
                a['answered']+=int(row['answered'][k])
                a['first_active']+=int(bool(r['activated'] and r['activated'][0]['choice']))
                a['active_any']+=int(any(u['choice'] for u in r['activated']))
                accepted[k]=dict(first=bool(r['activated'] and r['activated'][0]['choice']),
                                 any=any(u['choice'] for u in r['activated']))
            flat.append(dict(id=row['id'],kind=grouping,same=row['same'],legal=row['legal'],
                             answered=row['answered'],activation=accepted,phase=row['phase'],
                             exact_fallback=not accepted['moving']['any'] and
                                            row['results']['moving']['actions']==row['results']['ordinary']['actions']))
        total=len(p['development'] if path==DEVELOPMENT else p['cases'] if path==HELD else p['games'])
        out[path.name]=dict(summary=analyze(d),counts=counts,rows=flat,complete=total==len(flat))
    _write(ROOT/'summary.json',out)
    return out


if __name__=='__main__':
    ps=argparse.ArgumentParser(description=__doc__)
    ps.add_argument('stage',choices=('plan','development','held','games','report'))
    ps.add_argument('--limit',type=int,default=240)
    pp=ps.parse_args()
    if pp.stage=='report':
        print({k:v['summary'] for k,v in report().items() if k!='protocol'},flush=True)
    else:
        run(pp.stage,pp.limit)
