"""Matched early headless search with/without memory of achieved stock motions."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import process_time,perf_counter

import numpy as np

from . import tt197_flat_six_learning as station
from . import tt206_paid_low_preparation as prior
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import Rollout,BladeIK
from .tt37_opponent_audit import CourtClearance
from .tt44_paired_credit import State
from .tt48_contact_patch import suffix
from .tt39_opportunity_map import projected_height

MP=station.MP
ROOT=Path('artifacts/tt214_achieved_repertoire')
PLAN,OUT,SUMMARY=(ROOT/s for s in ('protocol.json','native.json.gz','summary.json'))
BASE=prior.BASE
CONTROL=prior.SECOND
LIVE200=BASE.parent/'live.json.gz'
K=6
MOVE=51
H=101
CUTOFF=.94
PILOT=32
BATCH=24
ITERS=8
CAPACITY=48
MODES=('global-quality','achieved-repertoire')
N=PILOT+BATCH*ITERS
CELL=np.array([.060,.049,.053,.22])
DESCRIPTOR=(12,24)
Z0=np.zeros(K*5+1)


def seal():
    roles=[(CONTROL,13509,'routine'),(BASE,3821,'central-low'),(BASE,4790,'wing-low')]
    docs={f:_read(f) for f in (BASE,CONTROL)}
    cases=[]
    earlier={r['id'] for r in _read(prior.PLAN)['cases']}
    for source,ident,lane in roles:
        d=docs[source]; i=next(j for j,c in enumerate(d['cards']) if c['id']==ident)
        c,r=d['cards'][i],d['rows'][i];o=r['placements']['delivered'][0]
        if ident in earlier or (c['profile'],c['opening'])!=('reach','random') or not o['near_bounce'] or not o['receive_line']:
            raise ValueError('Need distinct actual unmodified received offers')
        side=o['receive_line']['xyz'][0]; z=projected_height(o['receive_line']); main=o['near_landed']
        if lane=='routine':
            if not (z>=1.047 and main and len(r['placements']['delivered'])>1 and r['placements']['delivered'][1]['near_bounce']):
                raise ValueError('Current sanity case is not naturally paid and answered')
        elif main or z>=1 or (abs(side)<.10)!=(lane=='central-low'):
            raise ValueError('Requires truthful measured low, initial stock miss, and unchanged spatial role')
        far=next(e for e in r['events'] if e['kind']=='separation' and e.get('collider')=='rival_racket')
        t=int(far['step'])+1
        if not far['time']<t/60<o['near_bounce']['time']-.18:raise ValueError('Not sufficiently early physical shared anchor')
        cases.append(dict(id=ident,source=str(source),index=i,lane=lane,card=c,fork=t,h_m=z,x_m=side,old_own=r['score']['learner']))
    cfg=dict(cases=cases,files={str(f):_hash(f) for f in (BASE,CONTROL,prior.PLAN,station.PLAN,
       Path('scripts/experimental/tt29_rally_rollout.cpp'),Path(__file__).resolve().relative_to(Path.cwd()))},
       ready=docs[BASE]['ready'],costs=dict(pilot=PILOT,matched_batches=ITERS,batch=BATCH,per_method=N,
           horizon=H,early_motion=MOVE,breeding_capacity_each=CAPACITY,stock_nominations_per_method=1),
       seed=214291126,descriptor=dict(ticks=DESCRIPTOR,bin_widths=CELL.tolist(),
       measures=['achieved world blade x at tick12','achieved world blade z at tick24','achieved blade x motion tick12→24','achieved face heading x at tick24']),
       procedure='First ordinary previously answered source. Then two separately recorded standard broad-random stock receives that previously missed, including central low. Exact archived first measured launch, original continuous opponent first and later seeds, original same controls until one full real control after far separation, before own bounce. Only the diagnostic teacher may initialize a private native rollout from the attained current body and ball or reuse archived first controls. No camera actor sees those native states, held decision timing, random goal or calculated future trajectories. No teleports and no new shot definition. Current successful effects are tested on fresh native continuations of the same physically attained state and independently verified as actual paid and answered. Not whole points or deployable learning.',
       motion='Add a smoothly interpolated path of six five-joint coupled perturbation knots to the original or time-shifted stock reference-rate sequence, enforce original six-axis constraints, keep grip, and hold after 51 attempted direct clocks. Both modes see the same first stock candidate and early 31 perturbed trials, then identical additional counts and seed draws. Each private integration records achieved encoders. Portfolio keeps the best trajectory in each fixed physical movement bin, even when no legal score exists. Portfolio breeds at most 48 bin elites in fixed bin-hash order. Quality baseline keeps the 48 distinct globally best trials. Both use the identical finite native legal outcome plus graded signed approach/physical separation as tie-break and the same randomized occasional global restarts. Each nominates one novel actual candidate on every case, even if the closest did not look legal. Identical finalists can share one actual replay.',
       gate='Need the original routine exact native repeat and at least one distinct routine true legal return/answer with no CAD penetration before opening the lows. Both low cases then try both methods regardless of the first result. New stock paid-and-answered low must use exact incoming and zero penetration. A specific quality-diversity advantage needs a new such success that was not obtained by equal-compute global-quality. Only a real independently replayable low may enter ordinary camera/encoder-aligned actual reward credit. No full live course in this diagnostic.',
       scheduler='One process, task niceness >=5, OMP_THREAD_LIMIT=1. Begin native assays only after TT200 actual live64 has finished.')
    if [docs[f]['ready'] for f in docs].count(cfg['ready'])!=len(docs):raise ValueError('Stock installation differs')
    if PLAN.exists() and _read(PLAN)!=cfg:raise ValueError('Changed fixed diagnostic')
    _write(PLAN,cfg)
    print([(r['id'],r['lane'],r['fork']) for r in cases],flush=True)


def preflight():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['files'].items()):raise ValueError('Changed protocol input')
    station.nice_required()
    trial=_read(LIVE200)
    if len(trial['rows'])!=len(trial['cards']) or len(trial['rows'])!=64:
        raise ValueError('Await the completed current live TT200 run')
    return p


def base(arch,offset):
    a=np.zeros((MOVE,6)); q=np.asarray(arch['actions'][offset:offset+MOVE]); a[:len(q)]=q
    return a


PH=(np.arange(MOVE)+.5)/MOVE
B=np.exp(-.5*((PH[:,None]-np.linspace(0,1,K))/ .115)**2)
B/=B.sum(axis=1,keepdims=True)


def path(stock,genes):
    g=np.asarray(genes);x=(np.arange(MOVE)+g[-1]*5).clip(0,MOVE-1)
    u=np.stack([np.interp(x,np.arange(MOVE),stock[:,i]) for i in range(6)],axis=1)
    u[:,:5]=np.clip(u[:,:5]+B@g[:-1].reshape(K,5),-.8,.8)
    u[:,5]=stock[:,5]   # grip is not a learned degree of freedom
    return u


def targets(u,ref,stride,lo,hi):
    ref=ref.copy(); x=[]
    for rate in u:
        ref=np.clip(ref+stride*rate,lo,hi);x.append(ref.copy())
    return MP.tail(np.asarray(x),H)


def fit_quality(y,fb,m):
    legal=bool(np.isfinite(y[0])); sep=bool(fb[1]); contact=bool(m[18]==1.)
    if legal:
        q=float(MP.cost(y[None],fb[None])[0][0])-30.
    elif sep:
        v=fb[2:5]; p=fb[5:8]
        # A close rejected stroke should still move safely toward the far
        # half, with an upward component rather than a grazing touch.
        q=2.0*max(0.,2.7-v[1])+1.1*max(0.,.55-v[2])+.7*abs(v[0]) + 8*max(0.,fb[8]-.046)
        if v[1]>.1:
            nt=-p[1]/v[1]
            q+=9*max(0.,.95-(p[2]+v[2]*nt-4.905*nt*nt))
    elif np.isfinite(m).all():
        d=m[1:4]-m[4:7]; n=m[7:10]; norm=abs(float(d@n)); r=np.linalg.norm(d-(d@n)*n)
        q=5.0+13*abs(norm-.021)+24*max(0.,r-.045)+.6*(1-abs(n[1]))
    else:
        q=22.+float(fb[0])
    return float(q),legal,contact,sep


def behavior(ik, trace):
    q=trace[list(DESCRIPTOR),6:11]
    if not np.isfinite(q).all():return None,None
    (a,_),(b,n)=[ik.pose(x) for x in q]
    v=np.array([a[0],b[2],b[0]-a[0],n[0]])
    cell=tuple(np.floor(v/CELL+.5).astype(int).tolist())
    return cell,v.tolist()


def evaluated(a,roll,ik,stock,genes,qref,axis):
    stride=a._joint_increments[axis]*(a.control_dt/a.model.opt.timestep)
    goals=np.array([targets(path(stock,g),qref,stride,a._joint_low[axis],a._joint_high[axis]) for g in genes])
    fb=np.zeros((len(genes),9)); appr=np.full((len(genes),19),np.nan); trace=np.full((len(genes),H,17),np.nan)
    u,y=roll.trajectories(goals,MP.AIM,CUTOFF,feedback=fb,traces=trace,approaches=appr)
    out=[]
    for g,rate,v,f,t,m in zip(genes,u,y,fb,trace,appr,strict=True):
        quality,legal,contact,sep=fit_quality(v,f,m)
        key,d=behavior(ik,t)
        u=rate[:MOVE].copy()
        out.append(dict(gene=np.array(g),tape=u,key=sha256(u.tobytes()).hexdigest(),quality=quality,legal=legal,touch=contact,
                        separated=sep,bin=key,achieved=d,closest=float(f[0]),
                        radial=None if not sep else float(f[8]),departure=None if not sep else f[2:8].tolist()))
    return out


def champion(rows,mode):
    if mode==MODES[0]:
        unique=[]; keys=set()
        for r in sorted(rows,key=lambda r:r['quality']):
            if r['key'] in keys:continue
            keys.add(r['key']);unique.append(r)
            if len(unique)==CAPACITY:break
        return unique
    seen={}
    for r in rows:
        key=r['bin']
        if key is not None and (key not in seen or r['quality']<seen[key]['quality']):seen[key]=r
    # Numerically bad early candidates cannot populate a fictitious cell.
    eligible=sorted(seen,key=lambda k:sha256(repr(k).encode()).digest())[:CAPACITY]
    return [seen[k] for k in eligible] or champion(rows,MODES[0])


def brief(row):
    return {k:v for k,v in row.items() if k not in ('gene','tape')}


def search(a,roll,ik,stock,qref,axis,seed):
    rng=np.random.default_rng(seed); pilot=rng.normal(0,.34,(PILOT,len(Z0)));pilot=np.clip(pilot,-1.,1.)
    pilot[0]=Z0
    ptime=process_time(); start=evaluated(a,roll,ik,stock,pilot,qref,axis); pcpu=process_time()-ptime
    t=np.random.default_rng(seed+215)
    parents=t.random((ITERS,BATCH)); deltas=t.normal(size=(ITERS,BATCH,len(Z0)))
    mix=t.random((ITERS,BATCH)); report={}; choices={}
    for mode in MODES:
        st=process_time(); hist=list(start); stages=[]
        for n in range(ITERS):
            bag=champion(hist,mode); rank=(parents[n]*len(bag)).astype(int)
            center=np.array([bag[i]['gene'] for i in rank]);center[mix[n]<.10]=0
            block=np.clip(center+(.32 if n<4 else .18)*deltas[n],-1.,1.)
            new=evaluated(a,roll,ik,stock,block,qref,axis)
            hist.extend(new); al=champion(hist,mode)
            stages.append(dict(batch=n+1,n=len(hist),occupied=len({r['bin'] for r in hist if r['bin'] is not None}),
                parents=len(al),legal=sum(r['legal'] for r in hist),best=min(r['quality'] for r in hist)))
        if len(hist)!=N:raise ValueError('Unequal candidate budget')
        others=[q for q in hist[1:] if np.max(abs(q['tape']-hist[0]['tape']))>1e-6]
        z=min(others,key=lambda r:r['quality'])
        report[mode]=dict(total=len(hist),cost=process_time()-st+pcpu,common_pilot_cpu_s=pcpu,
            stages=stages,legal=sum(v['legal'] for v in hist),contact=sum(v['touch'] for v in hist),
            represented_motion=sum(v['bin'] is not None for v in hist),
            exact_distinct_issued=len({v['key'] for v in hist}),
            selected=brief(z),history=[brief(v) for v in hist]); choices[mode]=z['tape']
    return report,choices,brief(start[0])


def native_case(p,spec):
    d=_read(Path(spec['source'])); r=d['rows'][spec['index']];card=spec['card'];fork=spec['fork']
    a=MP.arena(width=64,height=48);cad=MP.arena(width=64,height=48,detail='cad')
    try:
        roll=Rollout(a,1);ik=BladeIK(a); guard=CourtClearance(cad.model,articulated=True)
        a.launch(r['shot'],card=card); a.partner.reset(seed=card['seed'])
        for u in r['actions'][:fork]:a.exchange(u,MP.FAR_COMMAND)
        e=[x for x in r['events'] if x['time']<=a.data.time+1e-8]
        if digest_json(e)!=digest_json(a.events) or a._received_bounce:
            raise ValueError('Changed physical early shared body or incoming site')
        snap=State(a); axis=a._arm_ids[1][2];ref=a.data.ctrl[axis].copy()
        beginning=process_time(); info,paths,nominal=search(a,roll,ik,base(r,fork),ref,axis,p['seed']+spec['id'])
        native_search_cost=process_time()-beginning
        # Reissue original (not private reconstruction) once for factual parity.
        branches={}; base_tape=np.asarray(r['actions'][fork:]);branches['stock']=suffix(a,snap,card,r,dict(leg=0),base_tape,clearance=guard)
        branches['stock']['exact_stock_event_prefix']=digest_json([x for x in r['events'] if x['time']<=a.data.time+1e-8])==branches['stock']['event_sha256']
        if not branches['stock']['exact_stock_event_prefix']:
            raise ValueError('Native stock continuation did not reproduce original archive')
        for mode in MODES:
            other=next((k for k,b in paths.items() if k in branches and np.array_equal(b,paths[mode])),None)
            if other is not None:
                branches[mode]=dict(branches[other],shared_execution=other)
                continue
            run=np.pad(paths[mode],((0,120),(0,0)))
            ans=suffix(a,snap,card,r,dict(leg=0),run,clearance=guard)
            ans['actual_followup_legal']=bool(ans['score']['opponent']>=2 and ans['landed'])
            ans['exact_original_receive_line']=digest_json(ans['delivered']['receive_line'])==digest_json(r['placements']['delivered'][0]['receive_line'])
            ans['native_terminal']=any(e['kind']=='point' for e in ans['events'])
            branches[mode]=ans
        return dict(case=spec,nominal_stock=nominal,search=info,actual=branches,native_cpu_s=native_search_cost,
                    fork_optics_scope='No actual teacher image was synthesized or leaked. Native attained ball and body appear only in diagnostic search initialization.',
                    planar_native_commands=list(r['actions'][:fork]))
    finally:a.close();cad.close()


def qualify(a):
    return a['landed'] and a.get('actual_followup_legal',False) and a['clearance']['penetration_samples']==0


def run():
    p=preflight();d=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if d['protocol']!=_hash(PLAN):raise ValueError('Wrong private search receipt')
    st=perf_counter()
    with station.enabled(cameras=False),MP.centered(p['ready']):
        for c in p['cases'][len(d['rows']):]:
            print('start',c['id'],c['lane'],flush=True)
            row=native_case(p,c);d['rows'].append(row);_write(OUT,d)
            print(c['id'],'seconds',round(row['native_cpu_s'],3),[(k,row['search'][k]['legal'],row['search'][k]['stages'][-1]['occupied'],
                 row['actual'][k]['landed'],row['actual'][k].get('actual_followup_legal'),row['actual'][k]['actual']) for k in MODES],flush=True)
            if c['lane']=='routine' and (not row['nominal_stock']['legal'] or not row['actual']['stock']['landed'] or
                    not any(qualify(row['actual'][k]) for k in MODES)):
                d['stopped']='Routine full-native diagnostic failed to earn an actual answered alternative';break
    d['complete']=len(d['rows'])==len(p['cases']);d['elapsed_last_run_s']=perf_counter()-st;_write(OUT,d); report()


def report():
    p=_read(PLAN);d=_read(OUT); rows=[]; gains=[]
    for r in d['rows']:
        record={}
        for k,s in r['search'].items():
            a=r['actual'][k]; record[k]=dict(native_trials=s['total'],cells=s['stages'][-1]['occupied'],
                   nominal_legal=s['legal'],nominal_touches=s['contact'],physical_touch=a['actual'],
                   physical_paid=a['landed'],physical_answer=qualify(a),min_virtual_separation_m=s['selected']['closest'],
                   matched=a['matched_far_hit'] and a['matched_near_bounce'],cad=a['clearance'])
        row=dict(id=r['case']['id'],lane=r['case']['lane'],modes=record,stock_exact=r['actual']['stock']['exact_stock_event_prefix'],
                 common_budget=p['costs']['per_method'],native_cpu_s=r['native_cpu_s'])
        if r['case']['lane']!='routine' and record[MODES[1]]['physical_answer'] and not record[MODES[0]]['physical_answer']:
            gains.append(r['case']['id'])
        rows.append(row)
    _write(SUMMARY,dict(protocol=_hash(PLAN),tape=_hash(OUT),rows=rows,complete_assigned=d['complete'],
                       uniquely_paid_stock_lows=gains,advance=bool(gains and d['complete']),
                       stop=d.get('stopped'),sum_search_cpu_s=sum(r['native_cpu_s'] for r in rows),
                       new_complete_games=0,scope='Exact attained native evaluator, not original optical actor. The physical tape is a teacher qualification only, not a deployable centered skill.'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','run','report'))
    globals()[cli.parse_args().stage]()
