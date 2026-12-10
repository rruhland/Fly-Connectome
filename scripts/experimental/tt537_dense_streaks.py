"""A prospective test of real added visual exposures and one fixed camera-only shutter."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import process_time,perf_counter
from unittest.mock import patch
import numpy as np

from . import tt536_interleaved_vision as V,tt462_streak_match as match
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt462_streak_witness import native_stats,update_count

ROOT=Path('artifacts/tt537_dense_streaks')
PLAN=ROOT/'protocol.json';QUOTA=ROOT/'old-optical-shutter.json';RESULT=ROOT/'results.json'
SEED=5374123;RESIDUE=5
ROLES=('stock','dense','shutter')
C=V.C;M=V.M;MP=V.MP

def outside(arm):
    return arm is not None and (arm[4]>.90 or arm[1]<=-1.69)

class Shutter(V.Interleaved):
    """Independent real odd exposures, only on causally visible inward passage."""
    def __init__(self,rig,dt,ignored=True):
        super().__init__(rig,dt,True)
        self.until=-1
    def step(self,t,cam,q):
        if t%2:
            self.dense=t<=self.until
            if not self.dense:self.count['odd_shuttered']+=1
        else:self.dense=True
        result=super().step(t,cam,q)
        x=result[0]
        if not t%2:
            if outside(x):self.until=-1
            elif x is not None and x[4]<-1.10 and -1.69<x[1]<.90:
                self.until=t+5
        return result

def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed benchmark source')
        return p
    old=V.seal();prior=_read(V.OPTICS);p0=_read(V.RESULT)
    if not prior['advance'] or p0['medians'][1]<=p0['medians'][0]:raise ValueError('TT536 did not earn replication')
    pool,raw=match.measured();_,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    g=C.NEAR.source.G;files=set(g.manifests(before=537))
    for z in ROOT.parent.glob('tt[45][0-9][0-9]_*'):
        if z==ROOT:continue
        for k in ('**/protocol.json','*plan.json','*allocation*.json','*starts.json','**/streak-*.json.gz','**/stream-*.json.gz','**/fresh-*-stock.json.gz'):
            files.update(z.glob(k))
    def reserve(o):
        if not isinstance(o,dict):return
        a=o.get('continuation_ids',[])
        if isinstance(a,list) and len(a)<=256:deny.update(i for i in a if isinstance(i,int))
        for k in ('decks','development','fresh','practice','held'):
            v=o.get(k)
            if isinstance(v,dict):
                reserve(v)
                if k=='decks':
                    for x in v.values():reserve(x)
    for f in sorted(files):
        d=_read(f);reserve(d)
        for q in g.fresh.records(d):
            i=q.get('id',q.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(q[k]for k in ('seed','reply_seed')if isinstance(q.get(k),int))
    signature=lambda i:digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    present={signature(i)for i in deny if i in raw};rng=np.random.default_rng(SEED);ids=[]
    for i in rng.permutation(sorted(j for j in pool.eligible(raw,deny,limits)if j%16==RESIDUE)):
        i=int(i);h=signature(i)
        if h not in present:present.add(h);ids.append(i)
        if len(ids)==48:break
    if len(ids)!=48:raise ValueError('Insufficient novel release records')
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    H=[dict(pool.card(i,'full',j,seed()),index=j,opening='random',profile='reach',
             exposure=('compact','lateral')[j%2],reply_seed=seed())for j,i in enumerate(ids[:24])]
    paths=(Path(__file__),Path(V.__file__),V.PLAN,V.RESULT,V.OPTICS,Path(V.C.NEAR.local.partner.__file__),
          C.servo.phase.PLAN,C.servo.phase.WEIGHTS,V.CAM_CHECKPOINT,Path(V.C.speed.__file__),
          Path('artifacts/tt532_protected_selector/protocol.json'),
          *sorted(Path('artifacts').glob('tt534*/**/protocol.json')))
    out=dict(schema='tt537-replicate-direct-interleaved-vision',seed=SEED,raw_residue=RESIDUE,assessment=H,
        shots={str(q['id']):pool.rotate(raw[q['id']]) for q in H},continuation_ids=ids[24:],
        exact_physical_fingerprints={str(i):signature(i)for i in ids},
        pins={str(x):_hash(x)for x in paths},optical_cases=old['optical_audit'],
        gate='Fixed, no fit from fresh returns. On each even clock use only unchanged public estimate. Begin supplemental odd exposures when original observed ball is moving inbound vy<-1.10 between +.90 and -1.69 m, holding up to 5 controls after last resolved cue in case of occlusion. Known outward or too deep closes immediately. Odd estimator still uses true 30Hz odd cadence and unchanged quality/override checks.',
        shutter_optical_admission=dict(reduction_odd_exposures=.30,reduction_sensor_cpu=.10,
            minimum_relative_near_odd_substitutions=.90,near_position_max_increase_mm=.65,near_velocity_max_increase=.08,
            post_bounce_position_max_increase_mm=.80,post_bounce_velocity_max_increase=.20),
        benchmark='24 genuine new complete normal win-carry streaks per admitted role. Stock and full dense always run. Add the precommitted shutter only if exact old-tape optical results support it, no threshold sweep. TT503/TT478 mechanics unchanged and no score signal supplied to controller or shutter.',
        timing='Per-clock process CPU and wall elapsed including actual rendering, optical/motor processing and native physics, versus logical 16.67ms. CPU sampled independently from native simulated time and whole-program latency.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,out);return out

def audit_shutter(core):
    p=seal();C.worker([core]);A=[];B=[]
    for i,case in enumerate(p['optical_cases']):
        f=ROOT/f'old-{i:02d}-shutter.json.gz';orig=V._read(V.filename('audit','dense',i))
        if not f.exists():
            with patch.object(V,'Interleaved',Shutter):row=V.execute(case,'audit','dense')
            _write(f,row);print('TT537 old shutter',row['id'],row['captures'],flush=True)
        row=_read(f)
        if orig['archived_even_rgb_digest']!=row['archived_even_rgb_digest'] or orig['public_base']!=row['public_base']:
            raise ValueError('Shutter changed original even camera or state')
        A.append(orig);B.append(row)
    a=V.measure(A);b=V.measure(B);conf=p['shutter_optical_admission']
    def count(r,k):return sum(x['captures'].get(k,0)for x in r)
    def time(r):return sum(x[0] for q in r for z in q['camera_and_readout_cpu_wall_samples'].values()for x in z)
    ac,bc=count(A,'rendered_1'),count(B,'rendered_1');at,bt=time(A),time(B)
    near=a['sections']['all_actual_inbound_odd'];post=a['sections']['actual_inbound_odd_25ms_post_bounce']
    near_b=b['sections']['all_actual_inbound_odd'];post_b=b['sections']['actual_inbound_odd_25ms_post_bounce']
    def gain(a,b,t):return b['metrics']['used'][t]-a['metrics']['used'][t]
    gates=dict(rendering=(ac-bc)/ac>=conf['reduction_odd_exposures'],actual_cpu=(at-bt)/at>=conf['reduction_sensor_cpu'],
        late_coverage=near_b['changed_packets']/near['changed_packets']>=conf['minimum_relative_near_odd_substitutions'],
        near_pos=gain(near,near_b,'position_mean_mm')<=conf['near_position_max_increase_mm'],
        near_v=gain(near,near_b,'velocity_mean_mps')<=conf['near_velocity_max_increase'],
        bounce_pos=gain(post,post_b,'position_mean_mm')<=conf['post_bounce_position_max_increase_mm'],
        bounce_v=gain(post,post_b,'velocity_mean_mps')<=conf['post_bounce_velocity_max_increase'])
    R=dict(protocol_sha256=_hash(PLAN),identical_even_base_inputs=8,odd_exposures=[ac,bc],sensor_cpu_s=[at,bt],
           near_common=[near,near_b],immediate_postbounce_common=[post,post_b],gates=gates,admit=all(gates.values()))
    _write(QUOTA,C.servo.util.normalize(R));print('TT537 optical shutter admission',gates,R['admit'],flush=True)
    return R

def point(role,card,shot,ordinal,count):
    a,res=M.WORLD[0];camera,rig,stride,lo,hi=res
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    sense=Shutter(rig,a.control_dt) if role=='shutter' else V.Interleaved(rig,a.control_dt,role=='dense')
    actor=C.servo.phase.Player('phased');ref=np.asarray(_read(C.NEAR.source.PLAN)['ready']).copy()
    actions=[];timings=[];even=[];wall,cpu=perf_counter(),process_time()
    with patch.object(M.C.core,'draw',C.plan.DRAW),C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            st=process_time();wt=perf_counter()
            q=a.joints.copy();base,x,used,_,_=sense.step(t,camera,q)
            u=actor.command(x,q,ref,stride,lo,hi)
            ready_cpu=process_time();ready_wall=perf_counter()
            _,_,done,cap,_=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
            timings.append([process_time()-st,perf_counter()-wt,ready_cpu-st,ready_wall-wt])
            actions.append(u.tolist())
            if not t%2:even.append(dict(t=t,rgb_cumulative=sense.K.hexdigest(),optical=None if base is None else base.tolist()))
            if done or cap:break
    s=match.PointCounter(count);s.observe(a.events);r=s.finish();test=update_count(count,native_stats(a.events))
    if r['closing_count']!=test['closing'] or r['reason']!=test['reason']:raise ValueError('Native point settlement changed')
    pl=a.point_placements()
    if any(list(C.plan.DRAW(card,e['leg']))!=e['target'] for e in pl['requested']):
        raise ValueError('Changed response law')
    return C.servo.util.normalize(dict(point_index=ordinal,card=card,shot=shot,actions=actions,events=a.events,
        placements=pl,timing=timings,even=even,captures=dict(sense.count),physical_s=float(a.data.time),
        point_cpu_s=process_time()-cpu,point_wall_s=perf_counter()-wall,**r))

def dest(i,role):return ROOT/f'streak-{i:02d}-{role}.json.gz'

def roles():
    a=_read(QUOTA)
    if a['protocol_sha256']!=_hash(PLAN):raise ValueError('Unrelated input-quality gate')
    return ROLES if a['admit'] else ROLES[:2]

def play(core,part,parts):
    p=seal();C.worker([core]);K=roles();light=_hash(QUOTA)
    for i in range(part,len(p['assessment']),parts):
        offset=i%len(K)
        for role in (*K[offset:],*K[:offset]):
            f=dest(i,role);k=_read(f) if f.exists() else dict(protocol_sha256=_hash(PLAN),shutter_audit_sha256=light,
                role=role,index=i,points=[],complete=False,returns=0)
            if (k['protocol_sha256'],k['shutter_audit_sha256'])!=(_hash(PLAN),light):raise ValueError('Changed native exam conditions')
            match.verify_stream(k,p,i)
            while not k['complete']:
                j=len(k['points'])
                if j and k['points'][-1]['reason']=='timeout':raise ValueError('Actual timeout preserved')
                card,shot=match.serve(p,i,j)
                w=point(role,card,shot,j,k['returns']);k['points'].append(w)
                k.update(complete=w['reason']=='arm_fault',returns=w['closing_count']);match.verify_stream(k,p,i)
                _write(f,k)
                if w['reason']=='timeout':raise ValueError('Incomplete physical streak preserved')
            print('TT537',i,p['assessment'][i]['id'],role,k['returns'],len(k['points']),flush=True)

if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','old','play'))
    a.add_argument('--core',type=int,default=4);a.add_argument('--part',type=int,default=0)
    a.add_argument('--parts',type=int,default=3);r=a.parse_args()
    if r.stage=='seal':seal()
    elif r.stage=='old':audit_shutter(r.core)
    else:play(r.core,r.part,r.parts)
