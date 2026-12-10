"""Acquire causal face-build effects at the same physical receipt."""
from argparse import ArgumentParser
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter,process_time
from unittest.mock import patch
import numpy as np
from . import tt516_practice_corpus as C
from . import tt511_physical_course as origin,tt511_departure_action as tilt
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt44_paired_credit import State
from .tt_rally_credit import rally_outcomes

ROOT=C.ROOT;RULE=ROOT/'contrast-protocol.json';OUT=ROOT/'contrasts';GRADE=ROOT/'contrast-results.json'
M=C.M;MP=origin.MP
DOSE=(0.,.04,.08);NEG=-.02;CAP=240

def family_law(row):
    m=row['rollin']
    return lambda card,index: tuple(m['request']) if m and index==m['leg'] else C.plan.DRAW(card,index)

def seal():
    if RULE.exists():
        p=_read(RULE)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Frozen TT516 contrast inputs changed')
        return p
    p=C.plan.seal();R={r['key']:r for r in _read(C.CORPUS)['rows']}
    if len(R)!=len(C.jobs(p,True)):raise ValueError('Finish enrolled stock first')
    known={r['card']['id'] for r in origin.check()['cases']};cases=[]
    def add(key,i,role):
        r=R[key];o=r['receipt'][i] if i<len(r['receipt']) else None
        cases.append(dict(key=key,id=r['id'],leg=i,role=role,scope=r['card']['exposure'],
                          kind=None if o is None else o['kind'],has_cue=bool(o and o['cut']),has_offer=o is not None))
    for o in p['natural']:add(f"stock/{o['id']}",o['leg'],o['role'])
    for a in p['families']:
        for j in range(len(a['requests'])):add(f"family/{a['id']}/{j}",a['leg'],a['role'])
    chosen=[];used=set(known)
    def select(kind,width,count):
        cand=sorted((z for z in cases if z['kind']==kind and z['scope']==width and z['has_cue'] and z['role']=='practice'),
                    key=lambda z: (z['key'].startswith('family/'),digest_json([C.plan.SEED,z['id'],z['leg'],z['key']])))
        for z in cand:
            if z['id'] in used:continue
            used.add(z['id']);chosen.append(z);count-=1
            if count==0:return
    for width in ('compact','lateral'):
        for kind,n in [('short',2),('long',1),('legal',1)]:select(kind,width,n)
    for i,a in enumerate(cases):
        a.update(index=i,commission=a in chosen)
        d=[*DOSE]+([NEG] if a['commission'] and a['kind'] in ('legal','long') else [])
        np.random.default_rng([C.plan.SEED,i]).shuffle(d)
        a['doses']=d
    inputs=[C.plan.PLAN,C.CORPUS,C.PRIOR,Path(__file__),Path(C.__file__),origin.PLAN,Path(tilt.__file__),
            origin.ROOT/'acquisition.json',tilt.body.actuator.board.MAP]
    p=dict(schema='tt516-causal-tilt-course-v1',cases=cases,pins={str(f):_hash(f) for f in inputs},
           ordinary_response=list(DOSE),bounded_negative=NEG,maximum_suffix_clocks=CAP,
           commission_gate='Keep at most one physically paid control loss, command effect >= .025, and either one new independent actual legal+powered short fault rescue or >=3 distinct short-fault receipts with paired public forward velocity rise >= .20 m/s. This gate does not imply deployment.',
           proof='Same complete observed TT503/native prefix followed by observed direct face feedback at exact cue, random branch execution. End at native terminal or settle the own return after a powered answer. Missing vision/outcomes are not imputed.')
    OUT.mkdir(parents=True,exist_ok=True);_write(RULE,p);return p

def prepare(w,case):
    a,res=M.WORLD[0];cam,rig,stride,lo,hi=res
    a.launch(w['shot'],card=w['card']);a.partner.reset(seed=w['card']['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,C.NEAR.source.G.COURSE.OPTIC)
    player=tilt.Player();ref=np.asarray(_read(C.NEAR.source.PLAN)['ready']).copy()
    cut=w['receipt'][case['leg']]['cut'];expect=int(cut['t']);start=process_time()
    for t in range(expect+1):
        q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        if t==expect:
            if any(not np.array_equal(v,cut[k]) for k,v in [('x',x),('q',q),('ref',ref)]):
                raise ValueError(f"Recipe did not reach exact sensor packet {case['key']} at {t}")
            prev=[e for e in w['events'] if e['time']<=float(a.data.time)+1.e-9]
            if digest_json(a.events)!=digest_json(prev):raise ValueError('Actual physical prefix diverged')
            return dict(plant=State(a),color=a.model.geom_rgba.copy(),eye=eye,player=player,ref=ref,q=q,x=x,t=t,
                        prefix_cpu_s=process_time()-start)
        u=player.command(x,q,ref,stride,lo,hi)
        if not np.array_equal(u,w['actions'][t]):raise ValueError(f"Stock command diverged at {t}")
        _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
        if done or capped:raise ValueError('Point stopped before the exact registered prefix')

def branch(w,c,s,amount):
    a,res=M.WORLD[0];cam,rig,stride,lo,hi=res
    s['plant'].restore(a);a.model.geom_rgba[:]=s['color']
    eye=deepcopy(s['eye'],{id(rig):rig});actor=tilt.clone(s['player']);actor.configure('tilt',amount)
    ref=s['ref'].copy();rows=[];wall=perf_counter();cpu=process_time();done=capped=False;leg=c['leg']
    native=[];old_contacts=a._contacts;blade=a.model.geom('learner_racket').id
    def audit(incoming):
        old_contacts(incoming)
        native.append(dict(time=float(a.data.time),center=a.data.geom_xpos[blade].tolist(),
            normal=a.data.geom_xmat[blade].reshape(3,3)[:,2].tolist()))
    with patch.object(a,'_contacts',audit):
        for t in range(s['t'],s['t']+CAP):
            first=t==s['t'];q=s['q'].copy() if first else a.joints.copy()
            x=s['x'].copy() if first else MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
            u=actor.command(x,q,ref,stride,lo,hi);rows.append(origin.packet(t,x,q,ref,u))
            _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
            rr=rally_outcomes(a.events)
            if len(rr)>leg and rr[leg]['legal']:actor.enabled=False
            if done or capped or len(rr)>leg+1 and rr[leg+1]['reward'] is not None:break
    events=list(a.events);rr=rally_outcomes(events);pl=a.point_placements()
    target=rr[leg] if len(rr)>leg else None;later=rr[leg+1] if len(rr)>leg+1 else None
    delivered=pl['delivered'];delivery=delivered[leg] if len(delivered)>leg else None
    stop=delivered[leg+1]['far_contact']['time']*60. if len(delivered)>leg+1 else s['t']+len(rows)
    incoming=None if not delivery or not delivery['near_bounce'] else origin.arrival(events,delivery)
    exp=w['placements']['delivered'][leg]
    want=None if not exp['near_bounce'] else origin.arrival(w['events'],exp)
    if incoming!=want and incoming is not None and want is not None:
        raise ValueError('Same-ball post-cut physical incoming changed')
    if not amount:
        if [q['u'] for q in rows]!=w['actions'][s['t']:s['t']+len(rows)]:raise ValueError('Zero suffix commands changed')
        prefix=[e for e in w['events'] if e['time']<=float(a.data.time)+1.e-9]
        if digest_json(events)!=digest_json(prefix):raise ValueError('Zero suffix events changed')
    d=C.obs_departure([(x['t'],x['x']) for x in rows],s['t'],stop)
    contact=None if not delivery else delivery['near_contact']
    return C.servo.util.normalize(dict(amount=amount,target=target,next_own=later,events=events,placements=pl,public=rows,
        moves=actor.moves,outgoing=d,touched=bool(contact),target_contact=contact,native_geometry_audit_only=native,
        incoming=incoming,expected=want,censor=not done and not(later and later['reward'] is not None),
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))

def compare(stock,other):
    a,b=stock['target'],other['target'];da,db=stock['outgoing']['v'],other['outgoing']['v']
    same=stock['incoming'] is not None and stock['incoming']==other['incoming']
    d=dict(amount=other['amount'],same_incoming=same,
           stock=None if not a else a['reward'],alt=None if not b else b['reward'],
           stock_power=bool(a and a['powered']),alt_power=bool(b and b['powered']),
           stock_next=bool(stock['next_own'] and stock['next_own']['legal']),
           alt_next=bool(other['next_own'] and other['next_own']['legal']),
           stock_touch=stock['touched'],alt_touch=other['touched'],
           public_departure_delta=None if da is None or db is None else (np.asarray(db)-da).tolist(),
           command_delta=max((max(abs(np.asarray(r['actually_issued_delta']))) for r in other['moves']),default=0.))
    if other['target_contact']:
        t=other['target_contact']['time'];base,extra=origin.geometry_at(stock,t),origin.geometry_at(other,t)
        if base is not None and extra is not None:
            axes=tilt.axes(np.asarray(stock['public'][0]['x']))
            d['achieved_contact_transverse_m']=float(np.linalg.norm((axes@(extra[0]-base[0]))[:2]))
            d['achieved_contact_normal_deg']=float(np.degrees(np.arccos(np.clip(abs(base[1]@extra[1]),0.,1.))))
    return C.servo.util.normalize(d)

def get_case(c):
    return OUT/(str(c['index']).zfill(2)+'.json.gz')

WORK_STOCK={}
def init(cores):
    global WORK_STOCK
    C.worker(cores)
    WORK_STOCK={x['key']:x for x in _read(C.CORPUS)['rows']}
def collect(c):
    f=get_case(c)
    if f.exists():return _read(f)['summary']
    w=WORK_STOCK[c['key']];P=dict(case=c,stock_hash=w['physical_hash'])
    if not c['has_cue']:
        P['summary']=dict(**c,missing='no_measured_approach' if c['has_offer'] else 'no_requested_receipt_reached')
    else:
        with patch.object(M.C.core,'draw',family_law(w)),C.NEAR.local.partner.enabled([]):
            s=prepare(w,c);B=[branch(w,c,s,d) for d in c['doses']]
        z=next(q for q in B if q['amount']==0.)
        P.update(cut=w['receipt'][c['leg']]['cut'],prefix_actions=w['actions'][:s['t']],branches=B)
        P['summary']=dict(**c,cue=P['cut']['key'],setup_cpu_s=s['prefix_cpu_s'],
            branch_cpu_s=sum(q['cpu_s'] for q in B),comparisons=[compare(z,q) for q in B if q['amount']])
    _write(f,P)
    return P['summary']

def gate(rows):
    up=[(a,r) for a in rows for r in a.get('comparisons',[]) if r['amount']>0 and r['same_incoming']]
    admitted=[]
    for amount in DOSE[1:]:
        x=[(a,r) for a,r in up if r['amount']==amount]
        rescue={(a['id'],a['leg']) for a,r in x if a['kind']=='short' and a['key'].startswith('stock/') and
                r['stock']==0 and r['alt']==1 and r['alt_power'] and r['command_delta']>=.025}
        dep={(a['id'],a['leg']) for a,r in x if a['kind']=='short' and r['public_departure_delta'] is not None and
                r['public_departure_delta'][1]>=.20 and r['command_delta']>=.025}
        loss={(a['id'],a['leg']) for a,r in x if a['kind']=='legal' and r['stock']==1 and r['alt']==0}
        if len(loss)<=1 and (rescue or len(dep)>=3):admitted.append(amount)
    return admitted

def run(cores,stage):
    p=seal()
    if stage=='seal':return
    Q=p['cases'];C0=[c for c in Q if c['commission']]
    def batch(rows):
        pending=[c for c in rows if not get_case(c).exists()]
        if pending:
            with get_context('spawn').Pool(len(cores),initializer=init,initargs=(tuple(cores),)) as P:
                for r in P.imap_unordered(collect,pending,chunksize=1):
                    print('TT516 contrast',r['key'],r['leg'],r['kind'],
                          r.get('missing',[(q['amount'],q['stock'],q['alt'],q['alt_power']) for q in r.get('comparisons',[])]),flush=True)
        return [_read(get_case(c))['summary'] for c in rows]
    commissioning=batch(C0);dosages=gate(commissioning)
    print('TT516 commissioned positive amounts',dosages,flush=True)
    R=batch(Q) if dosages and stage=='course' else commissioning
    _write(GRADE,dict(protocol_sha256=_hash(RULE),commissioning=commissioning,admitted=dosages,rows=R,
                      complete=len(R)==len(Q),expected=len(Q)))

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','commission','course'))
    cli.add_argument('--cores',nargs='+',type=int,default=[2,4]);args=cli.parse_args();run(args.cores,args.stage)
