"""Reclassify the reported TT216 low-center and verify the actual paid motion."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt216_long_online_course as new
from . import tt194_within_rally as replay
from . import tt205_reuse_cause as root_trace
from . import tt178_sampling_churn as random_trace
from . import tt150_paid_center as classes
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import load_rows
from .tt116_validate_memory import read_bank
from .tt119_short_experience import bank_model
from .tt125_first_three import previous_states

ROOT=Path('artifacts/tt227_natural_low_audit')
PLAN=ROOT/'protocol.json'
BANK=ROOT/'exact-point-start.npz'
NATIVE=ROOT/'native.json'
PUBLIC=ROOT/'public-opening-and-search.json.gz'
INPUT=new.ROOT/'live-72.json.gz'
OLD=new.ROOT/'live-24.json.gz'
AFTER=new.ROOT/'live-36.json.gz'
MP=replay.mpc
PLANE=-1.53
COURSE=replay.course


class Answered(Exception):
    pass


def coverage(rows):
    counts={k:Counter() for k in ('mixed_upstream_and_deep','same_deep')}
    cases=[]
    for i,r in enumerate(rows):
        for o in r['placements']['delivered']:
            line=o.get('receive_line')
            if not line:continue
            x,z,_=classes.project(line)
            a=classes.category(line['xyz'][0],z)
            b=classes.category(x,z)
            for kind,k in zip(counts,(a,b),strict=True):
                counts[kind][k+'_offered']+=1
                counts[kind][k+'_paid']+=bool(o['near_landed'])
            if a=='center_low' and o['near_landed']:
                cases.append(dict(index=i,leg=o['leg'],upstream_x=line['xyz'][0],deep_x=x,
                                  deep_z=z,physical_class_projection=b))
    return counts,cases


def prepare():
    doc=_read(INPUT)
    if len(doc['rows'])!=72 or doc['cards']!=_read(new.PLAN)['practice']:
        raise ValueError('Changed original first TT216 visit')
    stat,old=coverage(doc['rows'])
    if len(old)!=1 or old[0]['leg']!=0 or old[0]['index']!=26 or doc['cards'][26]['id']!=4317:
        raise ValueError('Did not identify the unique claimed low center')
    first=old[0];r=doc['rows'][26];card=doc['cards'][26];o=r['placements']['delivered']
    if len(o)<2 or not o[0]['near_landed'] or not o[1]['near_bounce']:
        raise ValueError('No true far answer in the original point')
    if not BANK.exists():
        more=_read(AFTER)
        if more['rows']!=doc['rows'][:36] or _read(OLD)['rows']!=doc['rows'][:24]:
            raise ValueError('Original immutable course segments do not agree')
        start,end=load_rows(OLD),load_rows(AFTER)
        with np.load(replay.weights(OLD)) as v:serial=int(v['serial'])
        states=next(g for i,g in enumerate(previous_states(start,end,doc['rows'][24:36],serial),24) if i==26)
        ROOT.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(BANK,states=np.asarray([v[0] for v in states]),goals=np.asarray([v[1] for v in states]),
                            tags=np.asarray([repr(v[2]) for v in states]),serial=serial+2)
    with np.load(BANK) as v:
        serial=int(v['serial']); start=read_bank(v)
    if bank_model(start,serial).priors.digest()!=r['memory']['before']:
        raise ValueError('Point starts from a different actual earned motor bank')
    labels=(_read(new.transfer.CACHE)+new.base.examples(doc['rows'][:26]))[-new.base.CAPACITY:]
    public=[MP.BANK,MP.BANK.with_suffix('.json'),COURSE.OPTIC,COURSE.PRACTICE,new.transfer.CACHE,replay.season.fresh.RISK]
    q=dict(schema='tt227-source-relabel-full-native-v1',source=_hash(INPUT),course=_hash(new.PLAN),
           actual_case=dict(first,release=card['id'],exact_start=r['memory']['before'],point_serial=serial,
                            native_first_far_answer_step=o[1]['near_bounce']['step']),
           coverage=stat,exact_bank=_hash(BANK),public={str(f):_hash(f) for f in public},
           genuine_outcomes_at_boundary=len(labels),label_sha256=digest_json(labels),
           strict_scope='One physical unchanged native complete point. Reconstruct the ordinary optical/encoder policy '
                        'and candidate ancestry up to the next real far legal delivery. Reissue exact archival commands '
                        'from there to the native end, no new training, altered mount, or selected goal. Measure signed '
                        'face and actual x,z at y=-1.53 before its own contact, separate from trajectory projection. '
                        'No alternative ball or motor action is tried on a classified wing or a rim-only donor.')
    if PLAN.exists() and _read(PLAN)!=q:raise ValueError('Original source identity or fixture changed')
    if not PLAN.exists():_write(PLAN,q)
    return q,doc,card,r,start,labels


class MotionOrigin(root_trace.MotionLineage):
    def __init__(self,actor,serial):
        super().__init__(actor,'tt227',serial+1)
        self.demonstrations={}
        for i,(state,g,tag) in enumerate(actor.priors.rows):
            key=new.base.signature(g)
            self.demonstrations.setdefault(key,[]).append((state,i,tag))
        self.receipt=_read(MP.BANK.with_suffix('.json'))

    def retrieval(self,x,q,ref,limit):
        ans=super().retrieval(x,q,ref,limit)
        context=MP.query(x,q,ref)
        for v in self.lookup:
            if v['online']:continue
            found=[]
            for features,i,tag in self.demonstrations.get(v['sha256'],[]):
                card=self.receipt['practice'][tag[0]]
                found.append(dict(static_bank_row=i,release=card['card']['id'],source=card['source'],
                    game_index=card['source_row'],physical_demonstration_hit_s=tag[1]/480.,
                    dist=float(np.linalg.norm(features-context))))
            v['original_public_demonstration']=sorted(found,key=lambda s:s['dist'])
        return ans


def trace():
    p,d,c,r,bank,labels=prepare()
    labels=[dict(record=i,**v) for i,v in enumerate(labels)]
    if NATIVE.exists():raise ValueError('Completed literal physics audit exists')
    ix=p['actual_case']['native_first_far_answer_step']
    first=r['placements']['delivered'][0]['near_contact']
    far=r['placements']['delivered'][0]['far_contact']
    spent=process_time()
    with np.load(MP.BANK) as z:raw=MP.DeepField(z,'local')
    rank=replay.season.fresh.shot.Coverage(_read(replay.season.fresh.RISK))
    used=set(v['id'] for v in d['cards'])
    with replay.enabled(),MP.centered(d['ready']):
        a=MP.arena();res=MP.resources(a);cad=MP.arena(width=64,height=48,detail='cad')
        guard=replay.GripClearance(cad.model,stock=True)
        with patch.object(MP,'Fragments',lambda f,e:replay.Carried(f,e,practice=[COURSE.PRACTICE],held=used)):
            actor=root_trace.AuditPlayer(MP.BANK,raw,coverage=rank,variant='elastic',budget=28,prior_examples=labels)
        actor.uses.restrict(None,labels)
        actor.priors.online.clear();actor.priors.online.extend(bank)
        actor.serial=p['actual_case']['point_serial']
        if actor.priors.digest()!=p['actual_case']['exact_start']:raise ValueError('Wrong source bank')
        lineage=MotionOrigin(actor,actor.serial)
        images=[];requests=[];rng=[];micro=[];cross=[];prev=[]
        xobs=MP.observed
        call=a.exchange
        original=a._contacts
        search=actor.search
        own=a._racket_ids[1];ball=a._geom_ids['ball']

        def capture(eye,t,rgb,q):
            x=xobs(eye,t,rgb,q);state=eye.eye.latest
            images.append(dict(tick=t,rgb=rgb is not None,x=None if x is None else x.tolist(),
                  public_age_s=None if state is None else t*MP.DT-state.time,
                  public_bounced=None if state is None else bool(state.bounced),q=q.tolist()))
            return x

        def issue(u,v):
            i=len(requests)
            if not requests:
                replay.guarded(a,guard)
                prev[:]=[float(a.data.time),a.ball.copy(),a.velocity.copy()]
            got=np.asarray(u).tolist()
            if got!=r['actions'][i]:raise ValueError(f'Historical actor differed before actual answer at {i}')
            entry=dict(tick=i,rate=got,logical_reference=actor.engine.reference.tolist(),
                       normalized_encoders_now=a.joints.tolist(),engine_public_bounce=bool(actor.engine.bounced))
            requests.append(entry)
            ans=call(u,v)
            if a.rival_returns>=2:
                if len(requests)!=ix:raise ValueError('Original actual far answer clock changed')
                raise Answered()
            return ans

        def search_clock(t,*args):
            previous=sys.gettrace()
            gen=random_trace.GeneratorReceipt(actor.rng)
            actor.rng=gen
            before=digest_json(gen.bit_generator.state)
            try:
                sys.settrace(lineage.outer)
                return search(t,*args)
            finally:
                sys.settrace(previous);actor.rng=gen.real
                rng.append(dict(tick=t,before=before,after=digest_json(gen.bit_generator.state),
                                draws=dict(Counter(r[0] for r in gen.draws))))

        def contacts(incoming):
            original(incoming)
            t=float(a.data.time);at=a.ball.copy();v=a.velocity.copy()
            t0,p0,v0=prev
            if far['time']<t<first['time'] and p0[1]>PLANE>=at[1] and v[1]<0.:
                k=(PLANE-p0[1])/(at[1]-p0[1])
                cross.append(dict(time=t0+k*(t-t0),position=(p0+k*(at-p0)).tolist(),
                                  velocity=(v0+k*(v-v0)).tolist(),sample_step=t-t0))
            prev[:]=[t,at,v]
            if not first['time']-1.e-8<=t<first['time']+.045:return
            n=a.data.geom_xmat[own].reshape(3,3)[:,2]
            center=a.data.geom_xpos[own]
            for j,q in enumerate(a.data.contact):
                if q.efc_address<0 or set(q.geom)!={own,ball}:continue
                force=np.zeros(6)
                mujoco.mj_contactForce(a.model,a.data,j,force)
                d=q.pos-center;rn=float(np.linalg.norm(d-n*(d@n)))
                o=q.frame[:3]*(1 if q.geom[0]==own else -1)
                micro.append(dict(time=t,normal_N=float(force[0]),radial_m=rn,signed_alignment=float(o@n),
                    face_radius_m=float(a.model.geom_size[own,0]),point=q.pos.tolist(),blade_center=center.tolist()))
        def note(q):
            return {k:v for k,v in q.items() if k!='reuse_outcome'}

        try:
            with patch.object(a,'_contacts',contacts):
                with (patch.object(MP,'observed',capture),
                      patch.object(a,'exchange',issue),
                      patch.object(actor,'search',search_clock),
                      patch.object(actor.priors,'priors',lineage.retrieval)):
                    try:
                        MP.play(a,*res,d['ready'],c,r['shot'],raw,actor,COURSE.OPTIC,'live',240)
                    except Answered:
                        pass
                if len(requests)!=ix or len(images)!=ix:
                    raise ValueError('Active physical provenance did not reach the actual reply')
                expected=[v for v in r['events'] if v['step']<=ix]
                if digest_json(a.events)!=digest_json(expected):
                    raise ValueError('Original early native event prefix changed')
                if digest_json(list(map(note,actor.notes)))!=digest_json([note(q) for q in r['searches'] if q['tick']<ix]):
                    raise ValueError('Original public search/ranking history changed')
                for u in r['actions'][ix:]:
                    call(u,MP.FAR_COMMAND)
            events=a.events;received=a.point_placements();sc=replay.validate(c,r)
            if (digest_json(events)!=digest_json(r['events'])
                    or digest_json(received)!=digest_json(r['placements'])
                    or digest_json(replay.audit(events,opening_side=1))!=digest_json(sc)):
                raise ValueError('Latter archived physical game changed')
            clearance=a.clearance_result()
            if a.launches!=1 or clearance['samples']!=round(a.data.time/a.model.opt.timestep) or clearance['penetration_samples']:
                raise ValueError('Full physical game did not clear CAD')
            if not len(cross)==1 or not micro:raise ValueError('Missing actual deep crossing or legal native contact')
            weights=np.asarray([max(0.,q['normal_N']) for q in micro])
            if weights.sum()<=0:raise ValueError('No actual normal force')
            weighted={k:float(weights@np.asarray([q[k] for q in micro])/weights.sum()) for k in ('radial_m','signed_alignment')}
            public=[]
            for i,x in enumerate(images):public.append(dict(x,**{k:v for k,v in requests[i].items() if k!='tick'}))
            f=received['delivered'][0];next_offer=received['delivered'][1]
            depart=next(v for v in events if v['kind']=='separation' and v.get('collider')=='learner_racket'
                        and v['time']>=first['time'])
            ancestry=[]
            for note_ in lineage.trace:
                if not far['step']-2<=note_['tick']<=first['step']:continue
                sel=note_['selected'] if note_['selected'] is not None else note_.get('prepared_index')
                chain=[]
                if sel is not None:
                    node=note_['candidates'][sel];chain.append(node)
                    while 'parent' in node:
                        node=note_['candidates'][node['parent']];chain.append(node)
                ancestry.append(dict(tick=note_['tick'],actual_choice=note_['actual_nominal_note'],lineage=chain))
            _write(PUBLIC,dict(schema='tt227-public-stock-opening',protocol=_hash(PLAN),rows=public,
                 all_searches=lineage.trace,rng=rng,actual_opening_ancestry=ancestry))
            _write(NATIVE,dict(protocol=_hash(PLAN),camera=_hash(PUBLIC),card=c,owned=sc['learner'],
                far=sc['opponent'],issued_count=len(r['actions']),matched_camera_issued_count=ix,
                entire_exact_native=True,launches=a.launches,normal_cad=clearance,full_time=float(a.data.time),
                actual_incoming_deep=cross[0],actual_geometry_class=classes.category(cross[0]['position'][0],cross[0]['position'][2]),
                original_offer=f,actual_next_far_answer=next_offer['near_bounce'],
                near_first_solver_contact=micro[0],force_weighted=weighted,contact_solver_samples=micro,
                physical_departure=depart,cpu_s=process_time()-spent))
            print('actual measured deep',cross[0],'first contact',micro[0],'weighted',weighted,
                  'native point',sc['learner'],sc['opponent'],clearance,flush=True)
        finally:
            actor.close();res[0].close();a.close();cad.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('prepare','trace'))
    {'prepare':prepare,'trace':trace}[p.parse_args().stage]()
