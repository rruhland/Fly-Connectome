"""Does an earned *preparation* move from flat +6 help a new actual stock low?"""

import argparse
from ast import literal_eval
from collections import deque
from pathlib import Path
from time import perf_counter,process_time
from unittest.mock import patch

import numpy as np

from . import tt197_flat_six_learning as station
from . import tt197_flat_six_witness as witness
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt39_opportunity_map import projected_height
from .tt42_feedback_verification import verify_row
from .tt37_joint_report import replay_case

ROOT=Path('artifacts/tt206_paid_low_preparation')
PLAN,OUT,HOLD,CAD=(ROOT/x for x in ('protocol.json','physical.json.gz','retention.json.gz','native.json'))
MP=station.MP
BASE=Path('artifacts/tt200_new_recorded_flights/frozen48.json.gz')
SECOND=Path('artifacts/tt180_retained_rally_skill/after.json.gz')
CENTER=station.stock.ROOT/'live-72.json.gz'
CENTER_BANK=CENTER.with_suffix('').with_suffix('.npz')
ROLES=('stock','mounted-lesson','centered-lesson')
K=7


def groups(doc, tape):
    with np.load(tape) as z:
        epoch=int(z['serial'])-len(doc['rows'])
        states,goals=z['states'].copy(),z['goals'].copy()
        tags=[literal_eval(x) for x in z['tags']]
    groups={}
    for i,k in enumerate(tags):
        if k[0]=='live':groups.setdefault(k,[]).append(i)
    for ix,(card,row) in enumerate(zip(doc['cards'],doc['rows'])):
        own=[s for s in row['score']['shots'] if s['side']==1]
        ds=row['placements']['delivered']
        issued=None
        for o,nxt in zip(ds,ds[1:]):
            line=o['receive_line']
            if not (o['near_landed'] and line and nxt['near_bounce'] and projected_height(line)<1.0):continue
            paid=next(i for i,s in enumerate(own,1) if s['hit']==o['near_contact']['time'])
            tag=('live',epoch+ix+1,paid)
            ixes=groups.get(tag,[])
            if not ixes:continue
            s=states[ixes]*MP.OPEN_NORM
            g=goals[ixes,:K,:5]
            initial=s[:,6:11]+s[:,11:16]
            increments=np.diff(np.concatenate((initial[:,None,:],g),axis=1),axis=1)
            # This is source audit, not a run-time cue. A late credit window
            # can otherwise include the donor's actual impact and swing.
            if issued is None:
                stride=np.asarray(row['motor_audit']['target_rate_limit_rad_s'])/.8/60
                issued=np.asarray(doc['ready'])+np.cumsum(stride*np.asarray(row['actions']),axis=0)
            hit=o['near_contact']['time']*60
            keys=[];lengths=[]
            for m,j in enumerate(ixes):
                found=[int(t) for t in np.flatnonzero(np.max(abs(issued-goals[j,0]),axis=1)<1e-8)
                       if 0 < hit-t < 26 and t+K <= len(issued)
                       and np.allclose(issued[t:t+K],goals[j,:K],atol=1e-8,rtol=0)]
                if len(found)!=1:break
                start,=found; n=int(np.clip(np.floor(hit-1e-7)-start,0,K))
                if n<1:break
                keys.append(start); lengths.append(n)
                increments[m,n:]=0.
            if len(keys)!=len(ixes):continue
            yield dict(id=card['id'],ix=ix,leg=o['leg'],tag=list(tag),height=float(projected_height(line)),
                       x=line['xyz'][0],line=line,roots=dict(readouts=s.tolist(),increments=increments.tolist()),
                       bank_rows=ixes,paid_native=True,source_preparation_audit=dict(tick=keys,kept=lengths,contact_clock=hit))


def item(path,i,why):
    x=_read(path); c,r=x['cards'][i],x['rows'][i]; o=r['placements']['delivered'][0]
    if x['ready']!=_read(station.PLAN)['ready']['center'] or x['carry_sha256']!=_hash(station.START):
        raise ValueError('Stock assessment pose or actually carried bank differs')
    if o['far_contact'] is None or o['near_bounce'] is None or o['receive_line'] is None:
        raise ValueError('No physically offered first ball')
    verify_row(c,r)
    return dict(id=c['id'],row=i,source=str(path),role=why,card=c,actual_opening_height=float(projected_height(o['receive_line'])),
                incumbent_paid=bool(o['near_landed']),actual_receive_line=o['receive_line'])


def seal():
    md=_read(station.OUT); center=_read(CENTER); w=_read(witness.LOW)
    mount=list(groups(md,station.BANK))
    if len(mount)!=1 or mount[0]['id']!=w['card']['id'] or mount[0]['leg']!=w['offer']['leg'] or not w['interior']:
        raise ValueError('Use every retained group from the one actual interior mounted low')
    a=mount[0]; n=len(a['bank_rows'])
    z=list(groups(center,CENTER_BANK))
    def shape(r):
        return np.r_[r['x'],r['height'],r['line']['velocity']]/[.095,.032,.45,.85,.60]
    available=[v for v in z if len(v['bank_rows'])==n and v['x']<-.10]
    comparator=min(available,key=lambda b:float(np.linalg.norm(shape(b)-shape(a))))
    work=[item(BASE,i,role) for i,role in [(4,'low'),(9,'low'),(5,'routine')]]
    inspect=_read(SECOND); used={a['id'],comparator['id'],*station.installation.IDS,*[q['id'] for q in work],
                  *[c['id'] for c in _read(station.stock.PLAN)['practice']]}
    def select(role,used):
        for i,(c,r) in enumerate(zip(inspect['cards'],inspect['rows'])):
            if c['id'] in used or not r['placements']['delivered']:continue
            o=r['placements']['delivered'][0];l=o['receive_line']
            if l is None or not o['near_bounce'] or l['xyz'][0]>=-.10:continue
            h=projected_height(l); landed=o['near_landed']
            if role=='routine' and h>=1.047 and landed or role=='low' and h<1.0 and not landed:
                return item(SECOND,i,role)
        raise ValueError('No independent requested actual control')
    work.append(select('routine',used))
    used.update(x['id'] for x in work)
    later=[item(BASE,6,'low'),item(BASE,1,'low'),select('routine',used)]
    ids={r['id'] for r in [*work,*later]}
    if len(ids)!=len(work)+len(later) or ids & {x['id'] for x in _read(station.START)['cards'][:48]}:
        raise ValueError('Source and entirely distinct physical arrivals overlap')
    for x in [*work,*later]:
        h=x['actual_opening_height']; paid=x['incumbent_paid']
        if not (x['role']=='low' and h<1.0 and not paid or x['role']=='routine' and h>=1.047 and paid):
            raise ValueError('Altered fixed actual physical role')
    files=(BASE,SECOND,CENTER,CENTER_BANK,station.OUT,station.BANK,witness.LOW,station.PLAN,station.START,station.START_BANK,
           Path(__file__).resolve().relative_to(Path.cwd()))
    p=dict(files={str(f):_hash(f) for f in files},donors={'mounted-lesson':a,'centered-lesson':comparator},
            cases=work,retention=later,roles=list(ROLES),
            scope='Two genuine left-low stock misses on TT200 independent recorded feeds, two held stock-paid ordinary offers. All first actual arrivals occur on the original camera, near arm, referee and broad random TT37 opponent. Native diagnostics stop after an actual far answer to the first legal near stroke, or a natural loss. No whole game or source-bank promotion. Neither relative precontact preparation prototype gets an actual hit clock or copied full donor trajectory. Exact owner roots are stripped to public six-camera values, five joint encoders and current lag, and up to the first seven increments fully completed before the actually paid source impact. Center comparator chosen solely by matching native arrival geometry among equally large independently paid left-low groups in the old ordinary full course. Source labels exist in receipt only, not policy features.',
            retrieval='First ordinary search with -.96<optical_y<-.52 and projected deep height <=1.025. Match wing of the projected late arrival and abs(xdeep difference)<=.17, abs(height difference)<=.065, depth<=.19, abs(vy difference)<=1.05; choose nearest by geometry plus encoder and lag. One retrieval per physical point. Add .65 times cumulative prepared increments (per-joint bound .18 rad) to the closest existing legal-memory proposal root, clip to original reference bounds and linearly fade back to stock at ticks 7 through 13. This replaces the last memory root and never adds candidates. No new late finish. Only ordinary native contact search or its normal short preparation selection may issue commands.',
            gate='No new anchored game opens unless a mounted-derived preparation causes a new actual paid and answered low on a shared original physical incoming relative to stock, with no ordinary-control loss, and normal live credit after the paid low produces a nonempty actual stock group. If open, implement retention stage using only the first new stock-paid group and no mounted template. On three entirely disjoint held low/normal starts compare exact frozen stock with these earned stock fragments, no further training. Every missed opportunity, unrecognized gate and unchanged action stays in the denominator.')
    if PLAN.exists() and _read(PLAN)!=p:raise ValueError('Changed sealed preparation mechanism')
    _write(PLAN,p)
    print([(k,v['id'],v['leg'],v['bank_rows']) for k,v in p['donors'].items()],[(s['id'],s['role']) for s in work],[(s['id'],s['role']) for s in later])


def preflight():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['files'].items()):raise ValueError('Changed sealed evidence')
    return p


def projection(x):
    t=(-1.53-x[1])/(.98*x[4])
    return np.array([x[0]+t*x[3],x[2]+t*x[5]-4.905*t*t])


def retrieve(lesson,x,q,ref):
    if x is None or not -.96<x[1]<-.52 or x[4]>=-.9:return None,'outside_public_phase'
    p=projection(x)
    if p[1]>1.025:return None,'not_public_low'
    if lesson is None:return None,'no_template'
    candidates=[]
    for ix,s in enumerate(lesson['readouts']):
        u=projection(np.asarray(s[:6])); delta=p-u
        if p[0]*u[0]<=0 or abs(delta[0])>.17 or abs(delta[1])>.065 or abs(x[1]-s[1])>.19 or abs(x[4]-s[4])>1.05:
            continue
        d=np.linalg.norm(np.r_[delta/[.09,.04],(x[1]-s[1])/.11,(x[4]-s[4])/.65,
                                 (q[:5]-s[6:11])*.35,((ref-q)[:5]-s[11:16])/.35])
        candidates.append((float(d),ix))
    return (min(candidates),None) if candidates else (None,'outside_paid_public_support')


def adapt(old,delta,low,high):
    new=np.asarray(old).copy()
    v=np.clip(.65*np.cumsum(delta,axis=0),-.18,.18)
    new[:K,:5]+=v
    for i in range(K,2*K):new[i,:5]+=v[-1]*((2*K-1-i)/K)
    np.clip(new,low,high,out=new)
    return new


class Probe(station.ContinuePlayer):
    def __init__(self,*args,lesson,**kwargs):
        super().__init__(*args,**kwargs); self.lesson=lesson

    def begin(self):
        super().begin();self.admission=[];self.injected=None;self.nominee=None

    def search(self,tick,x,q,reference,base):
        match,why=retrieve(self.lesson,x,q,reference)
        note=dict(tick=tick,world_ball=x.tolist(),q=q.tolist(),ref=reference.tolist(),admitted=False,why=why)
        self.admission.append(note)
        if self.lesson is None or self.injected is not None or match is None:
            return super().search(tick,x,q,reference,base)
        dis, ix=match
        ordinary=self.priors.priors
        arena=self.engine.twin; lo=arena._joint_low[arena._arm_ids[1][2]];hi=arena._joint_high[arena._arm_ids[1][2]]
        def alternatives(*args,**kw):
            roots=ordinary(*args,**kw)
            if len(roots)<2:
                note['why']='no_second_memory_slot'
                return roots
            g=adapt(roots[0][0],self.lesson['increments'][ix],lo,hi)
            self.nominee=g
            note.update(admitted=True,why=None,slot=ix,distance=dis,old_root=roots[0][0].tolist(),new_root=g.tolist())
            self.injected=tick
            return [*roots[:-1],(g,True)]
        with patch.object(self.priors,'priors',alternatives):
            super().search(tick,x,q,reference,base)
        info=self.notes[-1] if self.notes and self.notes[-1]['tick']==tick else {}
        note['ordinary_result']=info
        note['exact_nominee_selected']=bool(self.nominee is not None and self.best is not None and np.array_equal(self.nominee,self.best))
        self.nominee=None

    def trial(self,goals,*,long=False,traces=False):
        result=super().trial(goals,long=long,traces=traces)
        if self.nominee is not None:
            for i,g in enumerate(goals):
                if np.array_equal(g,self.nominee):
                    f=result[-1][i]; self.admission[-1].setdefault('nominal_seen',[]).append(dict(long=long,
                        legal=bool(result[1][i]),distance=float(f[0]),separated=bool(f[1])))
        return result


def first_only(box,spec,archived,learned):
    a,cam,rig,lim,ready,raw,actor,serial=box; stride,lo,hi=lim; card=spec['card']; t=process_time()
    a.launch(archived['shot'],card=card); a.partner.reset(seed=card['seed']); actor.begin()
    for e in learned:actor.priors.online.append((np.asarray(e['key']),np.asarray(e['goal']),('prior-stock-return',e['tag'])))
    before=actor.priors.digest()
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,station.COURSE.OPTIC)
    ref=np.array(ready);home=ref.copy(); sensed=False; memory=deque(maxlen=150); actions=[]; contacts=[]
    owned=0; earned=[]; answered=False
    stock_contact=a._racket_contact
    def contact(side,location,incoming):
        if side==1:
            g=a._racket_ids[1];d=np.asarray(location)-a.data.geom_xpos[g];R=a.data.geom_xmat[g].reshape(3,3)
            patch=d@R
            contacts.append(dict(time=float(a.data.time),radius=float(np.linalg.norm(patch[:2])),patch=patch.tolist()))
        return stock_contact(side,location,incoming)
    end='safety_time_bound'
    with patch.object(a,'_racket_contact',contact):
        for tick in range(min(a.max_steps,245)):
            q=a.joints;x=MP.observed(eye,tick,cam.capture() if tick%2==0 else None,q)
            if x is not None and x[4]<-.9 and x[1]<-.90:sensed=True
            desired=home
            if x is not None and (x[4]<-.9 or sensed and x[1]<.50):
                goal,conf=raw.get(x,q)
                if goal is not None:desired=home+conf*(goal-home)
            desired=actor.step(tick,eye.eye,x,q,ref,desired)
            u=np.clip((np.clip(desired,lo,hi)-ref)/stride,-.8,.8);sent=np.clip(ref+u*stride,lo,hi)
            _,_,done,capped,info=a.exchange(u,MP.FAR_COMMAND)
            memory.append((tick,x,q,ref,sent));ref=sent;actions.append(u.tolist())
            for e in info['events']:
                if e['kind']!='legal_return':continue
                if e['side']==1 and not owned and audit(a.events,opening_side=1)['learner']>0:
                    tag=('live',actor.serial,1);owned=1
                    if not learned:
                        k=actor.priors.keep(list(memory),tag)
                        earned=[dict(key=s.tolist(),goal=g.tolist(),tag=i) for i,(s,g,j) in enumerate(actor.priors.online) if j==tag]
                        if k!=len(earned):raise ValueError('Credit did not reproduce the actually paid current lesson')
                if e['side']==-1 and owned and a.rival_returns>1:answered=True
            if done or capped: end='native_terminal';break
            if answered: end='actual_far_answer';break
    row=dict(card=card,shot=archived['shot'],opponent_seed=card['seed'],score=audit(a.events,opening_side=1),events=a.events,
             placements=a.point_placements(),motor_audit=a.motor_audit(),actions=actions,contacts=contacts,
             search=actor.admission if isinstance(actor,Probe) else [],learned=earned,termination=end,
             memory=dict(before=before,after=actor.priors.digest()),runtime_cpu_s=process_time()-t)
    verify_row(card,row)
    received=row['placements']['delivered']
    real_answer=bool(len(received)>=2 and received[0]['near_landed'] and received[1]['near_bounce'])
    if real_answer!=answered:raise ValueError('Early stopping did not resolve an actual far reply')
    row.update(paid=bool(received and received[0]['near_landed']),answered=real_answer)
    return row


def case_run(p,spec,kind,learned=()):
    t=perf_counter(); arch=_read(Path(spec['source']))['rows'][spec['row']]
    rule=p['donors'][kind]['roots'] if kind in p['donors'] else None
    base=station.ContinuePlayer
    def construct(*args,**kw):return Probe(*args,lesson=rule,**kw)
    if not issubclass(Probe,base):raise ValueError('Unexpected stock actor type')
    with patch.object(station,'ContinuePlayer',construct),station.actor_resources(_read(station.PLAN),'center') as box:
        out=first_only(box,spec,arch,learned)
    out['wall_s']=perf_counter()-t
    opening=station.opening(arch,out)
    if not opening['matched']:raise ValueError(f'Stock launch did not reproduce actual first incoming {spec["id"]}')
    if kind=='stock':
        if (out['actions']!=arch['actions'][:len(out['actions'])] or
            digest_json(out['events'])!=digest_json(arch['events'][:len(out['events'])])):
            raise ValueError(f'Original stock RGB/head prefix not reproduced on {spec["id"]}')
    return out


def data_screen():
    station.nice_required();p=preflight();d=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if d['protocol']!=_hash(PLAN):raise ValueError('Wrong attempt ledger')
    for i,spec in enumerate(p['cases']):
        if len(d['rows'])<=i:d['rows'].append(dict(id=spec['id'],role=spec['role'],arms={}))
        row=d['rows'][i];arms=row['arms']
        for kind in ROLES if i%2==0 else ('stock','centered-lesson','mounted-lesson'):
            if kind in arms:continue
            v=case_run(p,spec,kind);arms[kind]=v;_write(OUT,d)
            print(spec['id'],kind,'paid',v['paid'],'answered',v['answered'],'native',len(v['actions']),
                  'fired',sum(s['admitted'] for s in v['search']),'contact',v['contacts'],flush=True)
    d['complete']=True;_write(OUT,d)


def adjudicate():
    p=preflight();d=_read(OUT)
    if not d['complete']:raise ValueError('Await every sealed trial')
    cases=[];gain=[];loss=[]
    for r in d['rows']:
        a=r['arms']; root={}
        for k,v in a.items():
            i=next((j for j,(x,y) in enumerate(zip(a['stock']['actions'],v['actions'])) if x!=y),None)
            z=[q for q in v['search'] if q['admitted']]
            root[k]=dict(paid=v['paid'],answered=v['answered'],controls=len(v['actions']),
                admitted=bool(z),at=None if not z else z[0]['tick'],actual_divergence=i,
                root_virtual=None if not z else z[0].get('nominal_seen'),touch=v['contacts'],
                clock_categories=sorted({q['why'] or 'emitted_root' for q in v['search']}),
                credits=len(v['learned']),cpu_s=v['runtime_cpu_s'])
        m=a['mounted-lesson']; b=a['stock']
        if r['role']=='low' and m['paid'] and m['answered'] and not b['paid'] and m['learned']:
            gain.append(r['id'])
        if r['role']=='routine' and b['paid'] and not m['paid']:loss.append(r['id'])
        cases.append(dict(id=r['id'],role=r['role'],arms=root))
    obj=dict(protocol=_hash(PLAN),validated_physical=_hash(OUT),outcomes=cases,mounted_gains=gain,mounted_routine_losses=loss,
             advance=bool(gain and not loss),
             scope='A failed root gate or never issued template is not a global mechanical impossibility. No future labels or held outcome affected any issued command.')
    _write(ROOT/'summary.json',obj)
    return obj


def held():
    station.nice_required();p=preflight();d=_read(OUT); qual=adjudicate()
    if not qual['advance']:raise ValueError('No actually paid transferable original-body lesson')
    winner=next(v for v in d['rows'] if v['id']==qual['mounted_gains'][0])['arms']['mounted-lesson']
    with station.station(_read(station.PLAN),'center',cameras=False):
        real=replay_case(_read(station.PLAN)['ready']['center'],'random',winner['card'],winner)
    if real['clearance']['penetration_samples']:raise ValueError('Natively illegal transfer practice tape')
    _write(CAD,real)
    q=_read(HOLD) if HOLD.exists() else dict(plan=_hash(PLAN),paid_original=_hash(OUT),rows=[],complete=False)
    if q['plan']!=_hash(PLAN) or q['paid_original']!=_hash(OUT):raise ValueError('Held original lesson changed')
    for i,spec in enumerate(p['retention']):
        if len(q['rows'])<=i:q['rows'].append(dict(id=spec['id'],arms={}))
        so=q['rows'][i]['arms']
        for k in ('stock','earned-stock-only'):
            if k not in so:
                so[k]=case_run(p,spec,k,winner['learned'] if k=='earned-stock-only' else ())
                _write(HOLD,q)
    q['complete']=True;_write(HOLD,q)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','data_screen','adjudicate','held'))
    globals()[cli.parse_args().stage]()
