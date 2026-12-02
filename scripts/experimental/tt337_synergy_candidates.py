"""Preregistered smooth joint-basis alternatives for two empty low-middle slates."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt307_carried_transfer as source, tt328_continuous_feedback as ordinary
from . import tt284_transaction as isolated
from . import tt302_original_stereo_replay as public
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt337_synergy_candidates')
PLAN=ROOT/'protocol.json'
BASIS=ROOT/'actual-motion-basis.json'
RESULT=ROOT/'results.json'
POOL=Path('artifacts/tt330_tracking_preparation/ordinary/reach/pooled-stock.json')
G=source.game
MP=G.MP
DT=1/60.
CASES=((12647,2,False),(14500,1,False),(12629,3,True))
SIBLING=((10027,4),(11302,8),(7751,6),(4213,3))
RESERVE=((12055,17),(5766,5))
H=MP.HORIZON
AMPLITUDE=.18
DURATIONS=(8,14)
SHORT=4
MAX_DONORS=5


def recorded(file,i):
    d=_read(Path(file))
    j=next(k for k,c in enumerate(d['cards']) if c['id']==i)
    return d,d['cards'][j],d['rows'][j]


def optically_paid(exclude):
    candidates={}
    files={}
    for s in _read(public.PLAN)['roster']:
        i=s['id']
        if i in exclude or s['source'] not in ('tt287-live','tt291-live'):
            continue
        path=public.ROOT/(public.key(s)+'.json.gz')
        evidence=_read(path); used=public.SOURCES[s['source']]
        r=_read(used)['rows'][s['i']]
        if (not evidence['same_events_placements_score'] or
                evidence['original_search_clocks']!=evidence['exact_original_search_outputs'] or r['shot']['id']!=i):
            raise ValueError('The public encoder and optical tape is not the same original execution')
        packet=[]
        for t,x,_,exposure in evidence['public_estimate']:
            if (x is not None and exposure is not None and abs(t*DT-exposure)<.002 and
                    np.isfinite(x).all()):
                packet.append((t,x))
        # Only score-side/time and RGB state are used here. Never read a
        # native contact clock, the true ball path, or the target request.
        points=r['score']['shots']
        for j in range(1,len(points)-1):
            incoming,own,answer=points[j-1:j+2]
            if (incoming['side'],own['side'],answer['side'])!=(-1,1,-1):
                continue
            found=[(t,x,k,y) for (t,x),(k,y) in zip(packet,packet[1:])
                   if x[4]<-.9 and y[4]>.9 and 0<k-t<=8 and t>=16 and x[1]<-.55
                   and incoming['landing']<=t*DT<k*DT<own['landing']]
            if len(found)!=1:
                continue
            t,x,k,y=found[0]
            # Prefer center-low *seen* ball states if possible, but use the
            # completed learned motor response, not any given return target.
            order=(abs(x[0])/.32+abs(x[2]-.96)/.14, i, t)
            receipt=dict(id=i,source=str(used),optical_tape=str(path),scored_group=j,
                         own_score_clock=own['landing'],powered_answer_clock=answer['landing'],
                         optical_last_inward_tick=t,optical_first_outward_tick=k,
                         observed_inward_ball=x,observed_outward_ball=y)
            if i not in candidates or order<candidates[i][0]:
                candidates[i]=order,receipt
                files[i]=(path,used)
    roster=[v for _,v in sorted(candidates.values())[:MAX_DONORS]]
    pins={f for v in roster for f in files[v['id']]}
    return roster,pins,len(candidates)


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
            raise ValueError('Locked physical input or mechanism changed')
        return p
    past=_read(POOL); provenance={}
    all_cases={i for i,_ in SIBLING+RESERVE}|{i for i,_,_ in CASES}
    for file,stamp in past['inputs'].items():
        if _hash(Path(file))!=stamp['tape']:
            raise ValueError('Ordinary fixed baseline changed')
        d=_read(Path(file))
        for c in d['cards']:
            provenance[c['id']]=file
    donors,optical_sources,available=optically_paid(all_cases)
    if len(donors)<3:
        raise ValueError('No adequate release-disjoint physically paid motor support')
    cases=[]
    for i,leg,paid in CASES:
        f=provenance[i];_,c,r=recorded(f,i);o=r['placements']['delivered'][leg]
        if paid!=bool(o['near_landed']) or not paid and o['near_contact'] is not None:
            raise ValueError('Selected miss or protection control changed')
        cases.append(dict(id=i,leg=leg,paid=paid,file=f,card=c,shot=r['shot'],incoming=arrival(r['events'],o),
                          cap=2*leg+3))
    pins=(*[Path(f) for f in past['inputs']],POOL,source.SOURCE,G.weights(source.SOURCE),public.PLAN,
          G.COURSE.OPTIC,G.MP.BANK,Path(G.opponent.__file__),G.opponent.ATLAS,G.opponent.ROUTES,
          *G.opponent.OFFER_SOURCES,Path(MP.__file__),Path(isolated.__file__),*sorted(optical_sources))
    p=dict(schema='tt337-one-native-smooth-synergy-expansion-public-v2',cases=cases,donors=donors,
           donors_available=available,
           reserved_untouched=RESERVE,sibling_docket=SIBLING,cap_per_offer='first powered reply or natural end',
           acquisition='Use ordinary publicly scored-and-answered TT302 camera/encoder-reissue episodes. '
                       'One unambiguous fresh inward→outward visual reversal per awarded episode. End the '
                       'joint trajectory window at the last genuine inward packet, not a true contact clock. '
                       'Rank only by the optically observed lateral/height coordinates; select five distinct '
                       'prior releases excluding every investigation/reserve source. No native impact label.',
           revision='The assisted native-contact-label draft was quarantined on audit before its outcome '
                    'was read by this experimenter. One known case had a saved engineering pilot. Cases, '
                    'candidate family, thresholds and gates did not change. This is reused diagnostic '
                    'data rather than an independent holdout.',
           pins={str(f):_hash(f) for f in pins},durations_ticks=DURATIONS,amplitude_rad=AMPLITUDE,
           gate='At the second actual stock search on the scoped receive, only if neither has any legal or '
                'accepted plan, allow one nine-row native batch on each of the last two independent real optical fits. '
                'Never amend a formerly accepted stock motion. No data enter from the plant except ordinary RGB/encoder state.',
           candidates='The stock continuation or current ordinary desired reference is row zero. Eight smooth '
                      'alternatives combine +/- along two empirical achieved joint modes with two fixed durations. '
                      'The correction and its initial derivative go to zero continuously with amplitude. '
                      'Qualify only an inboard actual simulated blade contact, plausible signed forward drive and '
                      'native legal landing on both optical hypotheses. Apply one qualified candidate for at most '
                      'four ticks before the same plan must qualify again at the current public state. '
                      'All genuine issued updates and outcomes, including failures after a qualified forecast, count.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    print('TT337 sealed',[(q['id'],q['leg']) for q in cases],[(d['id'],d['scored_group']) for d in donors],flush=True)
    return p


def build_basis():
    p=seal()
    if BASIS.exists():
        b=_read(BASIS)
        if b['parent']!=_hash(PLAN):raise ValueError('Wrong actual motor basis')
        return b
    rows=[]; kernels=[]
    for e in p['donors']:
        proof=_read(Path(e['optical_tape']))
        step=e['optical_last_inward_tick']
        real=[r[:6] for r in proof['encoder_blade'] if step-16<=r[0]<=step]
        q=np.asarray(real)[:,1:6]
        if [r[0] for r in real]!=list(range(step-16,step+1)):raise ValueError('Incomplete real public encoder window')
        speeds=np.stack([(q[a+4]-q[a])/(4*DT) for a in (0,4,8,12)])
        if len(q)!=17 or np.linalg.norm(speeds)<.5:
            raise ValueError('Too little actual attained joint motion')
        kernels.append(speeds/np.linalg.norm(speeds))
        rows.append(dict(source=e,original_native_events_sha256=proof['event_sha256'],actual_public_encoders=real))
        print('basis',e['id'],e['optical_last_inward_tick'],flush=True)
    _,s,v=np.linalg.svd(np.vstack(kernels),full_matrices=False)
    modes=v[:2]*np.sign(v[:2,np.argmax(abs(v[:2]),axis=1)].diagonal())[:,None]
    b=dict(parent=_hash(PLAN),physical_rows=rows,normalized_singular_values=s.tolist(),modes=modes.tolist())
    _write(BASIS,b);return b


def family(base,modes):
    all_goals=[np.array(base,copy=True)]; info=[dict(zero=True)]
    for i,mode in enumerate(modes):
        for d in DURATIONS:
            z=np.clip((1+np.arange(H))/d,0.,1.)
            s=z*z*(3.-2.*z)
            for sign in (-1.,1.):
                goals=base.copy()
                goals[:,:5]+=AMPLITUDE*sign*s[:,None]*mode
                all_goals.append(goals);info.append(dict(zero=False,mode=i,duration=d,sign=sign))
    return np.asarray(all_goals),info


class FrozenRotation:
    def __init__(self,x):self.x=x
    def rotation(self,t):return self.x


def hypotheses(eye,t,queue):
    e=eye.latest
    if e is not None and abs(e.time-t*DT)<.002 and (not queue or queue[-1][0].time<e.time):
        w=getattr(eye.filter,'rotation',lambda _:np.zeros(3))(t*DT)
        queue.append((e,np.asarray(w).copy()))


def examine(fork,player,goals,packets,tick):
    done=[];started=process_time()
    # The experiment's observation wrapper is the only instance-scoped step
    # override. Never copy it into the independent normal planner snapshot.
    wrapper=vars(player).pop('step',None)
    try:
        fork.sync_from(player)
    finally:
        if wrapper is not None:
            player.step=wrapper
    a=fork.other; engine=a.engine
    full=np.ascontiguousarray([MP.tail(g,H+MP.TAIL) for g in goals],float)
    K=len(full)
    for f,spin in packets:
        engine.latest=f
        class Camera:
            filter=FrozenRotation(spin)
        engine.tracker=Camera()
        # Each fit supplies its own current optical estimate and bounce status.
        engine.bounced=bool(f.bounced)
        if not engine.sync():raise ValueError('Public forecast failed nominal synchronization')
        tr=np.full((K,H+MP.TAIL,17),np.nan)
        approach=np.empty((K,19))
        feedback=np.zeros((K,9))
        _,y=engine.predict.trajectories(full,MP.AIM,H*DT,traces=tr,approaches=approach,feedback=feedback)
        inspect=[]
        base_at=approach[0,0]
        base_frame=int(np.clip(np.floor(base_at/DT),0,H-1)) if np.isfinite(base_at) else H-1
        def geometry(x,j):
            q=x[j,6:11]
            return a.geometry.pose(q)[0] if np.isfinite(q).all() else None
        root_center=geometry(tr[0],base_frame)
        # Report candidate reach in the real nominal integrator at a common
        # baseline clock, not its desired goal displacement.
        for k,(s,b,h) in enumerate(zip(y,feedback,approach,strict=True)):
            touched=bool(np.isfinite(h[18]) and h[18]==1)
            separating=bool(b[1]>0)
            patch=float(b[8]) if separating else None
            inboard=bool(touched and separating and patch<.063 and abs(h[8])>=.55)
            rel=None
            if touched:
                j=max(1,int(np.clip(np.floor(h[0]/DT),1,H-1)))
                previous,current=geometry(tr[k],j-1),geometry(tr[k],j)
                if previous is not None and current is not None:
                    normal=h[7:10].copy();normal*=1. if normal[1]>=0. else -1.
                    rel=float(((current-previous)/DT-h[15:18])@normal)
            fac=geometry(tr[k],base_frame)
            moved=float(np.linalg.norm(fac-root_center)) if fac is not None and root_center is not None else None
            forward=bool(inboard and rel is not None and rel>=.65 and b[3]>1.05)
            finite=np.isfinite(s[0])
            inspect.append(dict(contact=touched,separated=separating,inboard=inboard,patch_m=patch,
                                forward=forward,signed_approach_mps=rel,
                                nominal_exit=b[2:5].tolist() if separating else None,
                                legal=bool(finite),qualifies=bool(forward and finite),
                                score=float(s[0]) if finite else None,moved_m=moved,
                                native_nearest_ball=h[1:4].tolist() if np.isfinite(h[1:4]).all() else None,
                                native_nearest_center=h[4:7].tolist() if np.isfinite(h[4:7]).all() else None,
                                optical_current_position=f.advance(tick*DT)[0].tolist()))
        done.append(inspect)
    return done,process_time()-started


class Route:
    def __init__(self,actor,modes,leg):
        self.actor=actor;self.modes=np.asarray(modes);self.leg=leg
        self.score=0;self.start_notes=0;self.first_score=True;self.eye=deque(maxlen=2)
        self.tried=False;self.motion=None;self.fork=None;self.release=None;self.trials=[];self.writes=[]

    def paid(self):
        if self.first_score:
            # Ignore printed score of the prerecorded outbound release.
            self.first_score=False
            if not self.actor.notes:return
        self.score+=1
        self.start_notes=len(self.actor.notes)
        self.motion=None

    def action(self,t,eye,x,q,ref,nominal):
        hypotheses(eye,t,self.eye)
        if self.score!=self.leg:return nominal
        notes=self.actor.notes[self.start_notes:]
        if any(r.get('chosen') and r.get('robust')==2 for r in notes):
            self.motion=None
            return nominal
        if self.motion is not None and x is not None and x[4]>.9:
            self.motion=None;return nominal
        rerun=self.motion is not None and (t-self.release)%SHORT==0
        if self.motion is not None and t-self.release>=H:
            self.motion=None;return nominal
        trigger=(not self.tried and len(notes)==2 and notes[-1]['tick']==t and
                 not any(n.get('chosen') or n.get('legal_trials') for n in notes))
        if trigger or rerun:
            self.tried=True
            if len(self.eye)!=2 or not (0.<=t*DT-self.eye[-1][0].time<.052):
                self.trials.append(dict(tick=t,stage='revalidate' if rerun else 'none',failure='no_two_fresh_packets'))
                self.motion=None;return nominal
            if self.fork is None:
                self.fork=isolated.Fork(self.actor,self.actor.priors.online)
            if rerun:
                g0=MP.tail(self.motion[t-self.release:],H)
                goals=np.asarray([g0]);ids=[dict(retained=True)]
            else:
                used=t-self.actor.tick
                path=self.actor.best
                g0=(MP.tail(path[used:],H) if path is not None and 0<=used<self.actor.lease else
                    np.broadcast_to(nominal,(H,6)).copy())
                g0[0]=nominal
                goals,ids=family(g0,self.modes)
            reply,cpu=examine(self.fork,self.actor,goals,tuple(self.eye),t)
            records=[]; choices=[]
            for j,z in enumerate(zip(*reply,strict=True)):
                joint=all(f['qualifies'] for f in z)
                if joint and (rerun or j>0):
                    choices.append((sum(f['score'] for f in z),j))
                records.append(dict(shape=ids[j],forecasts=list(z),qualified_both=joint))
            selected=min(choices)[1] if choices else None
            self.trials.append(dict(tick=t,stage='revalidate' if rerun else 'new',select=selected,
                         candidates=records,cpu_s=cpu,available_ready_q=q.tolist(),available_ref=ref.tolist()))
            if selected is None:
                self.motion=None;return nominal
            if not rerun:
                self.motion=goals[selected].copy();self.release=t
        if self.motion is not None:
            j=t-self.release
            out=self.motion[j].copy()
            self.writes.append(dict(tick=t,requested=out.tolist(),unchanged_nominal=nominal.tolist()))
            return out
        return nominal

    def close(self):
        if self.fork:self.fork.close()


def run(case):
    p=seal();b=build_basis(); i=case['id']
    fn=ROOT/f'{i}-plan.json'; out=ROOT/f'{i}.json.gz'
    spec=dict(assessment=[case['card']],parent=_hash(PLAN),basis=_hash(BASIS),cap=case['cap'])
    if not fn.exists():_write(fn,spec)
    elif _read(fn)!=spec:raise ValueError('Changed exact matched discovery assignment')
    prior,_,old=recorded(case['file'],i)
    play=MP.play
    def shots(f):
        if Path(f)!=G.FEEDS:raise ValueError('Wrong recorded source')
        return {i:case['shot']}
    def tap(*a,**kw):
        arena,actor=a[0],a[10]
        nominal=actor.step;exchange=arena.exchange
        r=Route(actor,b['modes'],case['leg'])
        def step(t,eye,x,q,ref,base):
            now=nominal(t,eye,x,q,ref,base)
            return r.action(t,eye,x,q,ref,now)
        def action(*a,**kw):
            result=exchange(*a,**kw)
            if any(e['kind']=='legal_return' and e['side']==1 for e in result[-1]['events']):
                r.paid()
            return result
        try:
            with patch.object(actor,'step',step),patch.object(arena,'exchange',action):
                row=play(*a,**kw)
        finally:r.close()
        legs=row['placements']['delivered']; q=legs[case['leg']]
        if arrival(row['events'],q)!=case['incoming']:
            raise ValueError('The actual received ball changed before the intervention')
        n=len(row['actions']); k=next((j for j,(x,y) in enumerate(zip(row['actions'],old['actions'])) if x!=y),None)
        first=k if k is not None else n
        sig=lambda r:[e for e in r['events'] if e['time']<=first*DT+1e-9]
        if (not r.writes and k is not None or k is not None and k<r.writes[0]['tick']
                or digest_json(sig(row))!=digest_json(sig(old))):
            raise ValueError('Observer or rejected search changed exact native prefix')
        row['tt337']=dict(trials=r.trials,writes=r.writes,first_changed_tick=k,first_physical_incoming=case['incoming'],
                          paid=bool(q['near_landed']),powered=bool(q['near_landed'] and len(legs)>case['leg']+1),
                          touched=q['near_contact'] is not None)
        print('TT337',i,[(t['tick'],t.get('select')) for t in r.trials],row['score']['learner'],row['score']['opponent'],flush=True)
        return row
    with (patch.object(MP,'play',tap),patch.object(MP,'measured_launches',shots),
          patch.object(G,'CAP',case['cap']),patch.object(G,'checked',lambda:p),ordinary.origin.fast.enabled()):
        G.evaluate(role='tt337',plan=fn,path=out,source=source.SOURCE,draw_count=1)


def result():
    p=seal(); out=[]
    for c in p['cases']:
        f=ROOT/f"{c['id']}.json.gz"; d=_read(f)
        r=d['rows'][0];meta=r['tt337']; stages=[]
        _,_,original=recorded(c['file'],c['id'])
        a,b=(np.asarray(x,dtype=np.float64) for x in (r['actions'],original['actions'][:len(r['actions'])]))
        commands_exact=a.shape==b.shape and a.tobytes()==b.tobytes()
        native_prefix_exact=digest_json(r['events'])==digest_json(original['events'][:len(r['events'])])
        if not meta['writes'] and not (commands_exact and native_prefix_exact):
            raise ValueError('A rejected/closed search changed the original signed control or physical prefix')
        for t in meta['trials']:
            candidates=t.get('candidates',[]); correct=[z['forecasts'] for z in candidates if not z['shape'].get('zero')]
            by_fit=[]
            for alternatives in zip(*correct,strict=True):
                gaps=[1000*np.linalg.norm(np.subtract(q['native_nearest_ball'],q['native_nearest_center']))
                      for q in alternatives if q['native_nearest_ball'] is not None and q['native_nearest_center'] is not None]
                by_fit.append(dict(counts={a:sum(q[a] for q in alternatives) for a in ('contact','inboard','forward','legal','qualifies')},
                                   smallest_reported_center_separation_mm=min(gaps) if gaps else None))
            estimates=[a['optical_current_position'] for a in candidates[0]['forecasts']] if candidates else None
            stages.append(dict(tick=t['tick'],stage=t['stage'],selected=t.get('select'),
                          physical_nominal_both={k:sum(all(y[k] for y in q) for q in correct)
                              for k in ('contact','inboard','forward','legal','qualifies')},
                          by_fit=by_fit,paired_estimate_difference_mm=(1000*np.linalg.norm(np.subtract(*estimates))
                                                                      if estimates else None),
                          maximum_twin_blade_change_mm=max((1000*x['moved_m'] for q in correct for x in q
                             if x['moved_m'] is not None),default=0.),
                          failure=t.get('failure')))
        out.append(dict(id=c['id'],leg=c['leg'],original_paid=c['paid'],paid=meta['paid'],powered=meta['powered'],
                        touched=meta['touched'],fork=meta['first_changed_tick'],stages=stages,
                        actual_signed_stock_command_prefix_exact=commands_exact,
                        actual_stock_event_prefix_exact=native_prefix_exact,
                        actual_controls=len(r['actions']),tape_sha256=_hash(f)))
    _write(RESULT,dict(protocol_sha256=_hash(PLAN),basis_sha256=_hash(BASIS),cases=out,
                        admission=sum(x['powered'] and not x['original_paid'] for x in out)>=2 and out[-1]['powered']))
    print(out,flush=True)


def execute():
    p=seal();build_basis()
    for c in p['cases']:
        if not (ROOT/f"{c['id']}.json.gz").exists():
            run(c)
    result()


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    methods={'seal':seal,'basis':build_basis,'run':execute,'report':result}
    parser.add_argument('stage',choices=methods)
    methods[parser.parse_args().stage]()
