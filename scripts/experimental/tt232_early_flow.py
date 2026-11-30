"""Audit late motor credit and test one release-independent preparatory joint flow."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt194_within_rally as native
from . import tt216_long_online_course as learned
from .tt19_view_full_game import digest_json
from .tt39_turn_time import turn_time
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows
from .tt150_paid_center import project

MP, COURSE = native.mpc, native.course
ROOT = Path('artifacts/tt232_early_flow')
AUDIT = ROOT / 'credit-clock.json'
PLAN = ROOT / 'protocol.json'
OUT = ROOT / 'development.json.gz'
HELD = ROOT / 'held.json.gz'
SOURCE = learned.ROOT / 'live-72.json.gz'
EXAM = learned.ROOT / 'exam72.json.gz'
CLOCK = Path('artifacts/tt126_far_reversal/clock.json.gz')
DEMO = Path('artifacts/tt56_postures/postures.json')
TEACHER = Path('artifacts/tt228_stock_depth_teacher/early-native.json.gz')
TEACHER_RGB = TEACHER.with_name('camera-lesson.json.gz')
DT = MP.DT
MIN_Y = .58
MAX_TICKS = 20
AMPLITUDE = .22


class Clock:
    """Causal generic outbound phase; no transverse data or opponent prediction."""
    def __init__(self):
        self.last = None
        self.ready = True

    def update(self, tick, x, stamp):
        if x is not None and x[4] < -.9:
            self.ready = True
            self.last = None
            return False
        if (not self.ready or x is None or stamp is None or tick * DT - stamp > .043
                or x[4] <= .9 or not MIN_Y < x[1] < 1.44):
            return False
        if self.last is None:
            self.last = stamp
        elif stamp > self.last + .008:
            self.ready = False
            self.last = None
            return True
        return False


def credit(standard, read_through):
    """Exact anchor mask and forward sent-reference index in Credited.keep."""
    a = [(t, None if x is None else np.asarray(x)) for t, x in standard
         if read_through-150 < t <= read_through]
    hit = turn_time(a)
    if hit is None:
        return hit, [], []
    anchors = [i for i, (t, x) in enumerate(a) if hit-21 <= t <= hit-3
               and x is not None and x[4] < -.9 and x[1] < -.62][::3]
    windows = [[t for t, _ in a[i:i+MP.HORIZON]] for i in anchors]
    return hit, [a[i][0] for i in anchors], windows


def median(rows, key):
    v = [a[key] for a in rows if a[key] is not None]
    return dict(n=len(v), median=None if not v else float(np.median(v)),
                bounds=None if not v else [min(v), max(v)])


def telemetry():
    doc = _read(CLOCK)
    if not doc['complete'] or not all(r['exact'] for r in doc['rows']):
        raise ValueError('Stock RGB calibration must have exact native replay')
    clocks, paid = [], []
    for r in doc['rows']:
        frames = r['frames']
        obs = [(f['t'], f['standard']) for f in frames]
        events = r['events']
        tr = Clock()
        marks = [f['t'] for f in frames if tr.update(f['t'], f['standard'], f['standard_clock'])]
        far = [e for e in events if e['kind']=='contact' and e.get('side')==-1]
        for j, e in enumerate(far):
            stop = far[j+1]['time'] if j+1 < len(far) else float('inf')
            start = far[j-1]['time'] if j else -.01
            cue = next((t for t in reversed(marks) if start<t*DT<e['time']+.07), None)
            clocks.append(dict(release=r['id'],leg=j, far=e['time'],permit=cue,
                               lead_ms=None if cue is None else 1000*(e['time']-cue*DT)))
            hit = next((x for x in events if x['kind']=='contact' and x.get('side')==1 and e['time']<x['time']<stop),None)
            reward = next((x for x in events if hit and x['kind']=='legal_return'
                           and x['side']==1 and hit['time']<x['time']<stop),None)
            if not reward or reward['step']-1>frames[-1]['t']:
                continue
            near = next(x for x in events if x['kind']=='legal_return' and x['side']==-1 and e['time']<x['time']<hit['time'])
            sep = next(x for x in events if x['kind']=='separation' and x.get('collider')=='rival_racket' and e['time']<x['time']<near['time'])
            view = next((t for t,x in obs if t*DT>=sep['time'] and x is not None and x[4]<-.9),None)
            seal, starts, windows = credit(obs,reward['step']-1)
            sent = sorted(set(t for w in windows for t in w))
            def lag(t, event):
                return None if t is None else 1000*(t*DT-event)
            paid.append(dict(release=r['id'],leg=j,optical_reversal=seal,first_inbound_stereo=view,
                             far=e['time'],near_bounce=near['time'],own_contact=hit['time'],
                             reward=reward['time'],anchors=starts,stored_sent_reference=sent,
                             before_far=sum(t*DT<e['time'] for t in sent),
                             before_near_bounce=sum(t*DT<near['time'] for t in sent),
                             first_minus_own_ms=lag(sent[0] if sent else None,hit['time']),
                             first_minus_bounce_ms=lag(sent[0] if sent else None,near['time']),
                             first_minus_far_ms=lag(sent[0] if sent else None,e['time']),
                             first_minus_inbound_ms=lag(sent[0] if sent and view is not None else None, (view or 0)*DT)))
    teacher = _read(TEACHER)
    if not teacher['complete']:
        raise ValueError('Teacher receipt not final')
    available = [(r,a) for r in teacher['rows'] for a in r['nominated'] if a['actual']['qualified']]
    if len(available)!=1:
        raise ValueError('Expected one independent teacher for timing only')
    r,a = available[0]
    events = a['actual']['events']
    far = next(x['time'] for x in events if x['kind']=='contact' and x.get('side')==-1)
    own = next(x['time'] for x in events if x['kind']=='contact' and x.get('side')==1)
    near = next(x['time'] for x in events if x['kind']=='legal_return' and x.get('side')==-1)
    first = a['fork']+max(a['phase'],0)
    result = dict(source=_hash(CLOCK), teacher_receipt=_hash(TEACHER),
        teacher=dict(case_index=r['case']['index'],first_changed_t=first,far=far,near_bounce=near,
                     own_contact=own,native_radius_m=a['actual']['actual']['radius'],
                     counterfactual_earliest_if_perfect_reversal=own-21*DT,
                     before_far_ms=1000*(far-first*DT)),
        early_clock=dict(lead=median(clocks,'lead_ms'),far_strikes=len(clocks),
                         at_least_100ms_before_far=sum((d['lead_ms'] or 0)>=100 for d in clocks),
                         rows=clocks),
        credit_windows=dict(paid=len(paid),n_with_credit=sum(bool(x['anchors']) for x in paid),
                            summary={k:median(paid,k) for k in ('first_minus_own_ms','first_minus_bounce_ms',
                                'first_minus_far_ms','first_minus_inbound_ms')},
                            any_before_far=sum(bool(x['before_far']) for x in paid), rows=paid))
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(AUDIT,result)
    print('TT232 optical training deadline',result['teacher'],result['early_clock']['lead'],
          result['credit_windows']['summary'],flush=True)


def body_mode():
    """Shared signed elbow/pitch mode of paid early motion in each old lane."""
    doc = _read(DEMO)
    lane = np.asarray([np.median([np.asarray(r['early'])[2:4]-np.asarray(doc['home'])[2:4]
                                 for r in doc['rows'] if r['lane']==i],axis=0) for i in range(3)])
    common = np.median(lane,axis=0)
    mode = [0., 0., *(common/np.max(abs(common))).tolist(), 0.]
    return dict(mode=mode, lane_median_elbow_pitch=lane.tolist(), donor_rows=len(doc['rows']),
                excluded=sorted({r['id'] for r in doc['rows']}))

def teacher_clock():
    # This can run independently after the TT228 camera audit publishes.
    d=_read(TEACHER_RGB)
    c=d['capture']; e=c['events']; rows=c['public_rows']; ledger=d['ledger']
    if not d['qualifies'] or not c['actual_paid'] or not c['powered_answer'] or len(rows)!=len(c['actions']):
        raise ValueError('Need a fully imaged, physically paid independent teacher')
    if [(r['tick'],r['u']) for r in rows]!=list(enumerate(c['actions'])):
        raise ValueError('Teacher images do not align with actually issued controls')
    end=native.legal_own(e)[0]
    first=next(x['tick'] for x in rows if max(abs(v) for v in x['u'][:5])>1e-9)
    a,b,w=credit(((r['tick'],r['pv']) for r in rows),end['step']-1)
    if not b:
        raise ValueError('Expected at least a creditable late motor window on the actual teacher')
    q=dict(native_source=_hash(TEACHER),public_source=_hash(TEACHER_RGB),first_nonzero_motor_control=first,
        first_public_two_raw_inward=ledger['immediate_far_camera']['at'],
        first_registered_public_forecast=ledger['first_usable_forecast']['at'],
        paid_at_tick=end['step']-1,recovered_turn_tick=a,anchor_ticks=b,
        exact_issued_reference_ticks=sorted(set(t for line in w for t in line)),
        early_issued_ticks_not_stored=[i for i in range(first,b[0]) if max(abs(v) for v in rows[i]['u'][:5])>1e-9],
        mechanical_rule='Apply actual keep index/sent-reference rule to TT228 exact full forced-sensor stream only. '
                        'This is counterfactual storage coverage. The TT228 examiner did not update the deployed learner.')
    _write(ROOT/'teacher-credit.json',q)
    print(q,flush=True)


class Flow:
    """A bounded phase/encoder feedback controller, never a retrieved waveform."""
    def __init__(self, direction, amplitude, home):
        self.d = np.asarray(direction)
        self.rad = amplitude
        self.home = np.asarray(home)[:5]
        self.parts = self.d != 0.
        self.clock = Clock()
        self.last_q = None
        self.active = None
        self.last_view = None
        self.receipts = []

    def step(self,t,est,stamp,q,ref,ordinary,leased):
        dt = DT
        q = np.asarray(q)[:5]
        v = np.zeros(5) if self.last_q is None else (q-self.last_q)/dt
        self.last_q = q.copy()
        allowed = self.clock.update(t,est,stamp)
        if stamp is not None and est is not None:
            self.last_view = stamp
        if allowed and not self.receipts:
            self.active = None
            if not leased and np.max(abs(q-self.home))<.17 and np.max(abs(v))<1.7:
                self.active = dict(tick=t, q=q.tolist(), ref=ref.tolist(), vel=v.tolist(), amplitude=self.rad,
                                   initial_optical=est.tolist(), handoff=None, controls=[])
                self.receipts.append(self.active)
        if self.active is None:
            return ordinary
        a = self.active
        age = t-a['tick']
        cause = ('ordinary_lease' if leased else
                 'inbound' if est is not None and est[4]<-.9 else
                 'stale' if self.last_view is None or t*dt-self.last_view>.085 else
                 'elapsed' if age>=MAX_TICKS else None)
        if cause:
            a['handoff'] = dict(tick=t, reason=cause, q=q.tolist(), vel=v.tolist(), ref=ref.tolist())
            self.active = None
            return ordinary
        if self.rad==0.:
            return ordinary
        # Regulate *measured* progress to a signed moving corridor.
        # The normal reference integrator (including all true joint/drive
        # caps) is left in charge. The ordinary command on untouched axes,
        # and the entire ordinary planning state, are never replaced.
        w = self.rad*min(1.,(age+1)/11.)
        error = self.home+self.d*w-q
        speed = np.clip(11.*error-.26*v,-2.45,2.45)
        desire = np.array(ordinary,copy=True)
        goal = ref[:5]+dt*speed
        lo,hi = self.home-abs(self.rad*self.d),self.home+abs(self.rad*self.d)
        desire[np.flatnonzero(self.parts)] = np.clip(goal,lo,hi)[self.parts]
        a['controls'].append(dict(tick=t,q=q.tolist(),vel=v.tolist(),reference=ref.tolist(),desired=desire.tolist()))
        return desire


def source_rows(doc, mode):
    for i, (c,r) in enumerate(zip(doc['cards'],doc['rows'])):
        if (c['id'] in mode['excluded'] or c['opening']!='random' or c['profile']!='reach'
                or any(v['draw']!='random' for v in r['placements']['requested'])):
            continue
        if not r['placements']['delivered']:
            continue
        z = r['placements']['delivered'][0]
        if z.get('receive_line') and z.get('near_bounce') and z.get('far_contact'):
            x,h,_ = project(z['receive_line'])
            yield dict(i=i,id=c['id'],x=x,h=h,paid=z['near_landed'],answered=len(r['placements']['delivered'])>1)


def choose(doc, mode, weak, central):
    rows = list(source_rows(doc,mode))
    hard = [r for r in rows if not r['paid'] and r['h']<1.032][:weak]
    routine = [r for r in rows if r['paid'] and r['answered'] and r['h']>1.047]
    guards = [next(r for r in routine if r['x']<-.14),next(r for r in routine if r['x']>.14)]
    if central:
        guards.append(next(r for r in routine if abs(r['x'])<.10))
    if len(hard)!=weak:
        raise ValueError('Not enough pinned genuine opening difficulties')
    return [dict(r,role='weak') for r in hard]+[dict(r,role='routine') for r in guards]


def plan():
    mode = body_mode()
    doc, exam = _read(SOURCE), _read(EXAM)
    train, examrows = choose(doc,mode,4,False), choose(exam,mode,3,True)
    if doc['ready']!=exam['ready'] or len(exam['rows'])!=24 or len(doc['rows'])!=72:
        raise ValueError('Need the fixed TT216 72-game motor bank and its complete held exam')
    if len({r['id'] for r in train+examrows})!=len(train+examrows):
        raise ValueError('Do not assess release repetitions')
    if {r['id'] for r in train+examrows}&{12968,7775,14183,3395,2789,4359}:
        raise ValueError('Exclude TT228 action-teacher and potential transfer roles')
    if _read(AUDIT)['early_clock']['at_least_100ms_before_far']<40:
        raise ValueError('Generic early clock had insufficient ability to precede far impact')
    labels = (_read(learned.transfer.CACHE)+learned.base.examples(doc['rows']))[-learned.base.CAPACITY:]
    res = dict(schema='tt232-bounded-joint-flow-1',sources={str(f):_hash(f) for f in
              (SOURCE,native.weights(SOURCE),EXAM,DEMO,AUDIT,MP.BANK,COURSE.PRACTICE,COURSE.OPTIC,
               learned.transfer.CACHE,native.season.fresh.RISK)},
               ready=doc['ready'],development=train,held=examrows,
               mode=mode,reference_amplitude=AMPLITUDE,labels=digest_json(labels),
               model=exam['rows'][0]['memory']['before'],occasions='first ordinary outbound tracking opportunity',
               scope='One feasible scalar secant from zero to .22 radians along elbow-and-pitch direction, no fresh '
                     'geometric goals or historic waveform playback. Signs and ratio come from lane-balanced ordinary '
                     'observed encoder medians, not TT228. Restore identical usual TT216 day-72 frozen motor bank and '
                     'exact outcome records. Score first incoming and the original powered answer, with an ordinary '
                     'native miss ending naturally. Development uses TT216 first-visit recordings and tests direct '
                     'within-offer effects, not independently held regular stroke learning. All selected routine '
                     'cases are retained as guard cases, even if this day-72 frozen bank has changed behavior.',
               promotion='At least two previously missed same-incoming lawful-and-powered-answered gains on separate '
                         'development releases, no scored or answered losses, all native legal receiver and CAD '
                         'checks, and material command/encoder change before far hit. Then run all six specified '
                         'held opening pairs, including both wing and one central routine guard. No resweep, no '
                         'online gain fitting based on unpaired games, and no full course without held replication.',
               zero_at_home_reason='The centered ready elbow is already at its actual minimum reference, so a mirrored '
                                   'negative step would be clipped. Treat zero-to-positive as one feasible secant.')
    if PLAN.exists() and _read(PLAN)!=res:
        raise ValueError('Do not change the trial after viewing native outcomes')
    if not PLAN.exists():
        _write(PLAN,res)
    return res


def normalize(a):
    return None if a is None else a.tolist()


def branch(arena,res,raw,guard,ready,case,direction,shot,bank,serial,labels,expect,amplitude):
    with patch.object(MP,'Fragments',lambda f,e:native.Carried(f,e,practice=[COURSE.PRACTICE],held=expect)):
        actor=learned.base.Player(MP.BANK,raw,coverage=native.season.fresh.shot.Coverage(
            _read(native.season.fresh.RISK)),variant='elastic',budget=28,prior_examples=labels)
    actor.priors.online.clear()
    actor.priors.online.extend(bank)
    actor.serial=serial
    beginning=actor.priors.digest()
    optic,exchange,hit=actor.step,arena.exchange,arena._racket_contact
    flow=Flow(direction,amplitude,ready)
    trace,contacts=[],[]

    def control(t,eye,x,q,ref,base):
        desired = optic(t,eye,x,q,ref,base)
        stamp = None if eye.latest is None else eye.latest.time
        leased = actor.best is not None and 0<=t-actor.tick<actor.lease
        ans = flow.step(t,x,stamp,q,ref,desired,leased)
        trace.append(dict(t=t,pv=normalize(x),stamp=stamp,q=q.tolist(),ref=ref.tolist(),
                          ordinary=desired.tolist(),leased=leased,
                          actor_rng=sha256(repr(actor.rng.bit_generator.state).encode()).hexdigest()))
        return ans

    def own_contact(side,location,incoming):
        if side==1:
            own=arena._racket_ids[1]
            blade=arena.data.geom_xpos[own]
            n=arena.data.geom_xmat[own].reshape(3,3)[:,2]
            loc=np.asarray(location); d=loc-blade
            cs=[c for c in arena.data.contact if c.efc_address>=0 and set(c.geom)=={own,arena._geom_ids['ball']}]
            if not cs:
                raise ValueError('Expected an actual native blade contact')
            c=min(cs,key=lambda f:np.linalg.norm(f.pos-loc))
            sign=float((c.frame[:3]*(1 if c.geom[0]==own else -1))@n)
            contacts.append(dict(t=float(arena.data.time),x=loc.tolist(),
                         in_plane_radius_m=float(np.linalg.norm(d-n*(d@n))),signed_alignment=sign,
                         encoder=arena.joints.tolist()))
        return hit(side,location,incoming)

    count=0
    launches=arena.launches
    def send(u,v):
        nonlocal count
        if not count:
            native.guarded(arena,guard)
        count+=1
        result=exchange(u,v)
        if arena.clearance_result()['penetration_samples']:
            raise ValueError('Native detailed CAD intrusion')
        return result

    try:
        with (patch.object(actor,'step',control),patch.object(arena,'exchange',send),
              patch.object(arena,'_racket_contact',own_contact)):
            row=MP.play(arena,*res,ready,case,shot,raw,actor,COURSE.OPTIC,'frozen',3)
        if beginning!=row['memory']['before'] or beginning!=row['memory']['after']:
            raise ValueError('Neither fixed late motor policy may make practice writes')
        clearance=arena.clearance_result()
        elapsed_steps=round(arena.data.time/arena.model.opt.timestep)
        if arena.launches!=launches+1 or clearance['samples']!=elapsed_steps:
            raise ValueError(f'The physical opening lacks a full one-launch CAD audit {arena.launches-launches}, '
                             f'{clearance["samples"]}/{elapsed_steps}')
        return dict(row=row,contacts=contacts,prep=flow.receipts,trace=trace,clearance=clearance,launches=1)
    finally:
        actor.close()


def comparison(stock,prep,shipped):
    a,b=stock['row'],prep['row']
    if a['placements']['requested'][:1]!=b['placements']['requested'][:1]:
        raise ValueError('Original first native reactive draw changed')
    event=next(iter(prep['prep']),None)
    first=next((i for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None)
    if first is not None:
        if event is None or first<event['tick']:
            raise ValueError('Controls changed before any causal authorization')
        if stock['trace'][:first+1]!=prep['trace'][:first+1]:
            raise ValueError('Public sensor, logical reference or stock RNG diverged before intervention')
    r=[next(iter(x['placements']['delivered']),None) for x in (a,b)]
    same=bool(all(r) and all(digest_json(r[0][k])==digest_json(r[1][k]) for k in ('far_contact','near_bounce')))
    paid=[bool(x and x.get('near_landed')) for x in r]
    answered=[p and len(y['placements']['delivered'])>1 for p,y in zip(paid,(a,b),strict=True)]
    early=[np.abs(np.array(x['q'])-np.asarray(y['q'])).max()
          for x,y in zip(stock['trace'],prep['trace']) if r[0] and x['t']*DT<=r[0]['far_contact']['time']]
    lead=None if not r[0] or first is None else (r[0]['far_contact']['time']-first*DT)*1000.
    stock_match=(a['actions']==shipped['actions'][:len(a['actions'])]
                 and digest_json(a['events'])==digest_json([v for v in shipped['events'] if v['step']<=len(a['actions'])]))
    result=dict(shared_first_offer=same,paid=paid,answered=answered,first_changed=first,
                first_lead_ms=lead,early_encoder_authority_rad=float(max(early,default=0)),
                contacts=[x['contacts'][:1] for x in (stock,prep)],
                departure=[next((e['velocity'] for e in v['events'] if e.get('collider')=='learner_racket'
                                 and e['kind']=='separation'),None) for v in (a,b)],
                native_controls=[len(v['actions']) for v in (a,b)],source_stock_match=stock_match)
    return result


def decide(rows):
    gains=[v['case']['id'] for v in rows if v['pair']['shared_first_offer'] and v['pair']['answered']==[False,True]
           and v['pair']['paid']==[False,True]]
    losses=[v['case']['id'] for v in rows if v['pair']['paid']==[True,False] or v['pair']['answered']==[True,False]]
    authority=sum(v['pair']['first_lead_ms'] is not None and v['pair']['first_lead_ms']>0.
                  and v['pair']['early_encoder_authority_rad']>.04 for v in rows)
    all_exact=all(v['pair']['shared_first_offer'] for v in rows)
    return dict(gains=gains,losses=losses,material_precontact_authority=authority,matched=all_exact,
                study_reproduced=len(set(gains))>=2 and not losses and authority>=2 and all_exact,
                paired_observed_legal_gain=sum(int(x['pair']['paid'][1])-int(x['pair']['paid'][0]) for x in rows))


def run(stage):
    p=_read(PLAN)
    if any(_hash(Path(f))!=key for f,key in p['sources'].items()):
        raise ValueError('Inputs or policy seal changed')
    target=HELD if stage=='held' else OUT
    if stage=='held' and (not _read(OUT)['complete'] or not _read(OUT)['gate']['study_reproduced']):
        raise ValueError('Held remains locked without repeatable measured clean development gains')
    old=_read(target) if target.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False,cpu_s=0.)
    if old['protocol']!=_hash(PLAN) or old['complete']:
        raise ValueError('No changed docket or duplicate physical testing')
    source=_read(EXAM if stage=='held' else SOURCE); baseline=_read(SOURCE)
    bank=load_rows(SOURCE)
    labels=(_read(learned.transfer.CACHE)+learned.base.examples(baseline['rows']))[-learned.base.CAPACITY:]
    if digest_json(labels)!=p['labels']:
        raise ValueError('Different normal historical outcome labels')
    with np.load(native.weights(SOURCE)) as v:serial=int(v['serial'])
    with np.load(MP.BANK) as z:raw=MP.DeepField(z,'local')
    began=process_time(); elapsed=old['cpu_s']
    excluded={v['id'] for v in p['held']+p['development']}
    with native.enabled(),MP.centered(p['ready']):
        a=MP.arena()
        res=MP.resources(a)
        cad=MP.arena(width=64,height=48,detail='cad')
        guard=native.GripClearance(cad.model,stock=True)
        try:
            for j,item in enumerate(p[stage]):
                if j<len(old['rows']):continue
                i=item['i']; c=source['cards'][i]; r=source['rows'][i]
                rec=dict(case=item)
                for k in (('stock','flow') if j%2==0 else ('flow','stock')):
                    rate=p['reference_amplitude'] if k=='flow' else 0.
                    rec[k]=branch(a,res,raw,guard,p['ready'],c,p['mode']['mode'],r['shot'],bank,serial,labels,excluded,rate)
                    if rec[k]['row']['memory']['before']!=p['model']:
                        raise ValueError('Wrong ordinary bank in an intervention arm')
                rec['pair']=comparison(rec['stock'],rec['flow'],r)
                if stage=='held' and not rec['pair']['source_stock_match']:
                    raise ValueError('Frozen held baseline differs from actual archival actor')
                old['rows'].append(rec)
                old['cpu_s']=elapsed+process_time()-began
                _write(target,old)
                print('TT232',stage,item['id'],rec['pair'],flush=True)
        finally:
            res[0].close();a.close();cad.close()
    old.update(complete=True,gate=decide(old['rows']))
    _write(target,old)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['audit','teacher','plan','development','held'])
    s=p.parse_args().stage
    if s=='audit':
        telemetry()
    elif s=='teacher':
        teacher_clock()
    elif s=='plan':
        plan()
    else:
        run(s)
