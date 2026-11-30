"""Test the earned early public preparation on unfiltered complete regulation points."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch

import numpy as np

from . import tt228_public_registration as lesson
from . import tt200_new_recorded_flights as wider
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt31_curriculum import card,opening_candidates
from .tt32_opponent import stereo
from .tt37_joint_report import replay_case
from .tt42_feedback_verification import verify_row
from .tt111_course_report import summarize
from .tt165_rally_age import offers

STATION=lesson.STATION
MP=lesson.t.MP
ROOT=Path('artifacts/tt235_public_early_rallies')
P,O,S,V=(ROOT/k for k in ('protocol.json','full-games.json.gz','summary.json','native-witnesses.json'))
ANCESTRY=(STATION.START,STATION.stock.PLAN,STATION.stock.confirmation.PLAN,wider.PLAN,
          lesson.PLAN,lesson.t.PLAN,Path('artifacts/tt216_long_online_course/protocol.json'),
          Path('artifacts/tt230_sustained_short_origin/protocol.json'),MP.BANK.with_suffix('.json'),
          STATION.COURSE.PRACTICE.with_suffix('.json'))
SEED=235301126
N=12
FULL_CAP=240
PREPARE_BODY=.30
PREPARE_REF=.32
MAX_AGE=66


def recorded(d):
    if isinstance(d,list):
        for x in d:yield from recorded(x)
    elif isinstance(d,dict):
        if 'id' in d and 'seed' in d and d.get('mode') is not None:
            yield d
        else:
            for k in ('cards','practice','assessment','held','held_openings','held_replies','cases','roster','branches','card'):
                if k in d:yield from recorded(d[k])


def seal(feeds):
    pinned=tuple(x for x in ANCESTRY if x.is_file()); seen=set(); used=set()
    allshots=MP.measured_launches(feeds)
    for f in pinned:
        d=_read(f)
        for c in recorded(d):
            seen.add(int(c['id']));used.add(c['seed']);used.add(c.get('reply_seed'))
    # Reuse the original *untrained* TT180 held release recordings as ordinary
    # starts, not their old target streams or scores. Their disjoint acquisition
    # ancestry was established at TT180. The original course consumed almost
    # the whole canonical regular source frame pool across other schedules.
    usual={s['id'] for s in opening_candidates(allshots)}
    prior=_read(STATION.stock.confirmation.PLAN)['assessment']
    known={c['id'] for c in recorded(_read(STATION.START))} | {c['id'] for x in (lesson.PLAN,lesson.t.PLAN) for c in recorded(_read(x))}
    bank_schools=(MP.BANK.with_suffix('.json'),STATION.COURSE.PRACTICE.with_suffix('.json'))
    for h in bank_schools:known.update(c['id'] for c in recorded(_read(h)))
    vec=lambda s:tuple(v for k,v in sorted(s.items()) if k!='id')
    prev={vec(allshots[k]) for k in known if k in allshots}
    candidates=[]
    for k in sorted({v['id'] for v in prior}&usual-known):
        f=vec(allshots[k]);
        if f not in prev:
            candidates.append(k);prev.add(f)
    if len(candidates)<N:raise ValueError('Need assigned independent full-range measured releases')
    rng=np.random.default_rng(SEED)
    def unspent():
        j=int(rng.integers(1,2**30))
        while j in used:j=int(rng.integers(1,2**30))
        used.add(j);return j
    fixed=[dict(card(int(k),'full',i,unspent()),opening='random',profile='reach',reply_seed=unspent())
           for i,k in enumerate(rng.permutation(candidates)[:N])]
    p=dict(cards=fixed,shots=[allshots[c['id']] for c in fixed],seed=SEED,excluded=sorted(known),eligible_measurements=len(candidates),
      inputs={str(f):_hash(f) for f in (*pinned,feeds,lesson.MODEL,lesson.OUT,STATION.START_BANK,STATION.PLAN,STATION.COURSE.OPTIC,
                                       Path(__file__).resolve().relative_to(Path.cwd()))},cap=FULL_CAP,bank=str(STATION.START),
      max_ready_distance_rad=dict(encoder=PREPARE_BODY,servo_reference=PREPARE_REF),max_program_age_controls=MAX_AGE,
      question='Does the physically earned TT228 early preparation and visual registration improve uninterrupted original games? Both policies use the same attained TT180 frozen bank, serial and all original stock learning inputs. Ordinary is the unwrapped original full player. Intervention computes its normal action unchanged, then may borrow the single earned preparation only on an observed outward feed through y=+.64 and a near-neutral measured starting state. This causal rule applies continuously to opening and later exchanges. No true ball, rollout IDs, expected location, native reward or future opponent choice is read to deploy. An unrelated or incoherent first incoming forecast returns control to ordinary. At a visible trailing reversal or fixed time limit the ordinary controller automatically resumes. No radius gate on actual legal paid shots, and no selective exclusion of zeroes or altered endpoint. Every first and following real opponent draw follows the standard full-range TT37 law.',
      comparison='Do all twelve sealed fresh streams with new opening and response RNG draws regardless of scores. Choose consecutive starts from one outcome-blind permutation of TT180 held ordinary measurements, already independent of this learned bank, excluding all TT228 teacher and diagnostic releases and exact measured frames. The initial recorded feeds previously occurred in frozen tests, but neither new independent target stream was used. One process, ≥5 niceness. Continue neither arm after the 12 until reporting regular controls, early vs late, exact matched incoming rescues/losses, mean/median/5/15, CPU, safety and action-only CAD. If an advance occurs later it is a different protocol. Pick the stronger longest point in each condition and all matched outcome flips for exact full action CAD. Frozen endpoints isolate the motor capability; this design alone does not identify retention or training.',
      note='One trial may change the opponent’s response by changing actual own strokes. Shared-incoming and later overall gains are never collapsed into the same metric.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if P.exists() and _read(P)!=p:raise ValueError('Changed sealed ordinary evaluation')
    _write(P,p);print('TT235 fixed untouched roster',[(a['id'],a['seed'],a['reply_seed']) for a in fixed],flush=True)


class Tap:
    """The ordinary actor and the new readout share the same stock RGB frame."""
    def __init__(self,cam,rig):self.cam=cam;self.rig=rig;self.value=None;self.cpu=0.;self.samples=0;self.valid=0

    def capture(self):
        frames=self.cam.capture(); t=process_time();self.value=stereo(frames,self.rig.fixed)
        self.cpu+=process_time()-t;self.samples+=1;self.valid+=self.value is not None
        return frames


def eligible(q,reference,ready):
    return (np.max(abs(np.asarray(q)[:5]-ready[:5]))<=PREPARE_BODY
            and np.max(abs(np.asarray(reference)[:5]-ready[:5]))<=PREPARE_REF)


class RegisteredRally:
    def __init__(self,box,book):
        a,cam,rig,lim,ready,raw,actor,_=box
        self.tap=Tap(cam,rig);self.frame=lesson.FullPose(a);self.stride,self.lo,self.hi=lim
        self.model=actor.step;self.d=book;self.expected=np.asarray(book['ledger']['ready']);self.cues=None;self.prep=None
        self.prev=None;self.bind=None;self.future=None;self.sequence=[];self.cpu=0.;self.goals=0

    def sensed(self,tick,p,view):
        good=p is not None and np.isfinite(p).all() and -1.96<p[1]<1.98 and .52<p[2]<1.68
        if good and self.prev is not None:
            j,old=self.prev;dx=p[1]-old[1]; s=dx/(max(1,tick-j)*MP.DT)
            if old[1]<lesson.FEED<=p[1] and s>1. and tick-j<=6 and (not self.future or tick-self.future['at']>26):
                if self.bind and 'retired' not in self.bind:
                    self.bind['retired']='next visible outward feed'
                self.cues=lesson.Cues();self.cues.see(j,old,None);self.prep=None
                ph=float(j+(tick-j)*(lesson.FEED-old[1])/dx)
                self.future=dict(at=tick,phase=ph,xyz=p.tolist());self.bind=dict(feed=self.future,issued_controls=0)
                self.sequence.append(self.bind)
        if self.cues is not None:
            self.cues.see(tick,p if good else None,view)
            self.bind['far_visible']=self.cues.early; self.bind['registered_forecast']=self.cues.forecast
            if self.cues.turn and 'retired' not in self.bind:
                self.bind['retired']='visible near reversal';self.bind['retired_tick']=tick
        if good:self.prev=(tick,p.copy())

    def __call__(self,tick,eye,x,q,ref,base):
        # Keep ordinary calculations/caches and exact non-engagement outputs.
        standard=self.model(tick,eye,x,q,ref,base)
        start=process_time();goal=self.choose(tick,eye,q,ref,standard);self.cpu+=process_time()-start
        return goal


    def choose(self,tick,eye,q,ref,standard):
        if tick%2==0:self.sensed(tick,self.tap.value,eye.latest)
        if self.bind is None or 'retired' in self.bind:return standard
        target=max(self.future['at'],int(round(self.future['phase']+self.d['ledger']['startup_delay_ticks'])))
        if tick<target:return standard
        if self.prep is None:
            self.bind.update(start_tick=tick,ready_q=q.tolist(),ready_ref=ref.tolist(),eligible=bool(eligible(q,ref,self.expected)))
            if not self.bind['eligible']:
                self.bind['retired']='body not ready';return standard
            self.prep=lesson.Borrow('public-warp',self.d,self.lo,self.hi,self.stride,self.frame)
        if tick>target+MAX_AGE:
            self.bind.update(retired='program age bound',retired_tick=tick);return standard
        stock=np.clip((np.clip(standard,self.lo,self.hi)-ref)/self.stride,-.8,.8)
        u=self.prep.command(tick,q,ref,self.cues,stock)
        self.bind['chose']=self.prep.registration
        if self.prep.registration and not self.prep.registration['accepted']:
            self.bind.update(retired='unsupported public incoming',retired_tick=tick);return standard
        if u is stock:return standard
        self.bind['issued_controls']+=1;self.goals+=1
        if self.bind['issued_controls']==1:self.bind['first_program_tick']=tick
        return np.clip(ref+self.stride*u,self.lo,self.hi)


def setup():
    data=_read(P)
    if any(_hash(Path(k))!=v for k,v in data['inputs'].items()):raise ValueError('Changed course input or source')
    d=_read(lesson.MODEL)
    if not d['qualifies']:raise ValueError('Missing actual earned observed movement')
    d['u']=np.array(d['u']);d['next_ref']=np.array(d['next_ref'])
    return data,d


def full_point(box,c,s,learn,i,treatment):
    a,cam,rig,lim,ready,raw,actor,serial=box
    actor.serial=serial+i+1; start=perf_counter()
    def play(view):return MP.play(a,view,rig,*lim,ready,c,s,raw,actor,STATION.COURSE.OPTIC,'frozen',FULL_CAP,0)
    if not treatment:
        r=play(cam)
    else:
        helper=RegisteredRally(box,learn)
        with patch.object(actor,'step',helper):r=play(helper.tap)
        r['public_preparations']=helper.sequence;r['selection_cost']=dict(camera_tap_cpu_s=helper.tap.cpu,
               actor_gate_cpu_s=helper.cpu,samples=helper.tap.samples,sights=helper.tap.valid,borrowed_ticks=helper.goals)
    r['elapsed_wall_s']=perf_counter()-start; verify_row(c,r)
    if r['memory']['before']!=r['memory']['after'] or (r['events'][-1]['kind'] not in ('point','timeout','let') and r['score']['returns']<FULL_CAP):
        raise ValueError('A registered test did not remain complete and frozen')
    return r


def run():
    STATION.nice_required(); p,learn=setup(); d=_read(O) if O.exists() else dict(protocol=_hash(P),pairs=[])
    if d['protocol']!=_hash(P):raise ValueError('Changed comparative condition')
    with STATION.actor_resources(_read(STATION.PLAN),'center') as box:
        for i in range(len(d['pairs']),len(p['cards'])):
            c,s=p['cards'][i],p['shots'][i]
            arms={}
            for mode in (('ordinary','public') if i%2==0 else ('public','ordinary')):
                arms[mode]=full_point(box,c,s,learn,i,mode=='public')
            base,trial=(arms[k] for k in ('ordinary','public'))
            if base['memory']['before']!=trial['memory']['before']:raise ValueError('Wrong same attained starting bank')
            d['pairs'].append(dict(card=c,arms=arms));_write(O,d)
            print('TT235 paid complete',i+1,c['id'],base['score']['learner'],trial['score']['learner'],
                  [(r.get('eligible'),r['issued_controls'],r.get('retired')) for r in trial['public_preparations']],flush=True)
    d['complete']=len(d['pairs'])==len(p['cards']);_write(O,d);report()


def divided(row):
    tags=Counter()
    for i,kind,paid in offers(row):
        age='opening' if not i else 'later'
        tags[f'{age}/{kind}/offered']+=1
        tags[f'{age}/{kind}/paid']+=paid
    return tags


def changes(pairs):
    vals=[]; shares=Counter()
    for game in pairs:
        a,b=(game['arms'][v] for v in ('ordinary','public')); c=game['card']; row=[]
        for u,v in zip(a['placements']['delivered'],b['placements']['delivered']):
            if not u['near_bounce'] or not v['near_bounce'] or lesson.fp(u)!=lesson.fp(v):continue
            key=f'{int(bool(u["near_landed"]))}_to_{int(bool(v["near_landed"]))}'
            j=u['leg']; actual_far_answer=v['near_landed'] and j+1<len(b['placements']['delivered']) and bool(b['placements']['delivered'][j+1]['near_bounce'])
            shares[f'{"opening" if not j else "later"}/{key}']+=1
            if u['near_landed']!=v['near_landed']:
                row.append(dict(leg=j,from_to=key,incoming=lesson.fp(u),far_answer=bool(actual_far_answer),
                       original=lesson.flight(u['receive_line']).tolist() if u['receive_line'] else None))
        if row:vals.append(dict(id=c['id'],matched_flips=row))
    return dict(shared=dict(shares),flips=vals)


def report():
    p,_=setup(); d=_read(O); x=d['pairs']; cards=[r['card'] for r in x]
    if cards!=p['cards'][:len(x)]:raise ValueError('Selected complete games missing')
    modes={k:[r['arms'][k] for r in x] for k in ('ordinary','public')}
    ms={k:dict(summary=summarize(cards,v), stages=dict(sum((divided(r) for r in v),Counter())),
               cpu_s=sum(r['runtime_cpu_s'] for r in v),wall_s=sum(r['elapsed_wall_s'] for r in v),controls=sum(len(r['actions']) for r in v)) for k,v in modes.items()}
    prep=Counter(); stage=Counter(); total=[]; earlier=[]
    for r in modes['public']:
        pace=r['public_preparations']; cs=r['selection_cost']; total.append(cs)
        es=[q for q in r['placements']['delivered'] if q['near_bounce']]
        for u in pace:
            prep[u.get('retired','terminal_with_program')]+=1
            i=u['feed']['at']; j=next((v['leg'] for v in es if i-1<=v['far_contact']['step']<=i+54),None)
            name='unmatched' if j is None else 'opening' if not j else 'later'
            stage[f'{name}/observed_feed']+=1;stage[f'{name}/issued']+=u['issued_controls']>0
            stage[f'{name}/accepted']+=bool(u.get('chose') and u['chose']['accepted'])
            if u.get('first_program_tick') is not None and u.get('far_visible'):
                earlier.append(u['far_visible']['at']-u['first_program_tick'])
    delta=[b['score']['learner']-a['score']['learner'] for a,b in zip(modes['ordinary'],modes['public'],strict=True)]
    _write(S,dict(assignment=_hash(P),tape=_hash(O),complete=bool(d.get('complete')),groups=ms,paid_delta=delta,
       blind_native_opponent=True,matched=changes(x),controller=dict(released=dict(prep),actual_setup=dict(stage),
           timing_first_move_pre_far_direction_ticks=earlier,processing=dict(sum((Counter(c) for c in total),Counter()))),
       new_full_games=2*len(x),assessment_frozen=True))


def verify():
    p,_=setup();d=_read(O);s=_read(S)
    if not d['complete'] or not s['complete']:raise ValueError('Full course not complete')
    reversed_sets={x['id'] for x in s['matched']['flips']}; evidence=[]
    for mode in ('ordinary','public'):
        m=max(d['pairs'],key=lambda x:x['arms'][mode]['score']['learner']); selected=set(reversed_sets)|{m['card']['id']}
        selected.update(x['card']['id'] for x in d['pairs'] if x['arms'][mode]['score']['learner']>=68)
        with STATION.station(_read(STATION.PLAN),'center',cameras=False):
            for q in d['pairs']:
                c=q['card'];r=q['arms'][mode]
                if c['id'] not in selected:continue
                x=replay_case(_read(STATION.PLAN)['ready']['center'],'random',c,r)
                if x['event_sha256']!=digest_json(r['events']):raise ValueError('Changed one full native witness')
                evidence.append(dict(id=c['id'],mode=mode,proof=x))
    _write(V,dict(assignment=_hash(P),tape=_hash(O),native=evidence))
    print('TT235 exact full native replays',len(evidence),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','run','report','verify'))
    a.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'));p=a.parse_args()
    seal(p.feeds) if p.stage=='seal' else globals()[p.stage]()
