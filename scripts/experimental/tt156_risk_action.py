"""Use predicted precontact failure to grant an earned alternative real motor access."""

from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt135_paid_exploration as old
from . import tt141_optical_play as optical_test
from . import tt143_carry_the_teacher as comparison
from . import tt151_motor_consolidation as risk
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_curriculum import card, opening_candidates
from .tt37_opponent import draw
from .tt54_training_speedups import enabled

ROOT=Path('artifacts/tt156_risk_action')
PLAN=ROOT/'protocol.json'
OUT=ROOT/'live.json.gz'
START=comparison.ROOT/'teacher.json.gz'
MP, COURSE, SEASON=old.mpc,old.course,old.season
THRESHOLD=.75
TRIGGER_Y=-.88
MAX_DISTANCE=1.75
PHASE_WIDTH=.13
MIN_RATE_CHANGE=.11
LEASE=18
INITIAL=16
MIN_PROBES=8
MAX_GAMES=32
SEED=15649721


def file_weights(p):
    return p.with_suffix('').with_suffix('.npz')


def main_keys(d, key):
    return {r['id'] if 'id' in r else (r['card'] if 'card' in r else r['shot'])['id'] for r in d[key]}


def seal(feeds):
    if PLAN.exists():raise FileExistsError('TT156 docket already registered')
    p=_read(comparison.PLAN); school=_read(risk.school.OUT)
    if len(school['rows'])!=72 or len(_read(START)['rows'])!=48:
        raise ValueError('Missing complete earlier school or independent carry')
    exclusions=[(comparison.PLAN,k) for k in ('practice','assessment')]
    exclusions +=[(risk.school.OUT,'rows'),(SEASON.CARRY,'cards'),(MP.BANK.with_suffix('.json'),'practice'),
                 (COURSE.PRACTICE.with_suffix('.json'),'practice'),(SEASON.fresh.RISK,'rows'),
                 (old.PLAN,'items'),(optical_test.PLAN,'practice')]
    exclusions +=[(p,'cards') for p in (*old.SOURCES,comparison.OLD,comparison.ANCESTOR,comparison.TRAINED,risk.school.START)]
    exclusions +=[(risk.school.tt.PLAN,'cases')]
    used=set().union(*(main_keys(_read(p),k) for p,k in exclusions))
    # Include original measured release ancestors of the expanded school.
    used.update(_read(comparison.learner.trial.PLAN)['exclude'])
    pool=[s['id'] for s in opening_candidates(MP.measured_launches(feeds)) if s['id'] not in used]
    if len(pool)<MAX_GAMES:
        raise ValueError(f'Only {len(pool)} genuinely independent measured releases')
    rng=np.random.default_rng(SEED)
    deck=[dict(card(int(i),'full',j,int(rng.integers(1,2**30))),profile='reach',opening='random',
               reply_seed=int(rng.integers(1,2**30))) for j,i in enumerate(rng.permutation(pool)[:MAX_GAMES])]
    paths={feeds,START,file_weights(START),risk.FIT,MP.BANK,COURSE.PRACTICE,COURSE.OPTIC,Path(__file__),
           *[q for p in old.SOURCES for q in (p,file_weights(p))],*[p for p,k in exclusions],
           comparison.learner.trial.PLAN}
    _write(PLAN,dict(schema='tt156-high-risk-real-direct-action-1',cards=deck,excluded=sorted(used),
          sources={str(p):_hash(p) for p in sorted(paths)},freeze_risk_threshold=THRESHOLD,
          checkpoint=str(START),
          preplay_release_rule='No assayed releases are drawn until all actual TT111, TT124, TT143, TT151 and donor ancestors are excluded. The preliminary incomplete ancestor roster was discarded before any games or option outcomes.',
          scope='One continuously carried normal learner on unseen measured starts. One actual bounded alternative per point, following the first supported high-risk public receive, with ordinary memory credit. Compare every genuinely acted point to ordinary play from the exact treatment point-start motor bank, same launch, standard side limits and full reactive independent draws. The control runs ordinary live credit through the whole specified game, but only treatment carries forward.',
          policy='Use TT151 risk exactly at the first stock search note crossing y <= -0.88. With no true incoming, contact, opponent or candidate rollout feedback, compare physically earned TT135 book paths and their relative signed-motion variants. Require an actionable early rate difference. Select one with a fixed local exploratory score updated only on actual paid and failed probes.',
          gate=dict(initial_max_games=INITIAL,initial_goal_acted_points=MIN_PROBES,unlock_minimum_real_rescues=2,
                    unlock_minimum_opponent_answered_rescues=1,unlock_maximum_same_offer_losses=1),
          distance=MAX_DISTANCE,phase_width_m=PHASE_WIDTH,lease_ticks=LEASE,minimum_early_signed_change=MIN_RATE_CHANGE))
    print('sealed TT156 candidates',len(pool),'initial',[c['id'] for c in deck[:INITIAL]],flush=True)


def checked():
    d=_read(PLAN)
    if any(_hash(Path(p))!=h for p,h in d['sources'].items()):raise ValueError('Pinned TT156 evidence changed')
    return d


def executable(goals,ref,stride,lo,hi):
    r=np.asarray(ref).copy(); commands=[]
    for g in goals:
        u=np.clip((np.clip(g,lo,hi)-r)/stride,-.8,.8)
        commands.append(u); r=np.clip(r+stride*u,lo,hi)
    return np.asarray(commands)


class Provider(old.Portfolio):
    def alternatives(self,key,reference,stock,limits):
        stride,lo,hi=limits; n=5
        base=executable(MP.tail(stock,n),reference,stride,lo,hi)
        options={}
        for book,(states,paths) in zip(old.NAMES,self.options,strict=True):
            d=old.distances(states,key)
            d[np.abs((states[:,1]-key[1])*MP.OPEN_NORM[1])>PHASE_WIDTH]=np.inf
            for i in np.argsort(d,kind='stable')[:5]:
                if d[i]>MAX_DISTANCE:break
                origin=states[i,6:11]*MP.OPEN_NORM[6:11]+states[i,11:16]*MP.OPEN_NORM[11:16]
                offset=np.clip(reference[:5]-origin,-.35,.35)
                for transfer in ('absolute','relative'):
                    name=f'{book}:{transfer}'
                    if name in options:continue
                    goal=paths[i].copy()
                    # Both shapes were genuinely issued on the donor. The
                    # relative variant matches the first ten signed velocities
                    # instead of returning immediately to the donor's posture.
                    ramp=(np.maximum(0.,1.-np.arange(len(goal))/7.) if transfer=='absolute' else
                          np.clip((len(goal)-np.arange(len(goal))-1)/10.,0.,1.))
                    goal[:,:5]+=ramp[:,None]*offset; goal[:,5]=reference[5]
                    actual=executable(goal[:n],reference,stride,lo,hi)
                    delta=float(np.max(np.linalg.norm(actual-base,axis=1)))
                    # The tape has to create actuator variation at the start,
                    # not only after the typical true contact clock.
                    if delta>=MIN_RATE_CHANGE and np.max(np.abs(actual[0]-base[0]))>=.02:
                        options[name]=dict(distance=float(d[i]),goals=goal,early_rate_difference=delta,
                                           issued_preview=actual.tolist())
                if all(f'{book}:{k}' in options for k in ('absolute','relative')):break
        return options


class Policy:
    def __init__(self,experience=()):
        self.experience=list(experience)

    def choose(self,key,options):
        rank={}
        keys=[] if not self.experience else [j['key'] for j in self.experience]
        distances=[] if not len(keys) else old.distances(keys,key)
        for name,d in options.items():
            local=[(float(x),1 if r['paid'] else 0) for r,x in zip(self.experience,distances,strict=True)
                   if r['option']==name and x<2.2]
            kernel=np.exp(-.5*(np.array([x[0] for x in local])/.78)**2)
            credit=float(kernel@np.array([r[1] for r in local]))
            evidence=float(kernel.sum())
            hits=sum(r['option']==name for r in self.experience)
            prior=.18+.11*np.exp(-d['distance'])
            score=(1.8*prior+credit)/(1.8+evidence)+.22/np.sqrt(1.+evidence+.16*hits)-.075*d['distance']
            rank[name]=dict(value=float(score),local_evidence=evidence,support=d['distance'],previous_trials=hits,
                            early_rate_difference=d['early_rate_difference'])
        chosen=max(rank,key=lambda v:(rank[v]['value'],v)) if rank else None
        return chosen,rank


class Learner(SEASON.Player):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        with np.load(risk.FIT) as f:self.predict_miss=risk.Risks(f['states'],f['missed'])
        stock=self.priors.keep
        def pay(*p,**kw):
            if self.probe is not None and self.probe['paid'] is None:
                self.probe['paid']=True
                self.lease_path=None
            self.cue_sent=False
            self.start_notes=len(self.notes)
            return stock(*p,**kw)
        self.priors.keep=pay

    def begin(self):
        super().begin()
        self.probe=None; self.lease_path=None; self.cue_sent=False; self.start_notes=0; self.cues=[]

    def missed(self,tape):
        if self.probe is not None and self.probe['paid'] is None:
            self.probe['paid']=False
            self.lease_path=None

    def step(self,tick,eye,x,q,reference,base):
        stock=super().step(tick,eye,x,q,reference,base)
        notes=self.notes[self.start_notes:]
        if (not self.cue_sent and self.probe is None and notes and notes[-1]['tick']==tick
                and notes[-1]['p'][1]<=TRIGGER_Y and x is not None and x[4]<-.9):
            self.cue_sent=True
            risk_key=risk.observation(notes)
            probability=self.predict_miss.probability(risk_key)
            cue=dict(tick=tick,pv=np.asarray(x).tolist(),risk=float(probability),key=risk_key.tolist(),
                     robust=notes[-1].get('robust',0),legal_trials=notes[-1]['legal_trials'])
            self.cues.append(cue)
            if probability>=THRESHOLD:
                phase=tick-self.tick
                head=np.array([stock]) if self.best is None or not 0<=phase<self.lease else self.best[phase:]
                key=MP.query(x,q,reference)
                options=self.options.alternatives(key,reference,head,self.limits)
                act,ranking=self.values.choose(key,options)
                cue.update(chosen=act,support=ranking)
                if act is not None:
                    self.lease_path=options[act]['goals']
                    self.probe=dict(tick=tick,key=key.tolist(),option=act,risk=float(probability),paid=None,issued=[],
                                    goals=self.lease_path.tolist(),predicted_signed_prefix=options[act]['issued_preview'])
        if self.lease_path is None or self.probe is None:return stock
        age=tick-self.probe['tick']
        if age>=LEASE or (x is not None and x[4]>.9):
            self.lease_path=None;return stock
        out=self.lease_path[min(age,len(self.lease_path)-1)]
        a,b=(executable([g],reference,*self.limits)[0] for g in (out,stock))
        if not np.array_equal(a,b):
            self.probe['issued'].append(dict(tick=tick,rate=a.tolist(),ordinary_at_same_tick=b.tolist()))
        return out


def restore(agent,file,digest,serial,bank):
    COURSE.resume(agent,file,dict(rows=[None]*(serial-1)+[dict(memory=dict(after=bank))],checkpoint_sha256=digest))
    # Carried priors memoize their online trees by game. Make a restored
    # matched control view rebuild even when returning to an older boundary.
    if hasattr(agent.priors,'view'):
        agent.priors.view=False


def stamp(agent,file):
    return dict(file=str(file),sha256=COURSE.save(agent,file),serial=agent.serial,bank=agent.priors.digest())


def install(agent,saved):
    restore(agent,Path(saved['file']),saved['sha256'],saved['serial'],saved['bank'])


def baseline():
    with np.load(file_weights(START)) as f:serial=int(f['serial'])
    d=_read(START)
    return dict(file=str(file_weights(START)),sha256=d['checkpoint_sha256'],serial=serial,bank=d['rows'][-1]['memory']['after'])


def proof(row,card):
    if digest_json(audit(row['events'],opening_side=1))!=digest_json(row['score']):
        raise ValueError('Independently regraded physical score differs')
    if any(x['draw']!='random' or x['target']!=list(draw(card,i,'random',None)[0])
           for i,x in enumerate(row['placements']['requested'])):
        raise ValueError('Physical active course changed the opposite-paddle random law')


def compare(a,b):
    if a['memory']['before']!=b['memory']['before']:
        raise ValueError('Different ordinary point-start banks')
    fork=next((j for j,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None)
    if fork is None:
        if a['actions']!=b['actions'] or digest_json(a['events'])!=digest_json(b['events']):
            raise ValueError('Identical action prefixes must have the same official events')
        return dict(fork=None,exact_event_prefix=True,matched=False,rescue=False,loss=False)
    t=fork*MP.DT
    prefix=[digest_json([e for e in r['events'] if e['time']<=t+1.e-8]) for r in (a,b)]
    if prefix[0]!=prefix[1]:raise ValueError('The physical paths differed before a candidate command')
    def window(r):
        return [z for z in r['placements']['delivered'] if z['far_contact']['time']<=t+1.e-8]
    legs=[window(r) for r in (a,b)]
    if not all(legs):return dict(fork=fork,exact_event_prefix=True,matched=False,rescue=False,loss=False)
    x,y=[u[-1] for u in legs]
    matched=bool(x['near_bounce'] is not None and all(x[k]==y[k] for k in ('leg','near_bounce','far_contact','target')))
    precontact=all(o['near_contact'] is None or o['near_contact']['time']>t for o in (x,y))
    genuine=matched and precontact
    a_paid=bool(x['near_landed']); b_paid=bool(y['near_landed']); k=x['leg']
    after=a['placements']['delivered'][k+1:k+2]
    answer=bool(after and after[0]['near_bounce'] is not None)
    return dict(fork=fork,exact_event_prefix=True,matched=matched,precontact=precontact,leg=k,
                active_paid=a_paid,stock_paid=b_paid,actual_next_opponent_answer=answer,
                rescue=bool(genuine and a_paid and not b_paid),loss=bool(genuine and b_paid and not a_paid))


class Session:
    def __init__(self,p,artifact):
        self.ready=np.array(_read(MP.BANK.with_suffix('.json'))['ready'])
        with np.load(MP.BANK) as f:self.raw=MP.DeepField(f,'local')
        self.a=MP.arena();self.cam,self.rig,*self.limits=MP.resources(self.a)
        actors={c['id'] for c in p['cards']}
        other_excluded={i['id'] for i in _read(old.PLAN)['items']}
        rank=SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK))
        kws=dict(variant='elastic',budget=28,coverage=rank)
        with patch.object(MP,'Fragments',lambda f,e:COURSE.Carried(f,e,practice=[COURSE.PRACTICE],held=actors)):
            self.learner=Learner(MP.BANK,self.raw,**kws)
            self.stock=SEASON.Player(MP.BANK,self.raw,**kws)
        saved=artifact['rows'][-1]['end'] if artifact['rows'] else baseline()
        install(self.learner,saved)
        self.learner.limits=self.limits
        self.learner.options=Provider(self.learner,actors|other_excluded)
        self.learner.values=Policy(artifact['experience'])

    def play(self,actor,c,shot):
        r=MP.play(self.a,self.cam,self.rig,*self.limits,self.ready,c,shot,self.raw,
                  actor,COURSE.OPTIC,'live',240,20)
        proof(r,c)
        return r

    def close(self):
        self.stock.close();self.learner.close()
        if self.cam.renderer._gl_context is not None:self.cam.renderer._gl_context.make_current()
        self.cam.close();self.a.close()


def progress(o):
    rows=o['rows']; acted=[r for r in rows if r['probe'] is not None and r['probe']['issued']]
    changed=[r for r in acted if r['match']['fork'] is not None]
    proved=sum(r['match']['rescue'] for r in changed)
    extended=sum(r['match']['rescue'] and r['match']['actual_next_opponent_answer'] for r in changed)
    loss=sum(r['match']['loss'] for r in changed)
    ordinary_total=sum(r['control']['score']['learner'] if r['control'] is not None else r['active']['score']['learner'] for r in rows)
    alt_total=sum(r['active']['score']['learner'] for r in rows)
    return dict(games=len(rows),cues=sum(len(r['cues']) for r in rows),
                high_risk_cues=sum(c['risk']>=THRESHOLD for r in rows for c in r['cues']),
                actually_acted=len(acted),exact_first_fork=len(changed),matched_rescues=proved,
                matched_rescues_opponent_answered=extended,matched_losses=loss,
                total_alternative=alt_total,total_ordinary=ordinary_total,
                advance=(proved>=2 and extended>=1 and loss<=1 and alt_total>ordinary_total))


def run(feeds, *, advance=False, max_points=None):
    p=checked(); cases=p['cards']; r0=baseline(); tic=process_time()
    o=_read(OUT) if OUT.exists() else dict(plan=_hash(PLAN),rows=[],experience=[],complete_initial=False,complete=False)
    if o['plan']!=_hash(PLAN) or [r['id'] for r in o['rows']] != [c['id'] for c in cases[:len(o['rows'])]]:
        raise ValueError('Cannot resume a different physical docket')
    if advance and (not o['complete_initial'] or not o['initial_progress']['advance']):
        raise ValueError('Initial actual powered rescue gate did not advance')
    if o['complete'] or o['complete_initial'] and not advance:return
    high=MAX_GAMES if advance else INITIAL
    if max_points is not None:high=min(high,len(o['rows'])+max_points)
    shots=MP.measured_launches(feeds); prior=r0 if not o['rows'] else o['rows'][-1]['end']
    store=ROOT/'checkpoints';store.mkdir(exist_ok=True)
    ready=_read(MP.BANK.with_suffix('.json'))['ready']
    with enabled(),MP.centered(ready):
        venue=Session(p,o)
        try:
            for i in range(len(o['rows']),high):
                c=cases[i]; before=venue.learner.priors.digest(); t=process_time()
                if before!=prior['bank'] or venue.learner.serial!=prior['serial']:
                    raise ValueError('Actual learner did not retain the continuous prior point bank')
                a=venue.play(venue.learner,c,shots[c['id']]); action=venue.learner.probe
                cues=venue.learner.cues; acted=bool(action is not None and action['issued'])
                end=stamp(venue.learner,store/f'end-{i:02d}.npz')
                b=None; matched=None
                if acted or i<2:
                    install(venue.stock,prior)
                    b=venue.play(venue.stock,c,shots[c['id']])
                    matched=compare(a,b)
                    if acted:
                        if matched['fork'] is None or matched['fork']!=action['issued'][0]['tick']:
                            raise ValueError('Recorded precontact motor admission differs from actual first control')
                        if any(z['rate']!=a['actions'][z['tick']] for z in action['issued']):
                            raise ValueError('Alternative action preview not physically issued')
                        if matched.get('matched') and action['paid'] is not None and matched['active_paid']!=action['paid']:
                            raise ValueError('Online real credit did not label the corresponding exact offer')
                    elif matched['fork'] is not None:
                        raise ValueError('Risk reading changed control without a certified action')
                if acted and action['paid'] is not None:
                    rec=dict(key=action['key'],option=action['option'],paid=action['paid'])
                    venue.learner.values.experience.append(rec);o['experience'].append(rec)
                o['rows'].append(dict(id=c['id'],start=prior,end=end,active=a,control=b,cues=cues,probe=action,match=matched,
                    unmatched_control_note=None if b is not None else 'No action substituted. Ordinary observation/checkpoint unchanged by construction and validated on any available early no-action parity point. Does not count as an independently replayed comparison.',
                    run_cpu_s=process_time()-t))
                prior=end; s=progress(o)
                o['progress']=s; o['cpu_s']=o.get('cpu_s',0.)+process_time()-t
                if not advance and (i+1>=INITIAL or s['actually_acted']>=MIN_PROBES):
                    o['complete_initial']=True;o['initial_progress']=s
                o['complete']=i+1>=MAX_GAMES
                _write(OUT,o)
                print('TT156',i+1,c['id'],a['score']['learner'],None if b is None else b['score']['learner'],
                      None if action is None else (action['option'],round(action['risk'],2),len(action['issued']),action['paid']),s,flush=True)
                if not advance and o['complete_initial']:break
        finally:venue.close()


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('plan','run','advance'))
    parser.add_argument('--feeds',type=Path,default=Path('/tmp/tt25-rallies.json'))
    parser.add_argument('--limit',type=int)
    a=parser.parse_args()
    if a.mode=='plan':seal(a.feeds)
    else:run(a.feeds,advance=a.mode=='advance',max_points=a.limit)
