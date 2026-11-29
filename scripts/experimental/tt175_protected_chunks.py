"""Compare continuous archived-motion proposals in the original physical planner's fallback slots."""

from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt173_motion_chunks as motion
from . import tt162_causal_gap as acquisition
from .tt162_gap_policy import historical_bank
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt37_opponent import draw
from .tt54_training_speedups import enabled

ROOT = Path('artifacts/tt175_protected_chunks')
PLAN, PREFLIGHT, RESULT = (ROOT / p for p in ('protocol.json', 'preflight.json', 'physical.json.gz'))
MP, SEASON, COURSE = acquisition.MP, acquisition.SEASON, acquisition.COURSE
ARMS = ('stock', 'blind', 'nearest')
# All ordinary TT111 release-held misses found by the stated optical slice,
# followed by two separate routine controls. First stage samples both signs.
CASES = ((32, 4), (100, 5), (13, 0), (53, 3), (160, 6), (188, 0), (10, 0), (17, 0))
SLOTS = 3
DISTINCT = .018


def circle(deep):
    return .095 <= abs(deep[0]) <= .40 and .94 <= deep[1] <= 1.13


def library():
    with np.load(motion.BANK) as f:
        use = ~np.isin(f['id'], f['held_ids'])
        return motion.Library(f['X'][use], f['Y'][use], f['paid'][use]), set(f['held_ids'].tolist())


def program(chunk, h, reference, lower, upper):
    y = motion.execution(chunk, h) + reference[:5]
    y = np.c_[np.clip(y, lower[:5], upper[:5]), np.full(h, reference[5])]
    return MP.tail(y, MP.HORIZON)


def attained_targets(goals, reference, limits):
    stride, low, high = limits
    q = reference.copy(); path = []
    for g in goals:
        q = np.clip(q + stride * acquisition.command(g, q, stride, low, high), low, high)
        path.append(q.copy())
    return np.asarray(path)


def distinct(proposed, stocks, reference, limits, h):
    a = attained_targets(proposed, reference, limits)[:h, :5]
    x = np.asarray([attained_targets(old, reference, limits)[:h, :5] for old in stocks])
    return float(np.min(np.sqrt(np.mean((a - x) ** 2, axis=(1, 2)))))


def archive_window(row, offer, ready):
    start = offer['far_contact']['time'] / motion.DT
    stop = offer['near_contact']['time'] / motion.DT if offer['near_contact'] else len(row['actions'])
    history = []
    actions = np.asarray(row['actions'])
    for note in row['searches']:
        t = note['tick']
        if not start < t < stop:
            continue
        history.append((t, note['p'], note['bounced']))
        q = np.asarray(ready) + np.r_[motion.STRIDE * actions[:t, :5].sum(axis=0), 0.]
        fit = motion.context(history, q, actions[max(0, t - 5):t], ready)
        if fit is not None and circle(fit[-1]):
            return note, q, fit
    raise ValueError('Registered held ball lacks its archived optical decision')


def register():
    if PLAN.exists():
        raise FileExistsError('Already registered')
    d = _read(acquisition.SOURCE); _, held = library(); cases = []
    for i,leg in CASES:
        c, r = d['cards'][i], d['rows'][i]
        o = r['placements']['delivered'][leg]
        n, _, ctx = archive_window(r, o, d['ready'])
        if c['id'] not in held or not o['near_bounce']:
            raise ValueError('Not an actually delivered training-disjoint release')
        cases.append(dict(index=i, id=c['id'], leg=leg, archived_tick=n['tick'],
                          deep=ctx[-1].tolist(), historical_touched=bool(o['near_contact']),
                          history_paid=bool(o['near_landed']), archived_nominal_legal=n['legal_trials'],
                          archived_close=n['contact_trials'], initial_memory=r['memory']['before']))
    paths = (acquisition.SOURCE, motion.BANK, motion.PLAN, Path(__file__), MP.BANK, COURSE.OPTIC, SEASON.fresh.RISK)
    _write(PLAN, dict(schema='tt175-protected-continuous-chunk-1', pins={str(v):_hash(v) for v in paths},
          cases=cases, stage_sizes=[3,8], arms=ARMS, slots=SLOTS, distinct_joint_reference_rms_rad=DISTINCT,
          candidate_budget=dict(primary=28, fallback=12, substituted=3, fallback_native_long=5,
                                uncertainty='Unmodified maximum of four finalists and two ordinary perturbed rollouts. Actual work can differ by the naturally eligible finalist count.'),
          selection='All six historical TT111 misses in the slice across first seven offers of grouped TT173-held releases, and first distinct two qualifying paid control releases with a clean archived stock winner. Public projected lateral magnitude .095–.40m and height .94–1.13m. All offers had actual native opponent return and near bounce. Targeted forks are not fresh normal games.',
          actor='Same stock primary, remembered action field, RGB, legal forecast and opponent. Once ordinary primary has zero nominally approved goals but positive contact support, replace at most three existing cheap fallback slots with nearby movement compositions or actual nearest chunks. Do not replace a currently leased robust prior. Replacements with no perturbed agreement are excluded. Issued rates, torque, CAD and surfaces unchanged.',
          offline_gate='At least four misses contain a blind bounded-reference path more than 18 mrad RMS from each retrieved nearest chunk; at least one actual emitted proposal must be mechanically distinct from the whole stock fallback before resuming all eight forks.',
          gate='A new actual legally paid, real-opponent-answered return in a previously failed matched offer, or multiple actual new legal returns, and no loss of either routine control. No aggregate learning or game claim without fresh prospective points.'))


def checked():
    p = _read(PLAN)
    if any(_hash(Path(path)) != digest for path, digest in p['pins'].items()):
        raise ValueError('Pinned protocol input changed')
    return p


def preflight():
    p = checked(); source = _read(acquisition.SOURCE); fit, _ = library()
    out = []
    for c in p['cases']:
        row = source['rows'][c['index']]; o = row['placements']['delivered'][c['leg']]
        n,q,(x,h,_) = archive_window(row, o, source['ready'])
        a, d = fit.propose(x, 'blind'); b,_ = fit.propose(x, 'nearest')
        f = lambda z: np.asarray([motion.execution(u,h) for u in z])
        dmax = np.sqrt(np.mean((f(a)[:,None] - f(b)[None,:]) ** 2,axis=(2,3))).min(axis=1)
        out.append(dict(case=c['id'], tick=n['tick'], span=h, donor_distance=d,
                        from_nearest_execution_rms_rad=dmax.tolist(),
                        distinct=bool(np.any(dmax>=DISTINCT)), prior_miss=not c['history_paid']))
    ok = sum(r['distinct'] and r['prior_miss'] for r in out)>=4
    _write(PREFLIGHT,dict(protocol=_hash(PLAN), pass_gate=ok, rows=out,
                         caveat='Bounded joint-reference paths, not actual paid motor actions. Native clearance and plant behavior measured separately.'))
    print('TT175 offline gate',ok,'distinct rows',[(r['case'],round(max(r['from_nearest_execution_rms_rad']),3)) for r in out],flush=True)


class Actor(SEASON.Player):
    def __init__(self,*a, mode, library, ready, **kw):
        super().__init__(*a,**kw)
        self.arm,self.library,self.ready=mode,library,ready
        orig=self.priors.keep
        def keep(*a,**kw):
            self.leg+=1; self.history.clear(); self.protected=None
            return orig(*a,**kw)
        self.priors.keep=keep

    def begin(self):
        super().begin()
        self.leg=0; self.history=deque(maxlen=4); self.rates=deque(maxlen=5)
        self.previous=None; self.protected=None; self.offers=[]
        self.in_search=False; self.proposals={}; self.issue=None

    def step(self,tick,eye,x,q,ref,base):
        if self.previous is not None:
            self.rates.append((ref-self.previous)/motion.STRIDE)
        self.previous=ref.copy()
        return super().step(tick,eye,x,q,ref,base)

    def search(self,tick,x,q,reference,base):
        self.history.append((tick,x[:3].copy(),bool(self.engine.bounced)))
        self.ctx=motion.context(tuple(self.history),reference,self.rates,self.ready)
        # The previous robust plan is never traded away inside its ordinary lease.
        self.guard=(self.protected is self.best and self.best is not None and 0 <= tick-self.tick < self.lease)
        self.in_search=True; self.first_long=False; self.entered_extra=False
        self.proposals={}; self.issue=None; self.reference=reference.copy(); self.clock=tick
        previous=(self.best,self.tick,self.lease)
        n=len(self.notes)
        try:
            super().search(tick,x,q,reference,base)
        finally:
            self.in_search=False
        if len(self.notes)==n:
            return
        note=self.notes[-1]
        if self.issue is not None and self.best is not None and id(self.best) in self.proposals:
            self.issue['selected']=True
            self.issue['robust']=note.get('robust',0)
            if not note.get('robust',0):
                self.best,self.tick,self.lease=previous
                self.diag['accepted']-=1
                note['chosen']=None
                note['tt175_veto']='Unsupported on both ordinary perturbed forecasts'
            else:
                note['tt175_chunk']=self.arm
        if note.get('chosen') and note.get('robust',0):
            self.protected=self.best

    def trial(self,goals,*,long=False,traces=False):
        if not self.in_search:
            return super().trial(goals,long=long,traces=traces)
        if long:
            self.first_long=True
        elif (self.first_long and not self.entered_extra and not traces and len(goals)==12):
            self.entered_extra=True
            if self.leg==self.ordinal and self.ctx is not None and circle(self.ctx[-1]):
                row=dict(tick=self.clock, leg=self.leg, protected=self.guard, emitted=[], selected=False)
                self.offers.append(row); self.issue=row
                if self.arm!='stock' and not self.guard:
                    f,h,_=self.ctx; proposal,d=self.library.propose(f,self.arm)
                    originals=list(goals); row['distance']=d
                    for i,chunk in enumerate(proposal[:SLOTS]):
                        _,low,high=self.limits
                        g=program(chunk,h,self.reference,low,high)
                        novelty=distinct(g,originals+[goals[-j-1] for j in range(i)],self.reference,self.limits,h)
                        if novelty < DISTINCT:
                            continue
                        goals[-i-1]=g
                        self.proposals[id(g)]=g
                        row['emitted'].append(dict(slot=11-i,novelty=novelty,span=h,
                            desired=g.tolist(),bounded_first_rate=acquisition.command(g[0],self.reference,*self.limits).tolist()))
        return super().trial(goals,long=long,traces=traces)

    def robust(self,goals,rank,nominal):
        if not self.proposals:
            return super().robust(goals,rank,nominal)
        # Use exactly the ordinary two forecast calls and ordinary scoring. Only
        # unsupported new replacements are filtered, not any retained stock action.
        self.in_rank=True
        try:
            agree,quality=self.uncertainty(goals,nominal)
        finally:
            self.in_rank=False
        keep=np.asarray([id(g) not in self.proposals or int(a)>0 for g,a in zip(goals,agree,strict=True)])
        subset=np.flatnonzero(keep) if np.any(keep) else np.arange(len(rank))
        x=np.asarray([self.metrics[np.asarray(goals[int(i)]).tobytes()] for i in subset])
        from .tt43_outgoing_coverage import choice
        risk,support=self.coverage.risk(x)
        best,_=choice(agree[subset],quality[subset],risk,support)
        i=subset[best]
        return int(rank[i]),int(agree[i]),float(quality[i])


def match(arm, stock, v):
    x,y=(r['placements']['delivered'][v] for r in (stock,arm))
    if any(x[k]!=y[k] for k in ('far_contact','near_bounce','target')):
        raise ValueError('Branch changes the delivered test offer')
    first=next((i for i,(a,b) in enumerate(zip(stock['actions'],arm['actions'])) if a!=b),None)
    if first is not None:
        t=first*MP.DT
        if digest_json([e for e in stock['events'] if e['time']<=t+1.e-8])!=digest_json([e for e in arm['events'] if e['time']<=t+1.e-8]):
            raise ValueError('Native real prefix changed before first bounded action')
        if any(o['near_contact'] and o['near_contact']['time']<=t for o in (x,y)):
            raise ValueError('Candidate accidentally tests a postcontact change')
    replies=arm['placements']['delivered'][v+1:v+2]
    return dict(first_changed_command=first, touch=bool(y['near_contact']), paid=bool(y['near_landed']),
                next_answer=bool(replies and replies[0]['near_bounce']), opportunity_same=True,
                native_candidates=arm['planner']['native_candidates'], offered=len(arm['chunks']),
                emitted=sum(len(n['emitted']) for n in arm['chunks']),
                selected=sum(n['selected'] and bool(n.get('robust')) for n in arm['chunks']))


def run(limit):
    p=checked(); pre=_read(PREFLIGHT)
    if pre['protocol']!=_hash(PLAN) or not pre['pass_gate']:
        raise ValueError('No reference-feasible release-held movement proposal')
    out=_read(RESULT) if RESULT.exists() else dict(protocol=_hash(PLAN),rows=[])
    if out['protocol']!=_hash(PLAN):
        raise ValueError('Changed comparison protocol')
    if limit>3 and not any(r['summary']['blind']['emitted'] for r in out['rows'][:3]):
        raise ValueError('No mechanically distinct native candidate acquired in first three cases')
    d=_read(acquisition.SOURCE); fit,_=library(); ready=d['ready']
    with np.load(MP.BANK) as f:raw=MP.DeepField(f,'local')
    cov=SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK)); ids={c['id'] for c in d['cards']}
    with enabled(),MP.centered(ready):
        plant=MP.arena();cam,rig,*limits=MP.resources(plant);actors=[]
        try:
            with patch.object(MP,'Fragments',lambda f,e:COURSE.Carried(f,e,practice=[COURSE.PRACTICE],held=ids)):
                actors=[Actor(MP.BANK,raw,mode=a,library=fit,ready=ready,variant='elastic',budget=28,coverage=cov) for a in ARMS]
            for c in p['cases'][len(out['rows']):limit]:
                i,v=c['index'],c['leg']; card=d['cards'][i]; old=d['rows'][i]; t=process_time()
                serial,bank=historical_bank(d,i); results={}
                for a,actor in zip(ARMS,actors,strict=True):
                    actor.serial=serial;actor.ordinal=v;actor.limits=limits
                    actor.priors.online.clear();actor.priors.online.extend(bank)
                    if actor.priors.digest()!=c['initial_memory']:
                        raise ValueError('Different starting bank')
                    row=MP.play(plant,cam,rig,*limits,ready,card,old['shot'],raw,actor,COURSE.OPTIC,'live',2*v+4)
                    row['chunks']=actor.offers
                    if any(x['draw']!='random' or x['target']!=list(draw(card,j,'random',None)[0])
                           for j,x in enumerate(row['placements']['requested'])):
                        raise ValueError('Normal physical opponent draw changed')
                    results[a]=row
                stock=results['stock']; end=len(stock['actions'])
                if stock['actions']!=old['actions'][:end] or digest_json(stock['events'])!=digest_json([e for e in old['events'] if e['time'] <= end*MP.DT+1.e-8]):
                    raise ValueError(f'No exact original physical and reference parity for {c["id"]}')
                summary={a:match(row,stock,v) for a,row in results.items()}
                out['rows'].append(dict(case=c,card=card,serial=serial,summary=summary,arms=results,cpu_s=process_time()-t))
                out['complete']=len(out['rows'])==len(p['cases']);_write(RESULT,out)
                print('TT175',c['id'],v,summary,round(process_time()-t,2),flush=True)
        finally:
            for actor in actors:actor.close()
            if cam.renderer._gl_context is not None:cam.renderer._gl_context.make_current()
            cam.close();plant.close()


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('register','preflight','run'))
    parser.add_argument('--limit',default=3,type=int)
    args=parser.parse_args()
    if args.mode=='run':run(args.limit)
    else:globals()[args.mode]()
