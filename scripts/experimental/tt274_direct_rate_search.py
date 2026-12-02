"""Physically optimize a causal short joint-rate policy on an actually reached wing ball."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt264_reactive_games as base
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import DRAG
from .tt38_joint_mpc import LEASE
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer

ROOT = Path('artifacts/tt274_direct_rate_search')
PLAN = ROOT/'protocol.json'
ARCHIVE = base.ROOT/'entry.json.gz'
SOURCE = base.core.SOURCE
GAME = base.core.game
DT = 1./60.
ANCHOR, HELD, ROUTINE = 8599, 10873, 11023
SEED = 274021226
CORE_BUDGET, EXTRA_BUDGET = 8, 4
N_AXES = 5
REFERENCE_PLANE = -1.52
INWARD = .9
EPS = 1.e-7
MAX_FRAMES = 12
NEED = 3
SCALE = np.array([.16,.15,.21,.65,1.15,1.15,.55,.60,.65,.63,.88])
MAX_CONTEXT_GAP = 1.1


def cue(x,q):
    """Estimate an impending wide ball from the present public track alone."""
    if x is None or not -.125e1 < x[1] < -.86 or x[4] >= -1.35 or not .795 < x[2] < 1.45:
        return None
    eta = (REFERENCE_PLANE - x[1])/x[4]
    lane = x[0]+eta*x[3]
    if not .055 <= eta <= .22 or not .306 <= abs(lane) <= .53:
        return None
    return np.r_[x,q[:5]]


def executed_rates(original, theta, age, vision, q, reference):
    """Controller-space, five-axis rate replacement, not a stock-stroke optimizer."""
    phase = min(1., (age+1.)/3., (MAX_FRAMES-age)/3.)
    dy = np.clip((vision[1]+1.08)/.38, -.70,.70)
    tracking = np.tanh((reference[:5]-q[:5])/.16)
    # Solved coefficients are rate *targets*, not an outward Cartesian shove.
    # Measured load/tracking error pushes a saturated motor inward.
    desired = .71*np.tanh(1.35*theta + .18*dy*theta - .31*tracking)
    weight = .47 * max(0.,phase)
    out = original.copy()
    out[:5] = (1.-weight)*original[:5] + weight*desired
    return out


class DirectPilot(ContinuePlayer):
    def __init__(self,*a,theta,support=None,**k):
        super().__init__(*a,**k)
        self.theta = np.asarray(theta)
        self.support = None if support is None else np.asarray(support)
        t = self.engine.twin
        self.axes = self.engine.actuators
        self.stride = t._joint_increments[self.axes]*self.engine.predict.micro
        self.low,self.high = t._joint_low[self.axes],t._joint_high[self.axes]

    def begin(self):
        super().begin()
        self.note = None
        self.stability = 0
        self.last_side = 0
        self.last_safe = -100
        self.issued = []
        self.visible = []

    def search(self,tick,x,q,ref,base):
        n = len(self.notes)
        super().search(tick,x,q,ref,base)
        if len(self.notes)>n and self.notes[-1].get('chosen') and self.notes[-1].get('robust',0)>=1:
            self.last_safe = tick

    def step(self,tick,eye,x,q,ref,goal):
        stock = super().step(tick,eye,x,q,ref,goal)
        if self.note is not None and x is not None:
            since = tick-self.note['tick']
            if 2<=since<=48 and tick%2==0:
                self.visible.append([tick,*x.tolist()])
        s = cue(x,q)
        if self.note is None:
            if s is None or 0<=tick-self.last_safe<LEASE:
                self.stability = 0
                return stock
            side = int(np.sign(s[0]))
            self.stability = self.stability+1 if side==self.last_side else 1
            self.last_side = side
            if self.stability < 2:
                return stock
            if self.support is not None:
                distance = float(np.linalg.norm((s-self.support)/SCALE)/np.sqrt(len(SCALE)))
                if distance > MAX_CONTEXT_GAP:
                    return stock
            else:
                distance = None
            self.note = dict(tick=tick,public=s.tolist(),transfer_gap=distance)
        age = tick-self.note['tick']
        if not np.any(self.theta) or not 0<=age<MAX_FRAMES or x is None or x[4]>=-INWARD:
            return stock
        if age>=NEED and 0<=tick-self.last_safe<LEASE:
            return stock
        if x[1]<-1.67:
            return stock
        orig = np.clip((np.clip(stock,self.low,self.high)-ref)/self.stride,-.8,.8)
        new = executed_rates(orig,self.theta,age,x,q,ref)
        goal = ref+new*self.stride
        # Compare post-limit native references, not the requested rate.
        new = np.clip((np.clip(goal,self.low,self.high)-ref)/self.stride,-.8,.8)
        if np.max(np.abs(new-orig))>EPS:
            self.issued.append(dict(tick=tick,stock=orig.tolist(),actual=new.tolist(),
                                    delta=(new-orig).tolist()))
        return ref+new*self.stride if np.max(np.abs(new-orig))>EPS else stock


def optical(visible):
    """Score a stereo-observed outgoing arc against any legal table landing."""
    points = np.asarray(visible,dtype=float).reshape(-1,7)
    onward = points[(points[:,5]>1.10)&(points[:,2]>-1.52)&(points[:,2]<.18)&
                    (points[:,3]>.77)&(points[:,3]<2.30)]
    if len(onward)<3:
        return None
    # Find the first physically coherent observed arc, independent of native
    # contact times, scores, opponent reach and unobserved observations.
    candidates = []
    for i in range(len(onward)-2):
        group = onward[i:i+3]
        if not (np.max(np.diff(group[:,0]))<=4 and np.all(np.diff(group[:,2])>.022)
                and np.max(np.linalg.norm(np.diff(group[:,4:7],axis=0),axis=1))<1.6):
            continue
        p,v=group[1,1:4].copy(),group[1,4:7].copy()
        net_z = max(p[2],.8) if p[1]>=0. else None
        for _ in range(180):
            if p[2]<.78 and v[2]<0.:
                break
            nxt=p+.008*v
            if p[1]<0<=nxt[1] and net_z is None:
                net_z=float(p[2]+(nxt[2]-p[2])*(-p[1])/(nxt[1]-p[1]))
            p=nxt
            v+=.008*(np.array((0.,0.,-9.81))-DRAG*np.linalg.norm(v)*v)
        outside=1.2*max(0.,abs(p[0])-.735)+max(0.,.025-p[1],p[1]-1.35)
        under=1.4*max(0.,.943-net_z) if net_z is not None else .35+.40*abs(p[1])
        candidates.append(dict(source_tick=int(group[1,0]), projected_landing_xy=p[:2].tolist(),
                               forward_mps=float(group[1,5]), lateral_mps=float(group[1,4]),
                               net_height_m=net_z, loss=float(outside+under)))
    return candidates[0] if candidates else None


def seal():
    doc=_read(ARCHIVE)
    lookup={c['id']:c for c in doc['cards']}
    manifest=dict(schema='tt274-derivative-free-issued-stock-joint-rate-v1',
        assessment=[lookup[ANCHOR]],held=[lookup[HELD],lookup[ROUTINE]],
        inputs={str(f):_hash(f) for f in (ARCHIVE,SOURCE,base.core.stock.weights(SOURCE),Path(__file__),
                Path(base.opponent.__file__),base.opponent.ATLAS,base.opponent.ROUTES)},
        design='Repeat an actually played right-wing touch without pay on 8599. Each candidate plays one '
               'complete native launch, with identical opponent and new closed-loop state at the public gate. '
               'No native resets within a repeat and no fixing the original references after the gate. '
               'The late direct five-joint rate policy is optimized by balanced random antitheses, then a bounded '
               'derivative-free population update from achieved true pay and camera-estimated outbound '
               'flight relative to the entire table. Missing camera echo is not a measured miss direction. '
               'Do not stop or pick a candidate at touch. No generated trajectory or close nominal score pays.',
        qualification='Require source stock command parity and matching native far contact and bounce to its '
               'wing arrival. Require ≥3 actually different signed ticks for each learning result, an actual '
               'legal and answered source rescue, and an exact repeat. Freeze the best paid correction; only '
               'then test both reserved independent arrivals, a wing touch-failure and an already-paid routine/opening. '
               'Correction is gated by a reliable present public context, no fresh robust original plan, and '
               'observational proximity to its one training state. Card IDs, native clocks, opponent target, '
               'sector and contact points are evaluation-only fields.',
        budget=dict(seed=SEED,original=1,basis=CORE_BUDGET,adapt=EXTRA_BUDGET,repeat=1,held=2,
                    minimum_different_ticks=NEED,stock_cap=240))
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=manifest:
        raise ValueError('Changed previously sealed experiment')
    if not PLAN.exists():
        _write(PLAN,manifest)
    return manifest


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=v for f,v in p['inputs'].items()):
        raise ValueError('Changed source of physical comparison')
    return p


def case_from(c):
    doc=_read(ARCHIVE)
    return doc['rows'][doc['cards'].index(c)]


def signature(offer):
    return digest_json([offer['far_contact'],offer['near_bounce']])


def replacement_design(rows):
    """Only real physical legal rewards and supported RGB departure costs pick a population."""
    pay = [r for r in rows if r['issued_ticks']>=NEED and r['paid']]
    visible = [r for r in rows if r['issued_ticks']>=NEED and r['echo'] is not None]
    groups = sorted(pay,key=lambda r:(not r['answered'], r['echo']['loss'] if r['echo'] else 2.,
                                      float(np.linalg.norm(r['theta'])))) if pay else (
             sorted(visible,key=lambda r:r['echo']['loss']))
    return groups


def play(label,c,theta,support=None):
    standard = case_from(c)
    sub = ROOT/(label+'-plan.json')
    out = ROOT/(label+'.json.gz')
    packet=dict(assessment=[c],theta=np.asarray(theta).tolist(),scope=_hash(PLAN),
                support=None if support is None else np.asarray(support).tolist())
    if sub.exists() and _read(sub)!=packet:
        raise ValueError('Resumed candidate changed action or evidence radius')
    if not sub.exists():
        _write(sub,packet)
    before=GAME.prior.mpc.play

    def instrumentation(*a,**kw):
        row=before(*a,**kw)
        actor=a[10]
        row['tt274'] = dict(gate=actor.note,issued=actor.issued,stereo=actor.visible)
        return row

    def actor(*a,**kw):
        return DirectPilot(*a, theta=theta,support=support,**kw)

    if not out.exists() or not _read(out)['rows']:
        cfg=argparse.Namespace(n=1,mode='frozen',deck='assessment',cap=240,
                               feeds=GAME.FEEDS,resume=out.exists())
        with patch.object(GAME,'full',base.opponent),patch.object(GAME.prior.mpc,'play',instrumentation):
            GAME.evaluate(cfg,SOURCE,sub,out,'full',actor)
    row=_read(out)['rows'][0]
    phase=row['tt274']
    issued=phase['issued']
    old_offer = None
    if phase['gate']:
        # Find the archived actual offer of the arm episode that was already
        # underway at the causal gate. These labels are never passed to Player.
        t = phase['gate']['tick']*DT
        old_offer = next((p for i,p in reversed(list(enumerate(standard['placements']['delivered'])))
                          if p['far_contact']['time']<=t and
                          (i+1==len(standard['placements']['delivered']) or
                           standard['placements']['delivered'][i+1]['far_contact']['time']>t)),None)
    matching = next((o for o in row['placements']['delivered'] if old_offer and signature(o)==signature(old_offer)),None)
    diff=next((i for i,(u,v) in enumerate(zip(standard['actions'],row['actions'])) if u!=v),None)
    actual= None if matching is None else matching['near_contact']
    settled=actual and next((e for e in row['events'] if e.get('collider')=='learner_racket' and
                            e['time']>=actual['time']),None)
    rec=dict(label=label,release=c['id'],theta=np.asarray(theta).tolist(),same_ball=matching is not None,
        leg=None if matching is None else matching['leg'], gate=phase['gate'],issued_ticks=len(issued),
        first_changed=diff,paid=bool(matching and matching['near_landed']),
        asked_before=None if old_offer is None else bool(old_offer['near_landed']),
        answered=bool(matching and matching['near_landed'] and len(row['placements']['delivered'])>matching['leg']+1),
        touch=bool(actual),echo=optical(phase['stereo']),outgoing_native_diagnostic=settled['velocity'] if settled else None,
        physical_score=[row['score']['learner'],row['score']['opponent']],control_file=str(out))
    if issued and matching is None:
        raise ValueError('Motor intervention changed the targeted physical ball before receiving it')
    if not any(theta) and any(row[k]!=standard[k] for k in ('actions','events','placements','score')):
        raise ValueError('Zero-correction controls do not reproduce the original real play')
    print(label,rec['same_ball'],rec['leg'],rec['issued_ticks'],rec['paid'],
          rec['answered'],rec['echo'] and round(rec['echo']['loss'],3),rec['physical_score'],flush=True)
    return rec


def practice():
    p=checked()
    src=p['assessment'][0]
    zero=play('zero',src,np.zeros(N_AXES))
    if not (zero['same_ball'] and zero['touch'] and zero['leg']==1 and not zero['paid'] and zero['echo']):
        _write(ROOT/'results.json',dict(status='stopped_no_observable_practice_anchor',stock=zero))
        return
    rng=np.random.default_rng(SEED)
    rows=[zero]
    matrix=np.linalg.qr(rng.normal(size=(N_AXES,N_AXES)))[0].T[:CORE_BUDGET//2]
    vectors=[.97*s*d/max(np.max(abs(d)),.74) for d in matrix for s in (-1.,1.)]
    for i,t in enumerate(vectors):
        rows.append(play(f'scout-{i+1:02d}',src,t))
    bias=replacement_design(rows)
    if bias:
        top=np.array([r['theta'] for r in bias[:2]])
        center=top[0] if len(top)==1 else .67*top[0]+.33*top[1]
        # One derivative-free refinement generation. The first proposal is
        # the elite moment; the rest spread around it without using a gradient.
        targets=np.r_[center[None,:], np.clip(center+rng.normal(0.,.28,(EXTRA_BUDGET-1,N_AXES)),-1.15,1.15)]
        for i,t in enumerate(targets):
            rows.append(play(f'fit-{i+1:02d}',src,t))
    earned=[r for r in replacement_design(rows) if r['paid'] and r['answered'] and r['same_ball']]
    result=dict(stock=zero,practice=rows,fit_size=len(rows),attained_answered=len(earned),
                issued_attempts=sum(r['issued_ticks']>=NEED for r in rows[1:]),
                outcome='no_physically_paid_answered_rescue')
    if earned:
        found=earned[0]
        verified=play('rescue-repeat',src,found['theta'],found['gate']['public'])
        result.update(selected=found,repeat=verified)
        if verified['paid'] and verified['answered'] and verified['issued_ticks']>=NEED:
            result['outcome']='confirmed_same_ball_rescue'
            _write(ROOT/'policy.json',dict(theta=found['theta'],support=found['gate']['public']))
    _write(ROOT/'results.json',result)
    print('practice done',result['outcome'],len(earned),flush=True)


def held():
    p=checked()
    saved=_read(ROOT/'results.json')
    if saved['outcome']!='confirmed_same_ball_rescue':
        return
    policy=_read(ROOT/'policy.json')
    rows=[play(f'held-{j+1}',c,policy['theta'],policy['support']) for j,c in enumerate(p['held'])]
    saved['held']=rows
    _write(ROOT/'results.json',saved)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','practice','held','all'))
    stage=a.parse_args().stage
    if stage=='seal':
        seal()
    elif stage=='practice':
        practice()
    elif stage=='held':
        held()
    else:
        practice()
        held()
