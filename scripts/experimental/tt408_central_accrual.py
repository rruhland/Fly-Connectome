"""Two physical coaching batches on the current pupil, preserving all earlier corrections."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt404_center_handoff as parent, tt399_central_report as physical
from .tt39_turn_time import turn_time
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt408_central_accrual')
PLAN=ROOT/'protocol.json'
STOCK=parent.STOCK
SOURCE=parent.SOURCE
CURRENT=parent.MODEL
center=parent.center
G,MP=parent.G,parent.MP
SEED=408121226
BLOCKS=('practice-first','practice-second')
N=6
N_HELD=12


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Changed reached-state source')
        return p
    sigs=(Path('artifacts/tt405_physical_batch/protocol.json'),Path('artifacts/tt406_wide_handoff/protocol.json'),
          Path('artifacts/tt407_central_retention/central-plan.json'))
    old=center.mixed.h.old.base.low.pool;raw=old.measured_launches(G.FEEDS);_,_,seeds,deny,limits,_=old.reference.candidate_pool()
    for f in tuple(set(G.manifests(before=408))|set(sigs)):
        for q in G.fresh.records(_read(f)):
            v=q.get('id',q.get('release'))
            if isinstance(v,int):deny.add(v)
            seeds.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    size=(N,N,N_HELD); options=[i for i in old.eligible(raw,deny,limits) if i%16==2]
    if len(options)<sum(size):raise ValueError('Insufficient independent measured launches in the predeclared residue')
    rng=np.random.default_rng(SEED); ids=rng.choice(options,sum(size),replace=False).tolist()
    def rs():
        while (q:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(q);return q
    def deck(seq):
        c=[dict(old.card(i,'full',j,rs()),opening='random',profile='reach',reply_seed=rs()) for j,i in enumerate(seq)]
        return dict(assessment=c,shots={str(i):old.rotate(raw[i]) for i in seq},cap=G.CAP)
    decks=dict(zip((*BLOCKS,'held'),[deck(ids[:N]),deck(ids[N:2*N]),deck(ids[2*N:])],strict=True))
    pin=(Path(__file__),Path(parent.__file__),Path(center.__file__),SOURCE,G.weights(SOURCE),CURRENT,parent.PLAN,
         center.MODEL,center.PLAN,parent.ROOT/'results.json',*sigs,G.FEEDS)
    p=dict(schema='tt408-two-block-central-reached-state-learning',pins={str(f):_hash(f) for f in pin},decks=decks,
           seed=SEED,entrance_sha256=_hash(CURRENT),inherited_depth_y_m=parent.DEPTH,maximum_coach_windows=parent.COACHED_OFFERS,
           method='TT404 pupil issues actual full-point control and retains scenes where it is not helped. At the existing central '
                  'public inward depth allow a stock physical takeover with prospective probability .55+.38*(1-exp(-.65*d²)), '
                  'where d is present camera/encoder support distance to closest already earned correction. Fresh draw per '
                  'public approach keyed only in the instructor. No label or known eventual miss used. At most three real '
                  'windows per point. Student resumes at outgoing cue. Six starts per block. Admit only true paid+powered '
                  'corrections that actually change precontact signed commands. Accumulate all old labels unchanged in their '
                  'original TT399 coordinate frame. Train second block with the actually achieved first-block checkpoint. '
                  'Use old checkpoint unchanged on a block with fewer than two newly qualified releases. Never omit its games.',
           assessment='Frozen entrance vs frozen carried student on all twelve new central full points, no help, role flags, '
                       'optimizer, planned target, or lookahead. Test paired typical score, ≥5 and ≥15, same-input pays, '
                       'first payment vs later continuation, and distinct eligible far failures or no-feed. This is not a '
                       'broad challenge: TT406 independently owns deliberate widening. No changes after held outcome.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    for k,d in decks.items():_write(ROOT/(k+'-plan.json'),d)
    print('TT408 reserved',[(k,[q['id'] for q in d['assessment']]) for k,d in decks.items()],flush=True);return p


class Carried(parent.Corrected):
    """The identical deployed TT404 law with a strictly longer signed correction archive."""
    def __init__(self,path):
        center.PhaseField.__init__(self);self.policy_hash=_hash(path)
        with np.load(path) as d:self.x,self.y,self.g=(d[k].copy() for k in ('key','delta','groups'))
        self.tree=cKDTree(self.x)


def teach(current):
    def play(*a,**kw):
        arena,actor,stride,lo,hi=a[0],a[10],*map(np.asarray,a[3:6]); pupil=Carried(current);plain=center.PhaseField()
        step,exchange,engine=actor.step,arena.exchange,actor.engine
        rows=[]; offers=[]; considered=set(); window=None; own=0; used=0;card=a[7]
        def actuate(t,eye,x,q,ref,raw):
            nonlocal window,used
            u,key,sign=pupil.command(x,q,ref,stride,lo,hi);base,_,_=plain.command(x,q,ref,stride,lo,hi)
            goal=np.clip(ref+stride*u,lo,hi)
            if window is not None and ((x is not None and (x[4]>.9 or x[1]<-1.78)) or t-window['clock']>=27):
                window=None;actor.best=None
            if (window is None and own not in considered and x is not None and key is not None and x[4]<-.9
                    and -1.10<x[1]<parent.DEPTH):
                considered.add(own);near=float(pupil.tree.query(key,k=1)[0]);p=.55+.38*(-np.expm1(-.65*near**2))
                z=float(np.random.default_rng([card['reply_seed'],SEED,own]).random());invited=bool(used<parent.COACHED_OFFERS and z<p)
                o=dict(clock=t,prior_own=own,own_body_support=near,p_invite=float(p),draw=z,invited=invited,
                       exhausted_budget=used>=parent.COACHED_OFFERS,camera=x.tolist());offers.append(o)
                if invited:window=o;used+=1;actor.best=None;actor.next=t
            if window is None:engine.observe(t,eye,q,ref.copy())
            else:goal=step(t,eye,x,q,ref,raw)
            rows.append(dict(tick=t,owner=window['clock'] if window is not None else None,phase=sign,
                             key=key.tolist() if key is not None else None,plain=base.tolist(),student=u.tolist(),
                             camera=x.tolist() if x is not None else None,q=q.tolist(),ref=ref.tolist()))
            return goal
        def wire(u,f):
            nonlocal own
            out=exchange(u,f)
            if any(e['kind']=='legal_return' and e['side']==1 for e in out[4]['events']):own=MP.audit(arena.events,opening_side=1)['learner']
            return out
        with patch.object(actor,'step',actuate),patch.object(arena,'exchange',wire):row=STOCK(*a,**kw)
        if len(rows)!=len(row['actions']) or own!=row['score']['learner'] or used>parent.COACHED_OFFERS:
            raise ValueError('Training offers and actual signed action/award sequence diverged')
        row['tt408']=dict(entrance=pupil.policy_hash,teaching_only=True,consideration=offers,sensor=rows)
        return row
    return play


def exposure(scope,role,current):
    p=seal();d=p['decks'][scope];plan=ROOT/(scope+'-plan.json');train=scope in BLOCKS;f=ROOT/(scope+'.json.gz' if train else f'held-{role}.json.gz')
    judge=center.teacher.game; size=len(d['assessment']); x=_hash(current)
    a=Namespace(n=size,mode='frozen',deck='assessment',cap=d['cap'],feeds=G.FEEDS,resume=f.exists())
    if _read(plan)!=d:raise ValueError('Changed physical assignment')
    if f.exists() and any((r['tt408']['entrance'] if train else r['tt386']['policy_sha256'])!=x for r in _read(f)['rows']):
        raise ValueError('Resume would change actually acting motor memory')
    def records(file):
        if Path(file)!=G.FEEDS:raise ValueError('Different measured original')
        return {int(k):v for k,v in d['shots'].items()}
    fn=teach(current) if train else center.direct.play(Carried(current)); actor=judge.ContinuePlayer if train else center.direct.Checkpoint
    with (center.speed.enabled(),patch.object(center.core,'draw',center.central_draw),patch.object(judge,'full',center.core),
          patch.object(MP,'measured_launches',records),patch.object(MP,'play',fn),
          nullcontext() if train else patch.object(MP,'DeepField',lambda *a,**kw:None)):
        judge.evaluate(a,SOURCE,plan,f,'full',actor)
    s=center.mixed.h.finished(f,size)
    if s['cards']!=d['assessment'] or s['carry_sha256']!=_hash(SOURCE) or s['plan_sha256']!=_hash(plan):
        raise ValueError('Entire independent degree of practice or holdout changed')
    print('TT408',scope,role,[(r['score']['learner'],r['score']['opponent']) for r in s['rows']],flush=True);return s,f


def accrue(scope,doc,src,base):
    selected=[]; notes=[]; distinct=set(); packets=0
    for r in doc['rows']:
        q=r['tt408'];u=np.array(r['actions']);id=r['shot']['id']; offers={v['leg']:v for v in r['placements']['delivered']};items=[]
        for opt in q['consideration']:
            i,tick=opt['prior_own'],opt['clock']; obs=offers.get(i); receipt=[]; pay=bool(obs and obs['near_landed']);answer=pay and i+1 in offers
            controls=[v for v in q['sensor'] if v['owner']==tick]; ownclip=controls[0]['tick'] if controls else None
            diff=next((z['tick'] for z in controls if np.max(np.abs(u[z['tick']]-z['student']))>.002),None)
            if opt['invited'] and answer and diff is not None and obs['near_contact'] and diff*center.DT<obs['near_contact']['time']:
                turn=turn_time([(v['tick'],v['camera']) for v in q['sensor'][tick:tick+37]])
                receipt=[v for v in controls if v['key'] is not None and v['phase']==-1 and turn is not None and v['tick']<=turn+.25]
                if not any(v['tick']>=diff for v in receipt):receipt=[]
            for v in receipt:
                t=v['tick'];selected.append((v['key'],u[t,:5]-np.array(v['plain'][:5]),id))
            if receipt:packets+=1;distinct.add(id)
            items.append(dict(**opt,verified_native_delivery=bool(obs),actually_used_clock=ownclip,first_signed_diff=diff,
                              own_paid=pay,answered=answer,labels=len(receipt)))
        f=physical.tally(dict(r,tt386={'readouts':{'teacher_eligible':len(items)}}),'central');f.pop('exact_inputs')
        notes.append(dict(id=id,actual=f,eligible=items))
    dest=ROOT/(scope+'-endpoint.npz'); out=ROOT/(scope+'-credit.json'); enough=len(distinct)>=2 and packets>=2
    if enough:
        x,y,g=map(np.asarray,zip(*selected,strict=True))
        with np.load(base) as f:p={k:np.concatenate([f[k],v]) for k,v in zip(('key','delta','groups'),(x,y,g),strict=True)}
        np.savez_compressed(dest,**p)
    else:dest=base
    n=len(selected) if enough else 0
    d=dict(protocol=_hash(PLAN),source_tape_sha256=_hash(src),input_sha256=_hash(base),endpoint=str(dest),endpoint_sha256=_hash(dest),
           actual_paid_packets=packets,contributing_launches=sorted(distinct),candidate_rows=len(selected),written_rows=n,points=notes)
    _write(out,d);print('TT408',scope,'paid packet',packets,'distinct',len(distinct),'actual new rows',n,flush=True);return dest


def complete():
    base=CURRENT
    for s in BLOCKS:
        d,f=exposure(s,'teach',base);base=accrue(s,d,f,base)
    exposure('held','entry',CURRENT);exposure('held','accrued',base)


if __name__=='__main__':
    ui=ArgumentParser(description=__doc__);ui.add_argument('stage',choices=('seal','all'));s=ui.parse_args().stage
    seal() if s=='seal' else complete()
