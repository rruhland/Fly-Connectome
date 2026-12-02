"""A single longer chronological central course from the actual TT408 endpoint."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt408_central_accrual as earlier
from .tt39_turn_time import turn_time
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt411_central_course')
PLAN=ROOT/'protocol.json'
G,MP=earlier.G,earlier.MP
SEED=411121226
N=12
N_HELD=24
BLOCKS=tuple(f'practice-{j+1}' for j in range(4))
ENTRY=earlier.ROOT/'practice-second-endpoint.npz'
LABEL_SOURCES=[earlier.ROOT/(s+'.json.gz') for s in earlier.BLOCKS]


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('An immutable source, trainer, or physical assignment changed')
        return p
    parent=earlier.seal(); end=_read(earlier.ROOT/'practice-second-credit.json')
    if end['endpoint_sha256']!=_hash(ENTRY) or end['input_sha256']!=_hash(earlier.ROOT/'practice-first-endpoint.npz'):
        raise ValueError('Start from actually attained TT408 endpoint')
    old=earlier.center.mixed.h.old.base.low.pool; raw=old.measured_launches(G.FEEDS);_,_,seeds,deny,limits,_=old.reference.candidate_pool()
    protected=[Path('artifacts') / v / 'protocol.json' for v in ('tt405_physical_batch','tt406_wide_handoff',
                       'tt409_lateral_course','tt410_early_whole_motion')]
    protected+=[Path('artifacts/tt407_central_retention/central-plan.json'),earlier.PLAN]
    for f in (set(G.manifests(before=411))|set(protected)):
        for z in G.fresh.records(_read(f)):
            i=z.get('id',z.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(z[k] for k in ('seed','reply_seed') if isinstance(z.get(k),int))
    available=[i for i in old.eligible(raw,deny,limits) if i%16 in (10,14)]
    available.sort(key=lambda i:old.rotate(raw[i])['pos_x']);rng=np.random.default_rng(SEED);ids={k:[] for k in (*BLOCKS,'held')}
    for quartile in np.array_split(available,4):
        a=[int(i) for i in rng.choice(quartile,3*len(BLOCKS)+6,replace=False)]
        for m,k in enumerate(BLOCKS):ids[k].extend(a[3*m:3*m+3])
        ids['held'].extend(a[-6:])
    def seed():
        while (i:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(i);return i
    def deck(ids):
        rng.shuffle(ids);cards=[dict(old.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
        return dict(assessment=cards,shots={str(i):old.rotate(raw[i]) for i in ids},cap=G.CAP)
    roster={k:deck(v) for k,v in ids.items()}; paths=[Path(__file__),Path(earlier.__file__),ENTRY,earlier.PLAN,earlier.ROOT/'practice-second-credit.json',
          earlier.SOURCE,G.weights(earlier.SOURCE),G.FEEDS,*LABEL_SOURCES,*protected,earlier.center.PLAN,earlier.center.MODEL]
    p=dict(schema='tt411-risk-guided-central-accrual',decks=roster,original_eligible_count=len(available),seed=SEED,
           pins={str(f):_hash(f) for f in paths},
           source='The actual TT408 acquired search-free control; preserve every previous corrective label.',
           course='48 distinct real measured training starts in four chronological 12-point blocks. Original narrow physical '
                  'opponent, stock arm and learner law unchanged. Permit up to three real teacher control windows per point '
                  'at the original observed inward depth. Probability is .32 + .40 times a local smoothed failure frequency '
                  'from earlier unassisted legal incoming balls + .18 times a bounded current support-distance factor. '
                  'Never read a current outcome to choose its teacher. It is a training-only rule, not a runtime selector.',
           uptake='Keep all preexisting signed labels; add actually issued and independently earned coached corrections. '
                  'Also rehearse at most one directly earned opening and one directly earned later receive per true full point. '
                  'A direct lesson takes every third eligible pre-turn measurement, only if no teacher in that stroke '
                  'and a legal return was powered answered. This can preserve a working action, not attribute an unseen candidate. '
                  'No absent/censored far deliveries become negative labels. No refit or selection after held.',
           final='One fixed teacher-OFF panel of 24 independent new starts, paired TT408 entrance vs the final accrued '
                 'controller. All complete cases. Report legal rates out of offered, median, >=5, >=10, >=15, '
                 'confirmed far/near terminal attribution and changed exact physical receives; no rank by longest game.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    for k,d in roster.items():_write(ROOT/(k+'-plan.json'),d)
    print('TT411 sealed',[(k,[c['id'] for c in d['assessment']]) for k,d in roster.items()],flush=True);return p


class PriorRisk:
    def __init__(self,records):
        self.x=np.asarray([a[0] for a in records]);self.y=np.asarray([a[1] for a in records]);self.tree=cKDTree(self.x) if len(self.x) else None
    def __call__(self,k):
        if self.tree is None:return .50
        d,i=self.tree.query(k,k=min(len(self.x),12));w=np.exp(-.7*np.atleast_1d(d)**2)
        return float((1.+w@np.atleast_1d(self.y[i]))/(2.+w.sum()))


def observe_training(tape):
    """Only the original student's real outcomes, from chronologically older games."""
    rows=[]
    for a in tape['rows']:
        old=a['tt408'];seen={q['leg']:q for q in a['placements']['delivered']};end=a['tt243']['stop']
        for p in old['consideration']:
            leg,t=p['prior_own'],p['clock'];o=seen.get(leg);k=old['sensor'][t]['key']
            natural=end in ('point','timeout','let')
            if o and not p['invited'] and k is not None and (natural or o['near_landed'] or leg<max(seen)):
                rows.append((k,int(not o['near_landed'])))
    return rows


def teach(current,risk):
    def play(*a,**kw):
        arena,actor,stride,lo,hi=a[0],a[10],*map(np.asarray,a[3:6]);pupil=earlier.Carried(current);plain=earlier.center.PhaseField()
        step,exchange,engine=actor.step,arena.exchange,actor.engine
        rows=[];offers=[];seen=set();window=None;own=0;used=0;card=a[7]
        def actuate(t,eye,x,q,ref,raw):
            nonlocal window,used
            u,k,s=pupil.command(x,q,ref,stride,lo,hi);v,_,_=plain.command(x,q,ref,stride,lo,hi);goal=np.clip(ref+stride*u,lo,hi)
            if window is not None and ((x is not None and (x[4]>.9 or x[1]<-1.78)) or t-window['clock']>=27):
                window=None;actor.best=None
            if window is None and own not in seen and x is not None and k is not None and x[4]<-.9 and -1.10<x[1]<earlier.parent.DEPTH:
                seen.add(own);near=float(pupil.tree.query(k,k=1)[0]);f=risk(k);p=.32+.40*f+.18*(-np.expm1(-.65*near**2))
                z=float(np.random.default_rng([card['reply_seed'],SEED,own]).random());inv=bool(used<earlier.parent.COACHED_OFFERS and z<p)
                o=dict(clock=t,prior_own=own,prior_self_miss_probability=f,own_body_support=near,p_invite=float(p),draw=z,
                       invited=inv,exhausted_budget=used>=earlier.parent.COACHED_OFFERS,camera=x.tolist());offers.append(o)
                if inv:window=o;used+=1;actor.best=None;actor.next=t
            if window is None:engine.observe(t,eye,q,ref.copy())
            else:goal=step(t,eye,x,q,ref,raw)
            rows.append(dict(tick=t,owner=window['clock'] if window is not None else None,phase=s,
                             key=k.tolist() if k is not None else None,plain=v.tolist(),student=u.tolist(),
                             camera=x.tolist() if x is not None else None,q=q.tolist(),ref=ref.tolist()))
            return goal
        def exchange_one(u,f):
            nonlocal own
            out=exchange(u,f)
            if any(e['kind']=='legal_return' and e['side']==1 for e in out[4]['events']):own=MP.audit(arena.events,opening_side=1)['learner']
            return out
        with patch.object(actor,'step',actuate),patch.object(arena,'exchange',exchange_one):r=earlier.STOCK(*a,**kw)
        if len(rows)!=len(r['actions']) or own!=r['score']['learner'] or used>earlier.parent.COACHED_OFFERS:
            raise ValueError('Training body, score, input and actual command clocks diverged')
        r['tt408']=dict(entrance=pupil.policy_hash,teaching_only=True,consideration=offers,sensor=rows)
        return r
    return play


def exposure(scope,role,base,records=None):
    with (patch.object(earlier,'ROOT',ROOT),patch.object(earlier,'seal',seal),patch.object(earlier,'BLOCKS',BLOCKS),
          patch.object(earlier,'teach',lambda current:teach(current,PriorRisk(records or [])))):
        return earlier.exposure(scope,role,base)


def accrue(scope,doc,src,base,risk):
    new=[];note=[];led=Counter()
    for row in doc['rows']:
        q=row['tt408'];actions=np.array(row['actions']);o={v['leg']:v for v in row['placements']['delivered']};i=row['shot']['id'];self_phases=set();events=[]
        for w in q['consideration']:
            leg,start=w['prior_own'],w['clock'];flight=o.get(leg);paid=bool(flight and flight['near_landed']);answered=paid and leg+1 in o
            mode='coach' if w['invited'] else 'student';phase='opening' if not leg else 'later';window=q['sensor'][start:start+37]
            signed=None;keep=[]
            if answered:
                turn=turn_time([(v['tick'],v['camera']) for v in window]);
                if w['invited']:
                    owned=[v for v in window if v['owner']==start];
                    signed=next((v['tick'] for v in owned if np.max(np.abs(actions[v['tick']]-v['student']))>.002),None)
                    if signed is not None and flight['near_contact'] and signed*earlier.center.DT<flight['near_contact']['time'] and turn is not None:
                        keep=[v for v in owned if v['key'] is not None and v['phase']==-1 and v['tick']<=turn+.25]
                        if not any(v['tick']>=signed for v in keep):keep=[]
                elif phase not in self_phases and turn is not None:
                    under=[v for v in window if v['tick']<=turn+.25]
                    if not any(v['owner'] is not None for v in under):
                        keep=[v for v in under if v['key'] is not None and v['phase']==-1 and v['tick']>=turn-16.][::3]
                        if keep:self_phases.add(phase)
            for v in keep:new.append((v['key'],actions[v['tick'],:5]-np.asarray(v['plain'][:5]),i))
            led.update({mode+'/'+phase+'/delivered':bool(flight),mode+'/'+phase+'/paid':paid,mode+'/'+phase+'/answered':answered,
                        mode+'/'+phase+'/packets':bool(keep),mode+'/'+phase+'/labels':len(keep)})
            events.append(dict(**w,mode=mode,phase=phase,legal_delivery=bool(flight),paid=paid,answered=answered,
                               changed_control=signed,labels=len(keep)))
        book=earlier.physical.tally(dict(row,tt386={'readouts':{}}),'central');book.pop('exact_inputs');note.append(dict(id=i,actual=book,offers=events))
    out=ROOT/(scope+'-model.npz'); risk_path=ROOT/(scope+'-risk.json'); cred=ROOT/(scope+'-credit.json')
    N_data=len(new)
    if N_data:
        x,y,g=map(np.asarray,zip(*new,strict=True))
        with np.load(base) as f:arrays={k:np.concatenate((f[k],v)) for k,v in zip(('key','delta','groups'),(x,y,g),strict=True)}
        np.savez_compressed(out,**arrays)
    else:out=base
    risk=risk+observe_training(doc);_write(risk_path,risk)
    z=dict(protocol=_hash(PLAN),from_tape=_hash(src),from_model=_hash(base),to_model=str(out),to_model_sha256=_hash(out),
           new_labels=N_data,risk_receipt_sha256=_hash(risk_path),risk_support=len(risk),actual=note,tallies=dict(led))
    _write(cred,z);print('TT411 accrued',scope,N_data,dict(led),flush=True);return out,risk


def complete(train_only=False):
    seal();base=ENTRY;risk=[p for f in LABEL_SOURCES for p in observe_training(_read(f))]
    for stage in BLOCKS:
        d,path=exposure(stage,'teach',base,risk);base,risk=accrue(stage,d,path,base,risk)
    if not train_only:
        exposure('held','entry',ENTRY);exposure('held','final',base)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('phase',choices=('seal','train','all','entry','final'));s=p.parse_args().phase
    if s=='seal':seal()
    elif s=='entry':exposure('held','entry',ENTRY)
    elif s=='final':exposure('held','final',Path(_read(ROOT/(BLOCKS[-1]+'-credit.json'))['to_model']))
    else:complete(s=='train')
