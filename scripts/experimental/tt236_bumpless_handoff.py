"""Preserve only the already attained preparation during uncertain handoff."""
import argparse
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt232_early_flow as prep
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows

ROOT=Path('artifacts/tt236_bumpless_handoff')
AUDIT=ROOT/'source-handoff.json'
PLAN=ROOT/'protocol.json'
OUT=ROOT/'bridge.json.gz'
MAX_GAP=8
Raw=prep.Flow


class Inward:
    """First distinct two-fit agreement. Use the published TT121 screen."""
    def __init__(self):
        self.latest=None
        self.first=None
        self.agreed=None

    def update(self,t,x,stamp):
        if self.agreed is not None:
            return True
        if x is None or stamp is None or not 0.<=t*prep.DT-stamp<.085 or x[4]>=-1.30:
            return False
        if self.first is None:
            self.first=t
        last=self.latest
        if last is not None and last[0]>=stamp:
            return False
        self.latest=(stamp,np.array(x[3:6]))
        if last is not None and stamp-last[0]<=.089 and np.linalg.norm(x[3:6]-last[1])<1.45:
            self.agreed=t
        return self.agreed is not None


class Bridge(Raw):
    def __init__(self,direction,amplitude,home):
        super().__init__(direction,amplitude,home)
        self.unit=self.d/np.linalg.norm(self.d)
        self.inward=Inward()
        self.gap_done=False

    def step(self,t,x,stamp,q,ref,ordinary,leased):
        trusted=self.inward.update(t,x,stamp)
        wish=super().step(t,x,stamp,q,ref,ordinary,leased)
        if not self.receipts or self.gap_done:
            return wish
        rec=self.receipts[0]
        stop=rec['handoff']
        if stop is None:
            return wish
        gap=rec.setdefault('bridge',dict(old_handoff=t,changes=[],released=None))
        age=t-gap['old_handoff']
        cause=('lease' if leased else 'two_fit' if trusted else
               'entered_receiving_half' if x is not None and x[4]<-.9 and x[1]<0. else
               'deadline' if age>=MAX_GAP else None)
        if cause:
            gap['released']=dict(tick=t,reason=cause,first_inward=self.inward.first,q=q.tolist(),ref=ref.tolist())
            self.gap_done=True
            return wish
        # Project onto the non-reversal half-space about the current
        # reference. Do not command a new fixed posture, maintain velocity,
        # extend the early flow, or affect orthogonal joints.
        dot=float((wish[:5]-ref[:5])@self.unit)
        if dot>=0:
            return wish
        result=wish.copy()
        result[:5]-=dot*self.unit
        gap['changes'].append(dict(tick=t,removed_mode_rad=dot,q=q.tolist(),ref=ref.tolist(),
                                   ordinary=wish.tolist(),projected=result.tolist()))
        return result


def record_source(r,home,unit,field):
    stock,flow=r['stock'],r['flow']
    hand=flow['prep'][0]['handoff']['tick']
    search=stock['row']['searches'][0]['tick']
    g=Inward()
    evidence=[]
    seen=False
    for v,a in zip(flow['trace'],stock['trace']):
        t,x,stamp=v['t'],prep.normalize(np.asarray(v['pv'])) if v['pv'] is not None else None,v['stamp']
        x=None if x is None else np.asarray(x)
        credible=g.update(t,x,stamp)
        if x is not None and x[4]<-.9 and x[1]<-.90:
            seen=True
        if t<hand:
            continue
        normal=np.asarray(v['ordinary'])
        issued=np.asarray(v['ref'])
        q=np.asarray(v['q'])
        goal,conf=(None,0.)
        attempted=x is not None and (x[4]<-.9 or (seen and x[1]<.50))
        if attempted:
            goal,conf=field.get(x,q)
        raw=home if goal is None else home+conf*(goal-home)
        tag=('valid_lease' if v['leased'] else
             'temporal' if not np.allclose(raw,normal,atol=1e-11,rtol=0.) else
             'no_inbound_fallback' if not attempted else
             'no_field_support' if goal is None else
             'confidence_blend' if conf<1. else 'full_confidence_field')
        evidence.append(dict(tick=t,actor_mode=tag,confidence=conf,credible=credible,
            issued_ref_mode=float((issued[:5]-home[:5])@unit),
            requested_goal_mode=float((normal[:5]-home[:5])@unit),
            applied_rate_mode=float(np.asarray(flow['row']['actions'][t])[:5]@unit),
            physical_mode_difference=float((q[:5]-np.asarray(a['q'])[:5])@unit)))
        if credible:
            break
    if not evidence or evidence[0]['tick']!=hand or g.agreed is None:
        raise ValueError('Archived common actions did not expose a measurable handoff gap')
    return dict(id=r['case']['id'],hand=hand,agree=g.agreed,ordinary_search=search,
                initial_native_mode=evidence[0]['physical_mode_difference'],
                confirmed_native_mode=evidence[-1]['physical_mode_difference'],
                directions=Counter(v['actor_mode'] for v in evidence[:-1] if v['applied_rate_mode']<-.01),
                gap_controls=g.agreed-hand,precise_ticks=evidence)


def audit():
    source=_read(prep.OUT); parent=_read(prep.PLAN)
    if not source['complete'] or source['protocol']!=_hash(prep.PLAN):
        raise ValueError('The six source handoff contrasts must be complete')
    direction=np.asarray(parent['mode']['mode'])
    with np.load(prep.MP.BANK) as z:
        field=prep.MP.DeepField(z,'local')
    rows=[record_source(r,np.asarray(parent['ready']),direction/np.linalg.norm(direction),field)
          for r in source['rows']]
    out=dict(source=_hash(prep.OUT),protocol=_hash(prep.PLAN),rows=rows,
             concrete_gap=all(r['gap_controls']>=3 and r['agree']<r['ordinary_search']
                              and r['initial_native_mode']-.085>r['confirmed_native_mode']
                              and not r['directions'].get('valid_lease') for r in rows))
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(AUDIT,out)
    print([(v['id'],v['gap_controls'],v['directions']) for v in rows],flush=True)
    return out


def seal():
    seen=_read(AUDIT)
    if not seen['concrete_gap'] or seen['source']!=_hash(prep.OUT):
        raise ValueError('No repeatable sub-search motion reversal in a causal observation gap')
    parent=_read(prep.PLAN)
    p=dict(schema='tt236-actual-preparation-observation-gap-v1',
           inputs={str(f):_hash(f) for f in (AUDIT,prep.PLAN,prep.OUT,Path(__file__),Path(prep.__file__))},
           cases=parent['development'],deadline_controls=MAX_GAP,
           method='Repeat the full original centered TT232 course preparation and cloned frozen late controller. '
                  'The earlier stock and originally unbridged closed-loop baselines are committed. Through the '
                  'first changed command both actual new public state and original physical prefix must be identical. '
                  'After original prep hands off, remove only negative requested progress along that direction with '
                  'respect to the current logical issued reference. Preserve orthogonal commands. Never hold or create '
                  'a coordinate target after two fresh agreeing inbound estimates, absolute midline, ordinary plan '
                  'lease or eight ordinary ticks. Use ordinary native outcome, powered reply and full CAD. Do not '
                  'use exact truth, goal or draw for control. No tuner, no replacement retries, no broad course.',
           qualification='Relative to both regular stock and the exact issued TT232 early control: at least two '
                         'separate matched weak misses must become legal and truly answered. No regular guards '
                         'may lose paid/answered hit, and material reached difference must persist into search. '
                         'Even if the target is met, obtain an independent replay before proposing held work.')
    if PLAN.exists() and p!=_read(PLAN):
        raise ValueError('Do not change the completed docket')
    if not PLAN.exists():
        _write(PLAN,p)


def classify(z,former,now,audit):
    cur=now['row']; old=former['flow']['row']
    change=next((t for t,(u,v) in enumerate(zip(old['actions'],cur['actions'])) if u!=v),None)
    rec=now['prep'][0]['bridge']
    if change is None or change!=rec['changes'][0]['tick'] or change!=audit['hand']:
        raise ValueError('The intended observation-gap command did not change at exact handoff')
    if now['trace'][:change+1]!=former['flow']['trace'][:change+1]:
        raise ValueError('Stock optical, encoder or search/RNG parity was lost before the handoff')
    a=[v for v in old['events'] if v['step']<=change]
    b=[v for v in cur['events'] if v['step']<=change]
    if digest_json(a)!=digest_json(b):
        raise ValueError('Native event prefix changed through the handoff')
    original,r=(v['placements']['delivered'][0] for v in (old,cur))
    physics=('far_contact','near_bounce','receive_line')
    if any(digest_json(original[k])!=digest_json(r[k]) for k in physics):
        raise ValueError('Not the same native incoming offer')
    if cur['placements']['requested'][:1]!=old['placements']['requested'][:1]:
        raise ValueError('Ordinary opponent law or original draw differed')
    paid=bool(r['near_landed'])
    answered=len(cur['placements']['delivered'])>1 and paid
    start=audit['agree'];search=audit['ordinary_search']
    maxdifference=lambda t: float(np.max(abs(np.asarray(former['flow']['trace'][t]['q'])-np.asarray(now['trace'][t]['q']))))
    guard=former['pair']
    return dict(release=z['id'],role=z['role'],paid=guard['paid']+[paid],answered=guard['answered']+[answered],
                changed_tick=change,release_gap=rec['released'],n_reversed=len(rec['changes']),
                saved_encoder_at_old_trust_rad=maxdifference(start),saved_encoder_at_stock_first_search_rad=maxdifference(search),
                touches=[x[:1] for x in guard['contacts']]+[now['contacts'][:1]],
                same_actual_input=True,departure=next((e['velocity'] for e in cur['events']
                  if e.get('collider')=='learner_racket' and e['kind']=='separation'),None))


def run():
    p=_read(PLAN); parent=_read(prep.PLAN)
    if any(_hash(Path(path))!=h for path,h in p['inputs'].items()):
        raise ValueError('A sealed intervention, original physical control or public actor changed')
    for path,h in parent['sources'].items():
        if _hash(Path(path))!=h:
            raise ValueError('Frozen ordinary bank or underlying actor source changed')
    first=_read(prep.OUT)
    sources=_read(prep.SOURCE)
    profile=_read(AUDIT)
    out=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False,cpu_s=0.)
    if out['protocol']!=_hash(PLAN) or out['complete']:
        raise ValueError('No changed or repeat-selected complete docket')
    begin=process_time(); prior=out['cpu_s']
    bank=load_rows(prep.SOURCE)
    with np.load(prep.native.weights(prep.SOURCE)) as f:
        serial=int(f['serial'])
    labels=(_read(prep.learned.transfer.CACHE)+prep.learned.base.examples(sources['rows']))[-prep.learned.base.CAPACITY:]
    if digest_json(labels)!=parent['labels']:
        raise ValueError('Exact learned reuse outcome history changed')
    ready=parent['ready']; m=prep.MP
    excluded={v['id'] for v in parent['development']+parent['held']}
    with np.load(m.BANK) as z:
        field=m.DeepField(z,'local')
    with prep.native.enabled(),m.centered(ready),patch.object(prep,'Flow',Bridge):
        a=m.arena();res=m.resources(a);cad=m.arena(width=64,height=48,detail='cad')
        guard=prep.native.GripClearance(cad.model,stock=True)
        try:
            for j,case in enumerate(p['cases']):
                if j<len(out['rows']):continue
                k=case['i']; card=sources['cards'][k]; r=sources['rows'][k]
                data=prep.branch(a,res,field,guard,ready,card,parent['mode']['mode'],r['shot'],bank,serial,labels,
                                 excluded,parent['reference_amplitude'])
                if data['row']['memory']['before']!=parent['model']:
                    raise ValueError('Wrong shared frozen motor bank')
                result=classify(case,first['rows'][j],data,profile['rows'][j])
                out['rows'].append(dict(result=result,actual=data))
                out['cpu_s']=prior+process_time()-begin
                _write(OUT,out)
                print('TT236',result,flush=True)
        finally:
            res[0].close();a.close();cad.close()
    outcomes=[v['result'] for v in out['rows']]
    gains=[r['release'] for r in outcomes if r['paid']==[False,False,True] and r['answered'][-1]]
    losses=[r['release'] for r in outcomes if r['role']=='routine' and (not r['paid'][-1] or not r['answered'][-1])]
    out.update(complete=True,gains=gains,losses=losses,
               qualified=len(gains)>=2 and not losses
                         and sum(r['saved_encoder_at_stock_first_search_rad']>.04 for r in outcomes)>=2)
    _write(OUT,out)


if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('stage',choices=['audit','seal','run'])
    globals()[q.parse_args().stage]()
