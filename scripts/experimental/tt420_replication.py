"""Replicate the same support-first readout on 24 new requested-lateral-balanced full points."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt420_supported_goal as previous, tt420_autonomous_rate as original
from .tt381_joint_height_report import ledger,summary
from .tt391_residual_report import paired
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=original.ROOT/'replication'
PLAN=ROOT/'protocol.json'
N=24
SEED=420441203
POOL_DRAWN=120
L,G,MP=original.L,original.G,original.MP
old,repair=original.old,original.repair


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
            raise ValueError('Changed readout, comparison or rosters')
        return p
    alt=previous.seal();oldp=original.seal();est=previous.ROOT/'results.json'
    if not est.exists() or not (original.ROOT/'README.md').exists():
        raise ValueError('Archive the full 12-way comparison before enrolling this replication')
    ref=L.h.old.base.low.pool;raw=ref.measured_launches(G.FEEDS)
    _,_,seeds,denied,limits,_=ref.reference.candidate_pool()
    for f in G.manifests(before=424):
        for q in G.fresh.records(_read(f)):
            i=q.get('id',q.get('release'))
            if isinstance(i,int):denied.add(i)
            seeds.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    for a in (alt,oldp):
        denied.update(c['id'] for c in a['decks']['wide']['assessment'])
        seeds.update(c[k] for c in a['decks']['wide']['assessment'] for k in ('seed','reply_seed'))
    h=lambda i:digest_json({k:v for k,v in ref.rotate(raw[i]).items() if k!='id'})
    fingerprints={h(i) for i in denied if i in raw}
    pool=[]
    for i in sorted(ref.eligible(raw,denied,limits)):
        if i%16!=5 or h(i) in fingerprints:continue
        pool.append(i);fingerprints.add(h(i))
    rng=np.random.default_rng(SEED)
    def seed():
        while (v:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(v);return v
    subset=rng.choice(pool,size=POOL_DRAWN,replace=False).tolist()
    candidates=[dict(ref.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(subset)]
    cxs=sorted([(float(L.OP.draw(c,0)[0]),c) for c in candidates],key=lambda a:a[0])
    choice=[];metadata={};groups=[]
    for label,ind in enumerate(np.array_split(np.arange(len(cxs)),4),1):
        groups.append([float(cxs[ind[0]][0]),float(cxs[ind[-1]][0])])
        for j in rng.choice(ind,N//4,replace=False):
            x,c=cxs[j];choice.append(c);metadata[str(c['id'])]=dict(requested_x=x,quartile=label,fingerprint=h(c['id']))
    rng.shuffle(choice)
    cards=[dict(c,index=j) for j,c in enumerate(choice)]
    # Absolute index is a documented label only for this stock randomized profile.
    if any(L.OP.draw(c,0)[0]!=metadata[str(c['id'])]['requested_x'] for c in cards):
        raise ValueError('Opponent seed had accidental dependence on study index')
    d=dict(assessment=cards,shots={str(c['id']):ref.rotate(raw[c['id']]) for c in cards},cap=G.CAP)
    files=[Path(__file__).resolve().relative_to(Path.cwd()),Path(previous.__file__),previous.PLAN,est,
           original.PLAN,original.BASE,repair.MODEL,old.MODEL,original.SOURCE,G.weights(original.SOURCE),L.PLAN,G.FEEDS]
    p=dict(schema='tt420-preregistered-support-first-recheck',decks={'wide':d},allocated=metadata,
           pins={str(x):_hash(x) for x in files},seed=SEED,actual_pool=len(pool),candidate_count=POOL_DRAWN,
           quartile_ranges_requested_x=groups,
           design='Repeat the exact previously tested support-first motor readout versus unchanged TT412 on 24 new matches. '
                  'Sample fresh physical measured releases with one new independent seed pair each. Stratify on the original '
                  'opponent policy’s first requested x, six per quartile of the independent 120 candidate invitations. '
                  'Do not condition on actual delivery or achieved width; physical score on all points remains decisive. '
                  'Report actual receive-line width separately. Same working TT381 opponent and no active near teacher, goal input, '
                  'new weights, plans/candidate rollouts or outcome-dependent choice.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT420 replication sealed',[(c['id'],metadata[str(c['id'])]['quartile']) for c in cards],groups,flush=True)
    return p


@contextmanager
def assigned(p):
    deck=p['decks']['wide'];folder=ROOT/'active';folder.mkdir(exist_ok=True,parents=True)
    s=folder/'active-plan.json'
    if not s.exists():_write(s,deck)
    elif _read(s)!=deck:raise ValueError('Changed target-quartile held matches')
    with patch.object(L,'ROOT',folder),patch.object(L,'N',N),patch.object(L,'seal',lambda:dict(full_active=deck)):
        yield


def run(role):
    p=seal();actor=old.Probe()
    if role=='support-first':
        with np.load(repair.MODEL) as f,np.load(old.MODEL) as h:actor=previous.SupportFirst(dict(f),dict(h))
    runner=original.old_study.direct_center.center.direct;dst=ROOT/f'{role}.json.gz'
    if dst.exists() and any(r['tt386']['policy_sha256']!=actor.policy_hash for r in _read(dst)['rows']):
        raise ValueError('Cannot append changed direct actor')
    def act(*a,**k):
        row=runner.play(actor)(*a,**k)
        row['tt420']=dict(protocol_sha256=_hash(PLAN),public_goal_choice=actor.trace if role!='base' else [],scope=role)
        return row
    with (assigned(p),patch.object(MP,'play',act),patch.object(MP,'DeepField',lambda *a,**k:None),
          patch.object(G,'ContinuePlayer',runner.Checkpoint)):
        runner.benchmark.play(original.SOURCE,dst,'mixed')


def report():
    p=seal();metrics={};raw={};sides={};meters={};sources={}
    for role in ('base','support-first'):
        path=ROOT/f'{role}.json.gz';d=L.h.finished(path,N);raw[role]=d;sources[str(path)]=_hash(path)
        if d['cards']!=p['decks']['wide']['assessment'] or any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts']
              or r['tt386']['runtime_training_only_observer'] or r['tt420']['protocol_sha256']!=_hash(PLAN) for r in d['rows']):
            raise ValueError('Assessed exact sequence no longer matches the sealed physical state')
        q={}
        metrics[role]=summary([ledger(c,r) for c,r in zip(d['cards'],d['rows'],strict=True)])
        m=Counter();active=[]
        for c,r in zip(d['cards'],d['rows'],strict=True):
            x=p['allocated'][str(c['id'])];requested=r['placements']['requested'][0]['target'][0]
            if requested!=x['requested_x']:raise ValueError('Actual physical opponent did not use the sealed intended x')
            b=next((o for o in r['placements']['delivered'] if o['leg']==0),None)
            raw_x=None if b is None or b['receive_line'] is None else b['receive_line']['xyz'][0]
            q.setdefault(str(x['quartile']),[]).append(dict(id=c['id'],requested_x=requested,actual_receive_line_x=raw_x,
                         own=r['score']['learner'],far=r['score']['opponent'],paid_opening=bool(b and b['near_landed'])))
            m.update(r['tt386']['readouts']);active.append(dict(id=c['id'],goals=r['tt420']['public_goal_choice'],
                                     p95_cpu_s=None if r['tt386']['decisions_after_camera_cpu_s'] is None else r['tt386']['decisions_after_camera_cpu_s'][1]))
        sides[role]=q;meters[role]=dict(total=m,points=active)
    pair=paired(raw['base'],raw['support-first'])
    m=[]
    for a,b in zip(raw['base']['rows'],raw['support-first']['rows'],strict=True):
        n=min(len(a['actions']),len(b['actions'])); diff=np.max(np.abs(np.asarray(a['actions'][:n])-b['actions'][:n]),axis=1) if n else np.zeros(0)
        m.append(dict(id=b['shot']['id'],signed_actual_clocks_gt_dot02=int(sum(diff>.02)),
                      first_changed_gt_dot02=int(np.flatnonzero(diff>.02)[0]) if np.any(diff>.02) else None))
    out=dict(protocol_sha256=_hash(PLAN),sources=sources,physical=metrics,by_nominal_quartile=sides,
             autonomous_action_and_goal_meters=meters,exact_pair=pair,signed_actual=m)
    _write(ROOT/'results.json',out)
    print('TT420 replication',[(k,z['total'],z['median'],z['own']) for k,z in metrics.items()],
          pair['gains'],pair['strict_pay_transitions'],pair['exact_opening_gains_powered'],flush=True)
    return out


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('role',choices=('seal','base','support-first','report'));k=ap.parse_args().role
    if k=='seal':seal()
    elif k=='report':report()
    else:run(k)
