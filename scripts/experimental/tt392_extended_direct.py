"""Append mixed practical teacher experience to an unchanged search-free pupil."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt386_direct_rehearsal as direct, tt388_direct_transfer as held
from .tt381_joint_height_report import ledger, summary
from .tt386_opening_receipts import opening
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt392_mixed_demonstrations')
TEACHER=ROOT/'teacher.json.gz'
TEACHER_PLAN=ROOT/'teacher-plan.json'
PLAN=ROOT/'learner-protocol.json'
MODEL=ROOT/'learner-policy.npz'
LAW,G=direct.law,direct.G
HELD_BASE=Path('artifacts/tt389_actuator_delay/held-pupil-lag0.json.gz')
PANELS=('tt381','held')


def baseline(scope):return direct.ROOT/'mixed.json.gz' if scope=='tt381' else HELD_BASE


def archive_labels(d):
    """Same fitted state and two labels as TT386, now from actual new mixed paid footage."""
    rows=[]; intervals=set(); receipts=[]
    for c,r in zip(d['cards'],d['rows'],strict=True):
        p=r['tt392'];n=len(r['actions']);x=p['x'];q,ref,u=map(np.asarray,(p['q'],p['ref'],r['actions']));i=c['id']
        if (c['id']!=r['shot']['id'] or r.get('tt392_plan_sha256')!=_hash(TEACHER_PLAN) or
            not all(len(p[k])==n for k in ('x','q','ref','base')) or not(q.shape==ref.shape==u.shape==(n,6)) or
            any(a is not None and (len(a)!=6 or not np.all(np.isfinite(a))) for a in x) or
            not all(np.all(np.isfinite(a)) for a in (q,ref,u)) or
            not np.allclose(ref[1:,:5]-ref[:-1,:5],u[:-1,:5]*direct.STRIDE,rtol=0,atol=1e-10)):
            raise ValueError('Teacher public reference/sensor clocks do not match the actually issued commands')
        refs=np.vstack((ref,ref[-1]+u[-1]*direct.STRIDE))
        score=np.array([z['landing'] for z in r['score']['shots'] if z['side']==1]); last=0; near=False; count=Counter()
        for t,a in enumerate(x):
            if a is None:
                if t-last>9:near=False
                continue
            last=t
            if a[4]<-.9 and a[1]<-.65:near=True
            if a[4]>.9 and a[1]>.42:near=False
            if not (2<=t<n-1 and -1.79<a[1]<.26 and (a[4]<-.9 or near and a[4]>.9)):continue
            td=t*direct.DT; ar=int(np.searchsorted(score,td)); phase=-1 if a[4]<0 else 1
            delay=score[ar]-td if ar<len(score) else float('inf'); back=td-score[ar-1] if ar else float('inf')
            paid=(delay<=1.50) if phase==-1 else (delay<=1.35 or back<=.22)
            if not paid:continue
            h=direct.public_feature(a,q[t],ref[t],q[t-1],q[t-2],u[t-1]); y=np.r_[u[t,:5],refs[t+2,:5]]
            rows.append((h,y,i,phase));intervals.add((i,ar));count[str(phase)]+=1
        receipts.append(dict(id=i,controls=n,actual_own=r['score']['learner'],actual_far=r['score']['opponent'],new_labels=dict(count)))
    return rows,dict(scored_interval_labels=len(intervals),releases_with_labels=len({r[2] for r in rows}),
                     controls_with_labels=len(rows),per_release=receipts)


def checked():
    p=_read(PLAN)
    if p['policy_sha256']!=_hash(MODEL) or any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Changed frozen TT392 learner or source provenance')
    return p


def fit():
    if PLAN.exists():return checked()
    direct.checked();p=_read(TEACHER_PLAN);d=LAW.h.finished(TEACHER,LAW.N);fresh=held.assign()['decks'];
    if (not p['cards']==d['cards']==fresh['practice']['assessment'] or d['mode']!='frozen' or p['bank_sha256']!=d['carry_sha256'] or
        p['opponent_sha256']!=_hash(LAW.PLAN)):
        raise ValueError('Expected every immutable independent mixed teacher point and the same physical opponent')
    physical=summary([ledger(c,r) for c,r in zip(d['cards'],d['rows'],strict=True)])
    if any(r['tt381']['role']!='mixed' for r in d['rows']):raise ValueError('Teacher did not play under the mixed regime')
    with np.load(direct.POLICY) as old:before={k:old[k].copy() for k in old.files}
    use={c['id'] for q in (LAW.seal()['full_active'],fresh['held']) for c in q['assessment']}|set(before['groups'].tolist())
    if len({c['id'] for c in d['cards']})!=LAW.N or any(c['id'] in use for c in d['cards']) or list(before['home'])!=d['ready']:
        raise ValueError('Teacher course and the pupils must not share held starts or altered body rig')
    rows,info=archive_labels(d); X,Y,I,P=map(np.asarray,zip(*rows,strict=True));extra=dict(features=X,labels=Y,groups=I,phase=P)
    np.savez_compressed(MODEL,**{k:np.concatenate((v,extra[k])) if k in extra else v for k,v in before.items()})
    pinfiles=[Path(__file__),Path(direct.__file__),TEACHER_PLAN,TEACHER,G.weights(TEACHER),LAW.PLAN,LAW.ROOT/'active-plan.json',
              direct.POLICY,direct.PLAN,held.PLAN,*[baseline(s) for s in PANELS]]
    q=dict(schema='tt392-mixed-only-expanded-frozen-direct-demos-v1',pins={str(f):_hash(f) for f in pinfiles},
           policy_sha256=_hash(MODEL),old_policy_sha256=_hash(direct.POLICY),old_rows=len(before['groups']),
           extended_rows=len(before['groups'])+len(I),source=info,source_physical=physical,
           action_contract='Use TT386 byte-identical one-step local ridge class and all original training rows with equal original '
                           'weight rules. Append only real synchronized paid camera/encoder/issued reference windows. Use no '
                           'teacher base vectors at runtime or as labels. Previous command only; no search, rollout or playback.',
           comparison='Run both entire eight-game TT381 and independent TT388 mixed panels, irrespective of either result. '
                      'Exact native receipts vs the existing TT386 nominal control in each; held TT389 lag0 is original policy, '
                      'with delay adapter proved not to alter any control. No new tuning or policy updates.')
    _write(PLAN,q);print('TT392 kept original',q['old_rows'],'appended',len(I),'from',info['releases_with_labels'],
                          'teacher scores',physical['own'],'new policy',q['policy_sha256'],flush=True);return q


def run(scope):
    p=checked();reader=direct.Direct(MODEL);dest=ROOT/f'learner-{scope}.json.gz';orig=baseline(scope)
    if dest.exists() and any(r['tt386']['policy_sha256']!=p['policy_sha256'] for r in _read(dest)['rows']):
        raise ValueError('Cannot resume another learned bank')
    with (held.assignment('held') if scope=='held' else nullcontext(),patch.object(G.MP,'DeepField',lambda *a,**k:None),
          patch.object(G,'ContinuePlayer',direct.Checkpoint),patch.object(G.MP,'play',direct.play(reader))):
        stats=direct.benchmark.play(LAW.SOURCE,dest,'mixed')
    a,b=map(_read,(orig,dest));old=summary([ledger(c,r) for c,r in zip(a['cards'],a['rows'],strict=True)]);exact=[]
    if a['cards']!=b['cards'] or len(a['cards'])!=LAW.N or a['plan_sha256']!=b['plan_sha256']:
        raise ValueError('Held physical assignments differ')
    look={}
    for x,y in zip(a['rows'],b['rows'],strict=True):
        for r,expected in ((x,p['old_policy_sha256']),(y,p['policy_sha256'])):
            v=r['tt386'];delay=r.get('tt389')
            if (v['policy_sha256']!=expected or v['runtime_training_only_observer'] or v['candidate_rollouts'] or r['searches']
                or delay and (delay['delay_s'] or delay['changed'])):raise ValueError('A teacher or altered body leaked into deployment')
        def facts(r):
            traces={q['leg']:q['tt381']['actual_arrival_sha256'] for q in r['tt278']};offers=r['placements']['delivered']
            return {(q['leg'],traces[q['leg']]):dict(touched=q['near_contact'] is not None,paid=bool(q['near_landed']),
                                                   powered=bool(q['near_landed'] and any(z['leg']==q['leg']+1 for z in offers))) for q in offers}
        v,w=facts(x),facts(y);key=y['shot']['id'];
        exact.extend(dict(id=key,leg=k[0],incoming=k[1],before=v[k],after=w[k]) for k in sorted(v.keys()&w.keys()))
        look[str(key)]=dict(before=opening(x),after=opening(y),policy_cpu_s=y['tt386']['decisions_after_camera_cpu_s'])
    delta=np.array(stats['own'])-old['own'];d=dict(delta=delta.tolist(),wins=int(sum(delta>0)),losses=int(sum(delta<0)),ties=int(sum(delta==0)))
    o=dict(protocol_sha256=_hash(PLAN),original_sha256=_hash(orig),enriched_sha256=_hash(dest),baseline=old,enriched=stats,
           paired=d,exact_physical_receipts=exact,opening_details=look)
    _write(ROOT/f'learner-{scope}-results.json',o)
    print('TT392',scope,[old['own'],old['median'],old['at_least_five']],
          [stats['own'],stats['median'],stats['at_least_five']],d,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('fit',*PANELS));phase=parser.parse_args().stage
    fit() if phase=='fit' else run(phase)
