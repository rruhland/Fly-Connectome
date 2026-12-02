"""Compare actual direct games to the published raw and supervised direct controls."""
from collections import Counter
from pathlib import Path

from . import tt391_residual_direct as t
from . import tt381_joint_height_report as height
from .tt356_surprise_report import first_diff
from .tt4_transfer_trial import _hash,_read,_write

DELAY=Path('artifacts/tt389_actuator_delay')
OLD=Path('artifacts/tt387_on_policy_direct')


def paths(role):
    v=t.transfer.ROOT
    if role=='tt381':
        return {'raw':v/'tt381-raw-mixed.json.gz','initial_direct':t.original.ROOT/'mixed.json.gz',
                'aggregated_direct':OLD/'mixed.json.gz','planner':t.law.ROOT/'mixed.json.gz',
                'residual':t.ROOT/'tt381-mixed.json.gz'}
    return {'raw':v/'held-raw-mixed.json.gz','initial_direct':DELAY/'held-pupil-lag0.json.gz',
            'aggregated_direct':DELAY/'held-corrected-lag0.json.gz','planner':v/'held-baseline-mixed.json.gz',
            'residual':t.ROOT/'held-mixed.json.gz'}


def paired(base,test):
    out=[];grades=Counter();p=[]
    for c,a,b in zip(base['cards'],base['rows'],test['rows'],strict=True):
        diff=first_diff(a,b); aa=a['placements']['delivered'];bb=b['placements']['delivered']; exact=[]
        old={(x['leg'],t.law.h.arrival(a['events'],x)):x for x in aa}
        for y in bb:
            j=y['leg']; ident=t.law.h.arrival(b['events'],y);x=old.get((j,ident))
            if x is None:continue
            pay=[v['near_landed'] for v in (x,y)]; both=[q and any(k['leg']==j+1 for k in z) for q,z in zip(pay,(aa,bb),strict=True)]
            strict=diff is None or diff>=y['far_contact']['step']
            record=dict(leg=j,input_hash=ident,strict_pre_strike_commands=strict, paid=pay,paid_and_answered=both,
                        contact_center=[(z['near_contact'] or {}).get('ball') for z in (x,y)])
            if strict:grades[''.join(str(int(z)) for z in pay)]+=1
            exact.append(record)
        v=[r['score']['learner'] for r in (a,b)];p.append(v[1]-v[0]);out.append(dict(id=c['id'],own=v,first_changed=diff,receipts=exact))
    return dict(pairs=out,gains=t.G.paired_delta(p),strict_pay_transitions=dict(grades),
                exact_opening_gains_powered=[s['id'] for s in out for q in s['receipts'] if q['leg']==0 and
                                              q['strict_pre_strike_commands'] and not q['paid'][0] and q['paid_and_answered'][1]])


def run():
    p=t.seal();sides={};seals={}
    for role in t.ROLES:
        files=paths(role);ds={};hs={}; stats={}
        for k,f in files.items():
            d=t.law.h.finished(f,t.law.N);ds[k]=d;hs[str(f)]=_hash(f)
            if 'tt389' in d['rows'][0] and any(r['tt389']['delay_s']!=0 for r in d['rows']):
                raise ValueError('Use only direct no-added-delay controls for this experiment')
            stats[k]=height.summary([height.ledger(c,r) for c,r in zip(d['cards'],d['rows'],strict=True)])
        if any(d['cards']!=ds['residual']['cards'] for d in ds.values()):raise ValueError('Mismatched full-point assignment')
        meter=[]
        for r in ds['residual']['rows']:
            v=r['tt386'];actual=v['controls'];d=v['readouts']
            if (v['policy_sha256']!=p['policy_sha256'] or v['candidate_rollouts'] or v['runtime_training_only_observer'] or
                r['searches'] or r['planner'] or actual!=d.get('visible',0)+d.get('raw_unseen',0)):
                raise ValueError('The candidate did not issue one search-free command each tick')
            meter.append(dict(id=r['shot']['id'],mode_counts=d,cpu_s=v['decisions_after_camera_cpu_s'],controls=actual))
        sides[role]=dict(stats=stats,residual_vs={k:paired(d,ds['residual']) for k,d in ds.items() if k!='residual'},
                         actual_near_readout=meter)
        seals.update(hs)
        for k,v in stats.items():print('TT391',role,k,v['own'],v['far'],v['total'],v['median'],v['at_least_five'],flush=True)
    _write(t.ROOT/'results.json',dict(protocol=_hash(t.PLAN),complete=True,roles=sides,comparators=seals))
    return sides


if __name__=='__main__':run()
