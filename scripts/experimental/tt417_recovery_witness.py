"""Evaluate reached arm differences on factual paired TT417 recovery windows."""
from argparse import ArgumentParser
from collections import Counter

import numpy as np

from . import tt417_recovery_learning as t
from .tt4_transfer_trial import _read, _write, _hash


def inspect(stage,baseline,condition):
    keys=[t.ROOT/f'{stage}-{v}.json.gz' for v in (baseline,condition)]
    left,right=map(_read,keys)
    if left['cards']!=right['cards'] or len(left['rows'])!=len(left['cards']) or len(right['rows'])!=len(right['cards']):
        raise ValueError('Only complete unchanged native points are interpretable')
    output=[];modes=Counter()
    for a,b in zip(left['rows'],right['rows'],strict=True):
        p=t.next_receipt(a,b)
        if a['tt386']['candidate_rollouts'] or b['tt386']['candidate_rollouts'] or a['searches'] or b['searches']:
            raise ValueError('Near runtime planner entered')
        af,bf=[next((v for v in r['events'] if v['kind']=='legal_return' and v['side']==1),None) for r in (a,b)]
        expected=b['tt417']['windows'];target=b['tt386']['sensor'];control=a['tt386']['sensor'];q_gap=None;boundary=None;achieved=None
        if p['first_changed'] is not None:
            v=expected[0];j=int(v['end_exclusive']) if v['end_exclusive'] is not None else len(target)
            if a['actions'][:p['first_changed']]!=b['actions'][:p['first_changed']]:raise ValueError('Different near actions before the first authorized recovery window')
            if any(s[1] is not None and s[1][4]<-.9 for s in target[v['tick']:j]):raise ValueError('Recovery active into detected next approach')
            if 0<j<min(len(target),len(control)):
                q0,q1=(np.array(s[j][2]) for s in (control,target))
                q_gap=float(np.linalg.norm(q1-q0));boundary=j
                achieved=dict(encoder_rad=[q0.tolist(),q1.tolist()],rate_rad_s=[((q-np.array(s[j-1][2]))/t.DT).tolist()
                              for q,s in zip((q0,q1),(control,target),strict=True)],
                              camera=[control[j][1],target[j][1]])
        for window in expected:modes[window['mode']]+=1
        next_native=[r['placements']['delivered'][1] if p['second_present'][i] else None for i,r in enumerate((a,b))]
        last_native=[r['events'][-1] for r in (a,b)]
        output.append(dict(**p,opening_legal_event_same=(af==bf if p['opening_paid'][0] else None),first_recovery_release_tick=boundary,
                           encoder_gap_at_release_rad=q_gap,achieved_handoff=achieved,
                           next_native_offer=next_native,terminal_events=last_native,
                           later_kept_legal_rate=[r['score']['learner']-int(p['opening_paid'][k]) for k,r in enumerate((a,b))]))
    return dict(pinned_tapes={str(v):_hash(v) for v in keys},modes=dict(modes),points=output)


def report():
    d={r:inspect('practice','entry',r) for r in t.ROLES[1:]}
    d['held']=inspect('held','entry','learned')
    d['held_fixed']=inspect('held','entry','damp')
    _write(t.ROOT/'native-receipts.json',d)
    for k,v in d.items():
        p=v['points'];g=[a['encoder_gap_at_release_rad'] for a in p if a['encoder_gap_at_release_rad'] is not None]
        print(k,'exact second',Counter(tuple(a['paid']) for a in p if a['second_same']),
              'opening legal assertions',Counter(a['opening_legal_event_same'] for a in p),'encoder gap quantiles',
              np.quantile(g,[0,.50,1]).tolist() if g else None,'modes',v['modes'])
    docs,p,held=t.compare('held',('entry','learned','damp'))
    seal=_read(t.ROOT/'fixed-damp-assessment.json')
    if seal['held_plan_sha256']!=_hash(t.ROOT/'held-plan.json') or seal['protocol_sha256']!=_hash(t.PLAN):
        raise ValueError('Fixed comparator used a changed assessment')
    parity=[dict(id=a['shot']['id'],same=all(a[k]==b[k] for k in ('actions','events','placements','score')),
                 same_camera_joints=a['tt386']['sensor']==b['tt386']['sensor'])
            for a,b in zip(docs['learned']['rows'],docs['damp']['rows'],strict=True)]
    shift=(np.asarray(held['damp']['score'])-np.asarray(held['entry']['score']))[:,0]
    rng=np.random.default_rng(t.SEED+1)
    book=dict(registered=_hash(t.ROOT/'fixed-damp-assessment.json'),held={k:_hash(t.ROOT/f'held-{k}.json.gz') for k in docs},
              results=held,paired=p,contextual_vs_fixed=parity,delta=shift.tolist(),wins=int(sum(shift>0)),losses=int(sum(shift<0)),
              ties=int(sum(shift==0)),mean=float(shift.mean()),
              release_bootstrap95=np.quantile(rng.choice(shift,size=(10000,len(shift)),replace=True).mean(1),[.025,.975]).tolist())
    _write(t.ROOT/'fixed-damp-results.json',book)
    print('Fixed damp',held['damp']['total'],'exact contextual parity',sum(a['same'] and a['same_camera_joints'] for a in parity),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--play-damp',action='store_true');a=p.parse_args()
    if a.play_damp:t.play('held','damp')
    report()
