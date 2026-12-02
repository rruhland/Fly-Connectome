"""Keep physical coverage, shared receipts and typical points separate."""
from collections import Counter

import numpy as np

from . import tt406_wide_handoff as t
from .tt399_central_report import tally
from .tt4_transfer_trial import _hash,_read,_write


def coverage(receipts):
    output=Counter()
    for r in receipts:
        line=r.get('receive_line')
        if not line:continue
        x,z=np.asarray(line['xyz'])[[0,2]]
        wing='left' if x<-.20 else 'right' if x>.20 else 'middle'
        height='low' if z<1. else 'high' if z>=1.20 else 'ordinary'
        output[wing+'_offers']+=1;output[wing+'_paid']+=r['grade']=='paid'
        output[height+'_offers']+=1;output[height+'_paid']+=r['grade']=='paid'
        output[wing+'_'+height+'_offers']+=1;output[wing+'_'+height+'_paid']+=r['grade']=='paid'
    return dict(output)


def read(stage,role,p):
    f=t.ROOT/f'{stage}-{role}.json.gz';d=t.L.h.finished(f,t.N[stage])
    if d['cards']!=p['decks'][stage]['assessment']:
        raise ValueError('Different unopened physical offers')
    if role=='grafted' or stage!='practice':
        if any(r['searches'] or r['tt386']['candidate_rollouts'] or r['tt386']['runtime_training_only_observer'] for r in d['rows']):
            raise ValueError('Teacher or nominal search entered a held full point')
    y=[]
    for r in d['rows']:
        if role=='teach':r=dict(r,tt386={'readouts':{'training_only_teacher':len(r['tt406']['attempts'])}})
        y.append(tally(r,'central' if stage=='central' else 'wide'))
    flight=[v.pop('exact_inputs') for v in y]
    count=Counter()
    for v in y:count.update(v['counts'])
    yes=np.asarray([v['return_count'] for v in y])
    out=dict(source=str(f),sha256=_hash(f),own= yes[:,0].tolist(),far=yes[:,1].tolist(),
             total=yes.sum(0).tolist(),median=float(np.median(yes[:,0])),at_least_five=int(sum(yes[:,0]>=5)),
             at_least_fifteen=int(sum(yes[:,0]>=15)),natural_stops=dict(Counter(v['outcome'] for v in y)),
             point_native_seconds=sum(v['time_s'] for v in y),process_s=sum(r['runtime_cpu_s'] for r in d['rows']),
             point_grades=y,actual_grade_totals=dict(count),
             measured_width_and_height_at_common_line=coverage([v for z in y for v in z['tape_receipts']]))
    return out,flight,d


def compare(stage,target,p):
    before,old,raw_tape=read(stage,'base',p);after,new,updated_tape=read(stage,target,p)
    paired=[]
    for c,a,b in zip(p['decks'][stage]['assessment'],old,new,strict=True):
        for k in sorted(a.keys()&b.keys()):
            paired.append(dict(release=c['id'],leg=k[0],same_arrival=k[1],original=a[k]['grade'],updated=b[k]['grade'],
                               base_answer=a[k]['powered_answer'],updated_answer=b[k]['powered_answer'],
                               path=a[k]['receive_line'],touch_before=a[k]['contact_center'],touch_after=b[k]['contact_center']))
    delta=np.asarray(after['own'])-before['own']
    movement=[]
    for a,b in zip(raw_tape['rows'],updated_tape['rows'],strict=True):
        m=min(len(a['actions']),len(b['actions']))
        n=np.asarray(a['actions'][:m]);r=np.asarray(b['actions'][:m])
        diff=np.max(np.abs(n-r),axis=1) if m else np.zeros(0)
        touched=np.flatnonzero(diff>1e-8)
        movement.append(dict(release=a['shot']['id'],first_changed_control=None if not len(touched) else int(touched[0]),
                             controls_changed_at_one_e_minus_eight=len(touched),controls_changed_gt_dot02=int(sum(diff>.02)),
                             max_abs_control_diff=float(diff.max(initial=0.)),overlapping_controls=m))
    narrow=dict(base=before,grafted=after,actual_exact_receipts=paired,actual_commands=movement,
                gain=t.G.paired_delta(delta.tolist()),
                exact_powered_saves=[x for x in paired if not x['base_answer'] and x['updated_answer']],
                exact_powered_losses=[x for x in paired if x['base_answer'] and not x['updated_answer']])
    print('TT406',stage,'own/far',before['total'],after['total'],'median',before['median'],after['median'],
          'gain',delta.tolist(), 'earned exact',[(x['release'],x['leg']) for x in narrow['exact_powered_saves']],
          'loss',[(x['release'],x['leg']) for x in narrow['exact_powered_losses']],flush=True)
    return narrow


def run():
    p=t.seal();f=t.fit()
    r=dict(protocol=_hash(t.PLAN),fit=_hash(t.FIT),practice=compare('practice','teach',p),fresh={})
    if f['advance']:
        r['fresh']={k:compare(k,'grafted',p) for k in ('central','wide')}
    else:r['fresh']='Unopened: not enough actual paid broad correction experience'
    _write(t.ROOT/'results.json',r)


if __name__=='__main__':run()
