"""Compare the one support-first alternative on all its new actual full games."""
from collections import Counter

import numpy as np

from . import tt420_supported_goal as t
from .tt381_joint_height_report import ledger,summary
from .tt391_residual_report import paired
from .tt4_transfer_trial import _hash,_write


def report():
    p=t.seal();raw={};metrics={};sensors={};pins={}
    for role in t.MODES:
        path=t.ROOT/f'{role}.json.gz';d=t.L.h.finished(path,t.N);raw[role]=d;pins[str(path)]=_hash(path)
        if d['cards']!=p['decks']['wide']['assessment'] or any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts']
                or r['tt386']['runtime_training_only_observer'] or r['tt420']['protocol_sha256']!=_hash(t.PLAN)
                for r in d['rows']):
            raise ValueError('Changed native deck or a supposedly direct actor')
        metrics[role]=summary([ledger(c,r) for c,r in zip(d['cards'],d['rows'],strict=True)])
        meta=[];c=Counter()
        for b,r in zip(raw['base']['rows'],d['rows'],strict=True):
            n=min(len(r['actions']),len(b['actions']))
            delta=np.max(np.abs(np.asarray(r['actions'][:n])-b['actions'][:n]),axis=1) if n else np.zeros(0)
            active=r['tt386']['readouts'];c.update(active)
            meta.append(dict(id=r['shot']['id'],goals=r['tt420']['public_goal_choice'],
                real_signed_controls_changed_gt_dot02=int(sum(delta>.02)),native_total_controls=len(r['actions']),
                all_readouts=active,cpu_after_camera_s=r['tt386']['decisions_after_camera_cpu_s']))
        sensors[role]=dict(each=meta,totals=dict(c))
    comparison={k:paired(raw['base'],raw[k]) for k in t.MODES if k!='base'}
    comparison['support-first_vs_autonomous']=paired(raw['autonomous'],raw['support-first'])
    _write(t.ROOT/'results.json',dict(protocol=_hash(t.PLAN),tapes=pins,physical=metrics,readout=sensors,paired=comparison))
    print('TT420 prospective alt',[(k,r['total'],r['median'],r['own']) for k,r in metrics.items()],flush=True)
    print('TT420 strict receipts',[(k,r['strict_pay_transitions'],r['exact_opening_gains_powered']) for k,r in comparison.items()],flush=True)


if __name__=='__main__':
    report()
