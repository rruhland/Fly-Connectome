"""Read native paired outcomes separately from autonomous goal and actuator support."""
from collections import Counter

import numpy as np

from . import tt420_autonomous_rate as t
from .tt381_joint_height_report import ledger, summary
from .tt391_residual_report import paired
from .tt4_transfer_trial import _hash,_read,_write


def assess():
    p=t.seal();roles={};raw={};pins={}
    for k in ('base','autonomous'):
        path=t.ROOT/f'{k}.json.gz';d=t.L.h.finished(path,t.N);raw[k]=d;pins[str(path)]=_hash(path)
        if d['cards']!=p['decks']['wide']['assessment'] or any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts']
                   or r['tt386']['runtime_training_only_observer'] for r in d['rows']):
            raise ValueError('Physical run changed assignment or called a learning observer')
        if any(r['tt420']['protocol_sha256']!=_hash(t.PLAN) for r in d['rows']):
            raise ValueError('Physical run used different sealed receipt')
        roles[k]=summary([ledger(c,r) for c,r in zip(d['cards'],d['rows'],strict=True)])
    meta=[];totals=Counter()
    for a,b in zip(raw['base']['rows'],raw['autonomous']['rows'],strict=True):
        n=min(len(a['actions']),len(b['actions']))
        v=np.max(np.abs(np.array(a['actions'][:n])-b['actions'][:n]),axis=1) if n else np.zeros(0)
        j=np.flatnonzero(v>.02);c=b['tt386']['readouts'];totals.update(c)
        meta.append(dict(release=b['shot']['id'],first_changed_gt_dot02=int(j[0]) if len(j) else None,
                         changed_clocks_gt_dot02=len(j),maximum_absolute_signed_difference=float(v.max(initial=0.)),
                         goals=b['tt420']['public_goal_choice'],rate_readouts=c, cpu_after_camera_s=b['tt386']['decisions_after_camera_cpu_s']))
    f=paired(raw['base'],raw['autonomous']);out=dict(protocol=_hash(t.PLAN),physical_tapes=pins,roles=roles,
                  paired_physical=f,actual_goal_and_motor_readout=meta,readout_totals=dict(totals))
    _write(t.ROOT/'results.json',out)
    print('TT420',[(k,q['total'],q['median'],q['own']) for k,q in roles.items()],f['strict_pay_transitions'],totals,flush=True)


if __name__=='__main__':assess()
