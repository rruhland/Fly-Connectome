"""Report exact incoming/actual command results without training on held play."""
from collections import Counter

import numpy as np

from . import tt410_early_whole_motion as t, tt410_fit_whole_motion as fit
from .tt381_joint_height_report import ledger, summary
from .tt391_residual_report import paired
from .tt4_transfer_trial import _hash,_read,_write


def opened(stage,role,p):
    f=t.ROOT/f'{stage}-{role}.json.gz';d=t.L.h.finished(f,t.N[stage]);cards=p['decks'][stage]['assessment']
    if d['cards']!=cards or any(r['tt287']['normal_cap'] for r in d['rows']):
        raise ValueError('Expected full separately assigned physical points')
    out=summary([ledger(c,r) for c,r in zip(cards,d['rows'],strict=True)])
    return out,d,dict(tape=str(f),sha256=_hash(f))


def report():
    p=t.seal();f=fit.fit();roles={};scores={}
    for k in ('early','late'):
        scores[k],_,roles[k]=opened(k,'teach',p)
    r=dict(protocol_sha256=_hash(t.PLAN),fit_sha256=_hash(t.FIT),practice=scores,
           early_vs_late_same_arrival=f['actual_earlier_vs_later'],archives=roles)
    if f['advance']:
        wide={};whole={};raw={}
        for m in ('base','taught'):
            wide[m],raw[m],whole[m]=opened('wide',m,p)
            if any(r['tt386']['candidate_rollouts'] or r['searches'] or r['planner'] or r['tt386']['runtime_training_only_observer']
                   for r in raw[m]['rows']):
                raise ValueError('Nominal planning or teacher in supposedly withdrawn pupils')
        deltas=[b-a for a,b in zip(wide['base']['own'],wide['taught']['own'],strict=True)]
        motor=[]
        for a,b in zip(raw['base']['rows'],raw['taught']['rows'],strict=True):
            n=min(len(a['actions']),len(b['actions']));diff=np.abs(np.asarray(a['actions'][:n])-b['actions'][:n])
            d=np.max(diff,axis=1) if n else np.zeros(0);i=np.flatnonzero(d>.02)
            motor.append(dict(id=a['shot']['id'],first_changed_gt_dot02=None if not len(i) else int(i[0]),
                              number_changed_gt_dot02=len(i),max_abs_diff=float(d.max(initial=0.)),
                              actor_actual_calls=b['tt386']['readouts'],actor_post_camera_cpu_s=b['tt386']['decisions_after_camera_cpu_s']))
        r['wide']=dict(roles=wide,whole_game_gains=t.G.paired_delta(deltas),sum_changes=deltas,
                       signed_action_changes=motor,independent_actual_arrival=paired(raw['base'],raw['taught']),sources=whole)
        print('TT410 full wide',[(k,q['total'],q['median'],q['own']) for k,q in wide.items()],deltas,flush=True)
    else:r['wide']='Unplayed: too few genuinely earned early windows'
    _write(t.ROOT/'results.json',r)


if __name__=='__main__':report()
