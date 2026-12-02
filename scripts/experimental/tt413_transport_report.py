from collections import Counter

import numpy as np

from . import tt413_skill_transport as t, tt413_fit_transport as f
from .tt381_joint_height_report import ledger, summary
from .tt391_residual_report import paired
from .tt4_transfer_trial import _hash,_write


def report():
    p=t.seal();lesson=f.fit();a=dict(protocol=_hash(t.PLAN),practice_fit=_hash(t.FIT),advance=lesson['advance'],stages={})
    for stage in ('practice','wide'):
        if stage=='wide' and not a['advance']:
            a['stages'][stage]='Unopened: insufficient real exploratory score contrast';continue
        roles={};raw={};pins={};meter={}
        for k in t.STAGES[stage]:
            path=t.ROOT/f'{stage}-{k}.json.gz';d=t.L.h.finished(path,t.N[stage]);pins[str(path)]=_hash(path)
            if d['cards']!=p['decks'][stage]['assessment'] or any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts']
                                                               for r in d['rows']):
                raise ValueError('Near rollout or wrong release assignment')
            raw[k]=d
            roles[k]=summary([ledger(c,r) for c,r in zip(d['cards'],d['rows'],strict=True)])
            u=[]
            for c,r in zip(d['cards'],d['rows'],strict=True):
                metrics=r['tt413']['metrics'];q=np.array([z[1:3] for z in metrics]).reshape(-1,2)
                cue=r['tt413']['cues'];u.append(dict(id=c['id'],controls=len(metrics),chosen_modes=dict(Counter(x['choice'] for x in cue)),
                                                       commands_changed_gt_dot02=int(sum(q[:,1]>.02)),actual_max_shoulder_shift=float(np.max(abs(q[:,0]),initial=0.))))
            meter[k]=u
        checks={k:paired(raw['zero'],q) for k,q in raw.items() if k!='zero'}
        a['stages'][stage]=dict(roles=roles,contrast=checks,sources=pins,gauge_issued=meter)
        print('TT413',stage,[(k,q['total'],q['median'],q['own']) for k,q in roles.items()],flush=True)
    _write(t.ROOT/'results.json',a)


if __name__=='__main__':report()
