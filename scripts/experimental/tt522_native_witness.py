"""Action-only reissue of the speed rescue, preserved paid return, and later loss."""
from argparse import ArgumentParser
import os
from time import process_time
import numpy as np
from . import tt522_velocity_tempo as study,tt462_streak_witness as witness
from .tt37_opponent_audit import guarded,verify_clearance,contact_observer
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

CASES=((15571,0.),(15571,-.22),(8657,0.),(8657,-.22),(12419,0.),(12419,.22))

def main(core):
    os.sched_setaffinity(0,{core});T=study.T;plan=study.seal();r=[]
    stock={x['key']:x for x in _read(T.C.CORPUS)['rows'] if x['source']!='family'}
    cases={c['id']:c for c in plan['cases']};ready=_read(T.C.NEAR.source.PLAN)['ready']
    with T.C.speed.fast_court(),witness.court(ready) as (a,cad),T.C.NEAR.local.partner.enabled([]):
        for i,dose in CASES:
            c=cases[i];source=study.file(c);tape=_read(source);row=stock[c['key']]
            branch=next(q for q in tape['branches'] if q['amount']==dose)
            cmds=tape['prefix_actions']+[m['u'] for m in branch['public']]
            contacts=[];start=process_time();a.launch(row['shot'],card=row['card']);a.partner.reset(seed=row['card']['seed'])
            guarded(a,cad)
            with contact_observer(a,contacts):
                for t,u in enumerate(cmds):
                    out=a.exchange(np.asarray(u),T.MP.FAR_COMMAND)
                    if (out[2] or out[3]) and t+1!=len(cmds):raise ValueError('Actual point ended before the archived suffix')
            verify_clearance(a);clear=a.clearance_result()
            if digest_json(a.events)!=digest_json(branch['events']) or digest_json(a.point_placements())!=digest_json(branch['placements']):
                raise ValueError('Independent action-only physical replay diverged')
            labels=rally_outcomes(a.events);target=labels[c['leg']]
            later=labels[c['leg']+1] if len(labels)>c['leg']+1 else None
            if (target,later)!=(branch['target'],branch['next_own']):raise ValueError('Official paired credit differs')
            r.append(dict(id=i,dose=dose,leg=c['leg'],digest=_hash(source),actions=len(cmds),exact_events=True,exact_placements=True,
                          cpu_s=process_time()-start,target=target,next_own=later,contacts=contacts,clearance=clear))
            print('TT522 independently reissued',i,dose,target['legal'],bool(later and later['legal']),flush=True)
    _write(study.ROOT/'native-witness.json',dict(study=_hash(study.PLAN),rows=r,
       evaluator='Physical ball, unchanged far opponent, official scoring and CAD. Signed near actions only, no camera policy.'))

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--core',type=int,default=4);main(cli.parse_args().core)
