"""Independent signed-only replay and CAD checks of selected TT511 receipts."""
from time import monotonic,process_time
import os

import numpy as np

from . import tt511_physical_course as study
from . import tt462_streak_witness as witness
from .tt37_opponent_audit import guarded,verify_clearance,contact_observer
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


def main():
    os.sched_setaffinity(0,{1});os.nice(max(0,6-os.getpriority(os.PRIO_PROCESS,0)))
    p=study.check();root=study.ROOT;wall,cpu=monotonic(),process_time();proofs=[]
    selected=[]
    for case in p['cases']:
        if case['kind']=='paid':selected.append((case,.08))
        elif case['card']['id']in(15747,8899):selected.extend(((case,0.),(case,.08)))
    with study.speed.fast_court(),witness.court(_read(study.base.source.PLAN)['ready'])as(a,cad),study.base.local.partner.enabled([]):
        for case,amount in selected:
            path=root/f"case-{case['index']}-tilt-{amount:+.3f}.json.gz";record=_read(path)
            commands=record['prefix_actions']+record['actions'];a.launch(case['shot'],card=case['card']);a.partner.reset(seed=case['card']['seed'])
            contacts=[];guarded(a,cad);start=process_time()
            with contact_observer(a,contacts):
                for i,u in enumerate(commands):
                    z=a.exchange(np.asarray(u),study.MP.FAR_COMMAND)
                    if (z[2]or z[3])and i+1!=len(commands):raise ValueError('Reissue ended before recorded action suffix')
            verify_clearance(a);clear=a.clearance_result();placement=a.point_placements()
            if digest_json(a.events)!=digest_json(record['events'])or digest_json(placement)!=digest_json(record['placements']):raise ValueError('Independent physical reissue diverged')
            actual=rally_outcomes(a.events);target=actual[case['leg']]
            if target!=record['target']:raise ValueError('Target earned label changed on independent court')
            proofs.append(dict(id=case['card']['id'],amount=amount,case=case['index'],
                source_sha256=_hash(path),target=target,controls=len(commands),
                events_exact=True,placements_exact=True,near_actor_or_camera_constructed=False,
                contacts=contacts,clearance=clear,clear=not clear['penetration_samples'],
                cpu_s=process_time()-start))
            print('TT511 independent',case['card']['id'],amount,target,'clear',proofs[-1]['clear'],flush=True)
            _write(root/'native-reissue-progress.json',dict(rows=proofs))
    _write(root/'native-reissue.json',dict(rows=proofs,cpu_s=process_time()-cpu,wall_s=monotonic()-wall,
        selected_training_receipts_only=True,new_independent_performance_draws=0))


if __name__=='__main__':main()
