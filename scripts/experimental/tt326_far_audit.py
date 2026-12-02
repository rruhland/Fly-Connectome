"""Exact re-observation of every attempted later-wing portfolio in TT324."""
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt324_mixed_later_course as prior
from .tt19_view_full_game import digest_json
from .tt29_arm_clearance import ArmClearance
from .tt29_rally_physics import mujoco
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt326_left_later_supply')
OLD=ROOT/'old-failure-stages.json'


def replay():
    p=prior.checked();f=_read(prior.COMMISSION);s=process_time();out=[]; counts={k:Counter() for k in ('left','right')};
    for row in f['rows']:
        side=row['forced_component'];c=row['card'];steps=row['actions'];
        def old_menu(c,leg,fallback=True):
            return (prior.menu(c,leg,fallback,force=side) if leg==1 else prior.FIRST.menu(c,leg,fallback))
        with (patch.object(prior.OP,'portfolio',old_menu),prior.centered(p['ready']),prior.driver.enabled(),
              closing(prior.OP.arena()) as a,closing(prior.OP.arena(detail='cad')) as cad):
            a.launch(row['shot'],card=c);a.partner.reset(seed=c['seed']);clear=c['id']==p['commission_cases'][0]['card']['id']
            if clear:
                a.sample_clearance(True);a._cad_reader=(ArmClearance(cad.model,tolerance=0.),mujoco.MjData(cad.model))
            for u in steps:a.exchange(u,np.zeros(5))
            pos=a.point_placements()
            if digest_json(a.events)!=digest_json(row['events']) or digest_json(pos)!=digest_json(row['positions']):
                raise ValueError('Original actual forced mixed continuation did not reproduce')
            report=[q for q in a.partner.reports if q['leg']==1];r=pos['requested'][1]
            offered=next((v for v in pos['delivered'] if v['leg']==1),None)
            first=pos['delivered'][0]
            far_y=next(e for e in a.events if e['kind']=='legal_return' and e['side']==1 and e['time']>first['near_bounce']['time'])
            counts[side]['paid_prior_feeds']+=1;counts[side]['legal_later']+=offered is not None
            counts[side]['fallback']+=r['selected_index'] is not None and r['selected_index']>=3
            counts[side]['special_slot_used']+=r['selected_index'] is not None and r['selected_index']<3
            for j in report:
                for k in j['portfolio_checks']:
                    if k['rank']>=3:continue
                    counts[side]['special_target_planning_attempts']+=1
                    for amount in ('windows','verified','isolated_legal_bounces','same_sector_geometry','qualified','accepted'):
                        counts[side][amount]+=k[amount]
            out.append(dict(id=c['id'],taught=side,pre_actual_outgoing_bounce=far_y,
                            request=r,later_offer=offered,actual_later_geometry=row['later']['tt324'] if row['later'] else None,
                            committed_far_reports=report,full_replay_clearance=a.clearance_result() if clear else None,
                            event_sha256=digest_json(a.events)))
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(OLD,dict(commission=_hash(prior.COMMISSION),protocol=_hash(prior.PLAN),source=_hash(Path(__file__)),
                    stage_counts={k:dict(v) for k,v in counts.items()},runs=out,elapsed_cpu_s=process_time()-s,
                    scope='Reissue all twelve actual known tapes. No new target, learner action, or physical training.'))
    print('TT326 paired old physical stages',counts,flush=True)


if __name__=='__main__':
    replay()
