"""Independent native verifier for paid/lost short feedback branches."""
from pathlib import Path

from . import tt199_joint_feedback as t
from . import tt199_native_search as study
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import CourtClearance,contact_observer,guarded,verify_clearance
from .tt154_actuator_curriculum import physical_contacts
from .tt54_training_speedups import enabled


def replay(stage='practice'):
    plan=t.checked();d=_read(study.OUT);src=_read(t.SOURCE)
    book=d[stage];out=[];chosen=[]
    for r in book:
        if not r['eligible']:continue
        z=r['arms']['zero']; different=[k for k,v in r['arms'].items() if (v['paid'],v['answered'])!=(z['paid'],z['answered'])]
        if different:chosen.append((r,['zero',*different]))
    if not chosen:
        for r in book:
            if not r['eligible'] or r['arms']['zero']['touch']:continue
            s=[k for k,v in r['arms'].items() if v['touch']]
            if s:chosen.append((r,['zero',*s]))
    if not chosen:
        worst=max((r for r in book if r['eligible']),key=lambda r:max(x['rms_rate_effect'] for x in r['arms'].values()))
        key=max(worst['arms'],key=lambda a:worst['arms'][a]['rms_rate_effect']);chosen=[(worst,['zero',key])]
    with enabled(cameras=False),t.MP.centered(src['ready']):
        a=t.MP.arena(width=64,height=48);cad=t.MP.arena(width=64,height=48,detail='cad')
        clearance=CourtClearance(cad.model,articulated=True)
        try:
            for r,tags in chosen:
                c=r['card'];shot=src['rows'][r['case']['index']]['shot']
                for tag in tags:
                    record=r['arms'][tag];a.launch(shot,card=c);a.partner.reset(seed=c['seed']);guarded(a,clearance)
                    hit=[]; patches=[]
                    with contact_observer(a,hit),physical_contacts(a,patches):
                        for u in record['actions']:a.exchange(u,t.MP.FAR_COMMAND)
                    end=a.point_placements()
                    if digest_json(end)!=digest_json(record['placements']) or digest_json(a.events)!=digest_json(record['events']):
                        raise ValueError('Literal native replay changed a reported outcome')
                    verify_clearance(a)
                    out.append(dict(id=c['id'],arm=tag,legal=record['paid'],answered=record['answered'],
                       event_sha256=digest_json(a.events),CAD=a.clearance_result(),contacts=hit,patches=patches,
                       first_action_change=record.get('first_different_action'),controls=len(record['actions'])))
                    print('TT199 independent',c['id'],tag,record['paid'],record['answered'],a.clearance_result(),flush=True)
        finally:a.close();cad.close()
    p=t.ROOT/f'independent-{stage}.json';_write(p,dict(protocol=_hash(t.PLAN),report=_hash(study.OUT),
             stage=stage,rows=out,CAD_clear=all(not v['CAD']['penetration_samples'] for v in out)))


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('pilot','practice','local'));replay(p.parse_args().stage)
