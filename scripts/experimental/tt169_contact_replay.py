"""Independently verify every fixed witnessed press/face trial and its radial patch."""

from unittest.mock import patch

import numpy as np

from . import tt169_contact_finish as t
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt37_opponent import draw
from .tt37_opponent_audit import CourtClearance,guarded,verify_clearance,contact_observer
from .tt54_training_speedups import enabled


def run():
    p=t.checked(); d=_read(t.OUT); w=_read(t.FIRST); receipt=[]
    if d['plan']!=_hash(t.PLAN) or not d.get('base'):
        raise ValueError('No complete original-phase control to verify')
    row=next(r for r in w['rows'] if r['case']['id']==p['anchor']['id'])
    active=row['active']; leg=p['anchor']['leg']; c=row['card']; prefix=d['anchor']; choices=[d['base'],*d['practice']]
    if d['qualification'] is not None:choices.append(d['qualification'])
    expect=[e for e in active['events'] if e['time']<=prefix*t.DT+1.e-8]
    with enabled(cameras=False),t.MP.centered(w['ready']):
        a=t.MP.arena(width=64,height=48); cad=t.MP.arena(width=64,height=48,detail='cad'); clear=CourtClearance(cad.model,articulated=True)
        try:
            for r in choices:
                a.launch(active['shot'],card=c);a.partner.reset(seed=c['seed']);guarded(a,clear)
                geometry=[]; raw_contacts=[]
                with contact_observer(a,raw_contacts):
                    real=a._racket_contact
                    def patches(side,location,incoming):
                        if side==1:
                            g=a._racket_ids[1]; normal=a.data.geom_xmat[g].reshape(3,3)[:,2]
                            delta=np.asarray(location)-a.data.geom_xpos[g]
                            geometry.append(dict(time_s=float(a.data.time),radial_mm=float(1000*np.linalg.norm(delta-(delta@normal)*normal)),
                                                 vertical_offset_mm=float(1000*delta[2])))
                        return real(side,location,incoming)
                    with patch.object(a,'_racket_contact',patches):
                        for z in [*active['actions'][:prefix],*r['suffix']]:a.exchange(z,t.MP.FAR_COMMAND)
                check=a.point_placements(); expected=digest_json([*expect,*r['events']]); replay=digest_json(a.events)
                if expected!=replay or digest_json(check)!=digest_json(r['placements']):raise ValueError('Actual replay or opponent archive diverged')
                if any(v['draw']!='random' or v['target']!=list(draw(c,i,'random',None)[0]) for i,v in enumerate(check['requested'])):
                    raise ValueError('Opponent law was changed')
                verify_clearance(a); status=a.clearance_result()
                if status['penetration_samples']:raise ValueError('A trial did not retain stock CAD clearance')
                logical=check['delivered'][leg]['near_contact']; hit=None if logical is None else min(geometry,key=lambda e:abs(e['time_s']-logical['time']))
                native=None if hit is None else next((e['velocity'] for e in a.events if e['kind']=='separation' and
                        e.get('collider')=='learner_racket' and hit['time_s']<=e['time']<=hit['time_s']+.036),None)
                eye=r['optical_effect']; p_error=None if eye is None or native is None else float(np.linalg.norm(np.asarray(eye['outgoing'])-native))
                info=dict(kind=r['kind'],CAD=status,events_sha256=expected,patch=hit,actual_separation_mps=native,
                          optical_velocity_error_mps=p_error,score=r['actual_paid'],real_opponent_answer=r['opponent_answer'])
                receipt.append(info); print(r['kind'],status['samples'],None if hit is None else hit['radial_mm'],p_error,flush=True)
        finally:cad.close();a.close()
    _write(t.ROOT/'native-replay.json',dict(protocol=_hash(t.PLAN),training_receipt=_hash(t.OUT),rows=receipt))


if __name__=='__main__':run()
