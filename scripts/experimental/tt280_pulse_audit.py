"""Physical, exact-tape and CAD verification of the TT280 signed and reversed doses."""

from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt280_short_low_audit as source, tt280_low_pulse as study
from . import tt37_joint_report as witness
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def proof():
    result=_read(study.RESULTS)
    _,_,library=source.qualified(source.ROLLS['before'])
    original={x['card']['id']:x for x in _read(source.ROOT/'before-low.json.gz')['rows']}
    proofs=[]
    for tag in ('learned','negative','protected','held'):
        x=result[tag]
        if x is None:
            continue
        d=_read(source.ROOT/(x['label']+'.json.gz'))
        c,r=d['cards'][0],d['rows'][0]
        _,base,legs=next(j for j in library if j[0]==c)
        with patch.object(witness,'arena',source.opponent.arena):
            native=witness.replay_case(d['ready'],'random',c,r)
        assert native['event_sha256']==digest_json(r['events'])
        assert not native['clearance']['penetration_samples']
        eligibility=[p for p in legs if p['leg']==x['leg'] and x['matched']]
        stock=next(j for j in original[c['id']]['arrivals'] if j['leg']==x['leg'])
        closest=stock['closest_actual_stock_disk']
        if eligibility:
            with source.stock.centered(d['ready']),closing(source.opponent.arena()) as a:
                cam,rig,stride,lo,hi=source.stock.resources(a)
                with closing(cam):
                    result_geometry=source.capture(a,cam,rig,stride,lo,hi,d['ready'],c,r,eligibility)[0]
        else:
            result_geometry=None
        original_clock=None
        if result_geometry is not None:
            tempo=result_geometry['closest_actual_stock_disk']['time_s']
            nearest_actual=result_geometry['closest_actual_stock_disk']
            nominal=np.asarray(stock['physical'])
            changed=np.asarray(result_geometry['physical'])
            # Compare two real blade poses at a common stock clock, as well
            # as each body at its own closest time on the same ball path.
            original_clock=closest['time_s']
            a=np.argmin(np.abs(nominal[:,0]-original_clock))
            b=np.argmin(np.abs(changed[:,0]-original_clock))
            pre=[p['tick'] for p in r['tt280']['rates'] if x['leg']==0 and p['tick']*source.DT<tempo]
            data=dict(closest_stock=closest,closest_changed=nearest_actual,shared_clock_s=float(original_clock),
                      blade_delta_at_common_t_m=(changed[b,7:10]-nominal[a,7:10]).tolist(),
                      common_t_matches=bool(abs(changed[b,0]-nominal[a,0])<1.e-8),
                      issued_changes_before_closest=pre)
        else:
            data=None
        rec=dict(role=tag, source_sha256=_hash(source.ROOT/(x['label']+'.json.gz')),
                 proof=native, received_geometry=data, exact_stock_events=r['events']==base['events'],
                 exact_stock_actions=r['actions']==base['actions'])
        proofs.append(rec)
        print(tag, data and data['closest_changed']['disk_gap_m'],
              data and data['blade_delta_at_common_t_m'], native['clearance']['samples'],flush=True)
    _write(source.ROOT/'pulse-proof.json',dict(results_sha256=_hash(study.RESULTS),proofs=proofs))


if __name__=='__main__':
    proof()
