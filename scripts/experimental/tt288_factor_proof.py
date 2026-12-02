"""Independent issued-control, CAD, and bidirectional optical evidence for TT288."""

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt288_coordinated_factors as experiment, tt288_face_entry_audit as survey
from . import tt277_innovation_echo as signed, tt37_joint_report as cad
from .tt19_view_full_game import digest_json
from .tt203_public_effect import detect
from .tt29_rally_physics import BladeIK
from .tt4_transfer_trial import _hash, _read, _write


def public_capture(d):
    c,r=d['cards'][0],d['rows'][0]
    gate=r['tt288']['gate']['tick']
    seen,enc=[],[]
    with survey.lows.stock.centered(d['ready']),closing(survey.rival.arena()) as a:
        stereo,rig,*_=survey.lows.stock.resources(a)
        ik=BladeIK(a)
        a.launch(r['shot'],card=c)
        a.partner.reset(seed=c['seed'])
        with closing(stereo):
            for t,u in enumerate(r['actions']):
                if gate-12<=t<=gate+62:
                    q=a.joints
                    enc.append([t,*q.tolist(),*ik.pose(q[:5])[0].tolist()])
                    if not t%2:
                        v=detect(stereo.capture(),rig)
                        if v is not None:
                            seen.append([t,*v.tolist()])
                a.exchange(u,survey.lows.stock.FAR_COMMAND)
        assert digest_json(a.events)==digest_json(r['events'])
        assert digest_json(a.point_placements())==digest_json(r['placements'])
    return dict(gate=gate,stereo=seen,encoders=enc,
                action_sha256=digest_json(r['actions']),event_sha256=digest_json(r['events']))


def verify():
    root=experiment.ROOT
    reports=_read(root/'factor-results.json')
    baseline=[r for r in _read(survey.REPLAY)['cases'] if
              r['case']['release'] in experiment.PRACTICE and r['case']['label']=='0_to_0_before']
    rows=[]
    for x in reports['factors']:
        p=Path(x['tape'])
        d=_read(p)
        c,r=d['cards'][0],d['rows'][0]
        with patch.object(cad,'arena',survey.rival.arena):
            physical=cad.replay_case(d['ready'],'random',c,r)
        assert physical['event_sha256']==digest_json(r['events'])
        assert physical['clearance']['penetration_samples']==0
        base=next(r for r in baseline if r['case']['release']==c['id'])
        a=_read(root/(x['role']+'-actual.json.gz'))
        sample_clock=base['front_face_crossing']['t']
        attained0=np.asarray(base['physical']); attained1=np.asarray(a['physical'])
        old=np.array([np.interp(sample_clock,attained0[:,0],attained0[:,i]) for i in (7,8,9)])
        new=np.array([np.interp(sample_clock,attained1[:,0],attained1[:,i]) for i in (7,8,9)])
        raw=public_capture(d)
        visible=signed.observe(raw)
        _write(root/(x['role']+'-public.json.gz'),raw)
        row=dict(role=x['role'],tape_sha256=_hash(p),figures=dict(
            signed_stereo=visible,radial_shift_m=x['face']['radial_m']-base['front_face_crossing']['radial_m'],
            disk_gap_shift_m=x['clearance']-base['disk_closest']['disk_gap_m'],stock_clock_s=sample_clock,
            attained_blade_displacement_m=(new-old).tolist()),
            audit_only_departure=None if a['departure'] is None else a['departure']['velocity'],
            replay=physical)
        rows.append(row)
        print(row['role'],visible['kind'],visible.get('outbound'),row['figures']['radial_shift_m'],new-old,flush=True)
    _write(root/'factor-proof.json',dict(qualified_rows=rows,proof_sha256=_hash(Path(__file__))))


if __name__=='__main__':
    verify()
