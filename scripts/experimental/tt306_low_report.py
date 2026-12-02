"""Independent native receipt and actual support accounting for the small TT306 course."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt299_failed_contact_information as evidence, tt306_low_acquisition as p
from .tt4_transfer_trial import _hash, _read, _write

OUT=p.ROOT/'native-practice-audit.json'


def report():
    sealed=p.checked(); d=_read(p.TRAIN); gate=_read(p.GATE)
    if len(d['rows'])!=p.N_PRACTICE or gate['tape_sha256']!=_hash(p.TRAIN):
        raise ValueError('Physical practice course not complete')
    receipts=[]; notes=[]; native={}
    for r,c in zip(d['rows'],sealed['practice'],strict=True):
        w=r['tt306']; offer=r['placements']['delivered']; opening=offer[0] if offer else None
        dep=evidence.outgoing(r['events'],opening) if opening else None
        near=None if opening is None else opening['near_contact']
        opt=w['public_outcome']; vector=opt.get('outbound'); matched=bool(dep and vector and abs(dep['time']-opt['time_s'])<.050)
        q=w.get('issued_motion_window',[]); intended=w.get('expected_encounter_tick'); attained=None
        if q:
            near_clock=min(q,key=lambda x:abs(x['tick']-intended)); reach=near_clock['xyz']; aim=w['intended_ball']; normal=np.asarray(near_clock['normal'])
            off=np.asarray(aim)-reach; axial=float(off@normal)
            attained=dict(tick=near_clock['tick'],center=reach,target_ball=aim,
                          scheduled_radial_gap_m=float(np.linalg.norm(off-axial*normal)),
                          scheduled_axial_offset_m=axial,normal=normal.tolist())
        first=None if opening is None else dict(hash=evidence.incoming(r['events'],opening),actual_matched_line=opening['receive_line'],
                                                 first_near_touch=near,physical_first_signed_departure=dep,
                                                 actual_paid=bool(opening['near_landed']),powered_answer=len(offer)>1)
        data=dict(id=c['id'],signed_probe=w['sign'],center_before=w['learned_center_before'],level=w['level'],
                  actual_changed=len(w['issued_different_from_ordinary_ticks']),genuine_first_authority=w['actual_first_authority'],
                  first_offer=first, intended_and_attained_encoder_geometry=attained,
                  observed_label=opt, optical_label_matches_native_time=matched,
                  optical_departure_vector_error_mps=float(np.linalg.norm(np.asarray(vector)-dep['velocity'])) if matched else None,
                  terminal=r['events'][-1],native_game_s=r['tt243']['native_game_s'],total_cpu_s=r['runtime_cpu_s'],
                  observer_actuator_cpu_s=w['extra_cpu_s'],planner_proof=r['planner'])
        receipts.append(data)
        if w['actual_first_authority']:
            notes.append((data,r))
    chosen=[]
    # First actual attained altered contact. Plus the signed-speed extreme in
    # the final adaptive block if present. This is diagnosis, not another try.
    if notes:
        chosen.append(notes[0])
        pool=[(v,r) for v,r in notes if v['first_offer']['actual_paid']]
        if not pool:
            pool=[(v,r) for v,r in notes if v['center_before']!=[0.,0.] and
                  v['first_offer']['physical_first_signed_departure']]
        if pool:
            chosen.append(max(pool,key=lambda x:(bool(x[0]['first_offer']['actual_paid']),
                          x[0]['first_offer']['physical_first_signed_departure']['velocity'][1])))
    with patch.object(p.far,'portfolio',p.menu):
        for v,r in chosen:
            if str(v['id']) in native:
                continue
            got=p.ordinary.fresh.replay_record('practice',d,r)
            got['score']={k:got['score'][k] for k in ('learner','opponent')}
            native[str(v['id'])]=got
    outcomes=Counter(v['observed_label']['kind'] for v in receipts)
    output=dict(protocol_sha256=_hash(p.PLAN),native_practice_sha256=_hash(p.TRAIN),
                analysis_sha256=_hash(Path(__file__)),rows=receipts,labels=dict(outcomes),
                optical_labels_timing_supported=sum(v['optical_label_matches_native_time'] for v in receipts),
                independently_replayed_whole_points=native,scope='Evaluation-only, never provided to training or held actuator.')
    _write(OUT,output)
    print('TT306 practice verification',dict(labels=outcomes,native_clearance={k:w['clearance'] for k,w in native.items()}),flush=True)


if __name__=='__main__':
    report()
