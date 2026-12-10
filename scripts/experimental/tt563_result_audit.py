"""Reconcile actual trial payments, model provenance and full acquisition cost."""
from pathlib import Path
import numpy as np

from . import tt563_matched_course as C
from .tt4_transfer_trial import _read,_write,_hash


def main():
    plan=C.check();result=C.report();model=C.package();fit=_read(C.ROOT/'fit.json')
    if _hash(C.MODEL)!=fit['model_sha256']:raise ValueError('Model provenance differs')
    rebuilt,_=C.motor.fit([Path(f) for f in fit['lessons']])
    if any(not np.array_equal(model[k],rebuilt[k]) for k in model):raise ValueError('Actual-view readout fit differs')
    controls=0;cpu=wall=0.;known_photos=0;retained_scheduled=0;public_checked=0;receipts={};changed={r:[] for r in ('base','old','dual')}
    for pattern in ('lesson-*.json.gz','held-*.json.gz','retain-*.json.gz'):
        for file in sorted(C.ROOT.glob(pattern)):
            row=_read(file);receipts[str(file)]=_hash(file)
            if pattern.startswith('lesson'):
                n=row['controls'];frames=row['public'];public_checked+=n
                if len(frames)!=n:raise ValueError('Lesson controls are incomplete')
                slots=sum(row['captures'].get(f'rendered_{i}',0) for i in (0,1))
                if slots!=n:raise ValueError('Dense lesson exposure cadence differs')
                known_photos+=slots+(row['camera_counts'] or {}).get('reacquired_full',0)
            else:
                n=len(row['actions'])
                if pattern.startswith('held'):
                    if [z['u'] for z in row['public']]!=row['actions']:raise ValueError('Actually issued action ledger differs')
                    public_checked+=n
                    case=next(c for c in plan['cases'] if c['id']==row['id'])
                    actual=C.R.R.pair_result(dict(events=row['events'],placements=row['placements']),case['leg'])
                    if actual!=row['graded'] or not row['native_same_incoming']:raise ValueError('Real current/following credit differs')
                    if row['camera_counts']['scheduled_stereo']!=n:raise ValueError('Held dense exposure cadence differs')
                    known_photos+=n+row['camera_counts']['reacquired_full']
                    changed[row['role']].append(row['issued_postcut_changed'])
                else:
                    if sum(z['legal'] for z in C.R.rally_outcomes(row['events']))!=row['paid']:raise ValueError('Whole-point payments differ')
                    retained_scheduled+=(n+1)//2
            controls+=n;cpu+=row['cpu_s'];wall+=row['wall_s']
    witness=_read(C.ROOT/'signed-witness.json')
    if any(not r['exact_events_and_placements'] or r['CAD']['penetration_samples'] for r in witness['results']):
        raise ValueError('Independent signed native witness failed')
    attempt=_read(C.ROOT/'attempt-clock.json')
    out=dict(protocol_sha256=_hash(C.PLAN),model_sha256=_hash(C.MODEL),report_source_sha256=_hash(Path(__file__)),
        receipts=receipts,actual_controls=controls,actual_paths_trials_points=len(receipts),
        actual_dense_exposures_including_reacquisitions=known_photos,retention_scheduled30Hz_exposures=retained_scheduled,
        retention_extra_reacquisition_count_logged=False,
        photo_scope='All dense source/trial additional full captures counted. Four retention-point CPU/wall include all same-clock reacquisitions, '
            'but those four camera counters were not retained; their scheduled minimum is reported separately, not invented.',
        verified_public_issued_controls=public_checked,changed_postcut_clocks=changed,
        exact_rebuilt_weight_matrices=True,held_same_incoming_and_credit_checks=24,
        full_roi_exact_source_pairs=2,point_loop_cpu_s=cpu,point_loop_wall_s=wall,
        whole_acquisition_cpu_s=attempt['cpu_s'],whole_acquisition_wall_s=attempt['wall_s'],
        independent_signed_reissues=len(witness['results']),independent_signed_controls=sum(r['commands'] for r in witness['results']),
        independent_clearance_samples=sum(r['CAD']['samples'] for r in witness['results']),
        signed_witness_cpu_s=witness['cpu_s'],signed_witness_wall_s=witness['wall_s'],
        total_native_cpu_s=attempt['cpu_s']+witness['cpu_s'],total_native_wall_s=attempt['wall_s']+witness['wall_s'],
        scope='Ten actual paid trajectory reissues includingtwofull/ROIduplicates,24same-incominginterventions,fourwholepointretentionruns. '
            'Separate seven actual signed-only reissues. Held-prefix probes are not autonomous fullstreaks; no new fresh course.')
    _write(C.ROOT/'final-audit.json',out)
    print({k:v for k,v in out.items() if not isinstance(v,dict)})


if __name__=='__main__':main()
