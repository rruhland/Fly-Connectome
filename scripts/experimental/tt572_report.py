"""Audit source-held zeros, scored centered feedback and actual charged work."""
from pathlib import Path
import numpy as np

from . import tt572_native as N
from .tt4_transfer_trial import _read,_write,_hash


def main():
    p=N.check();C=N.C;authority=_read(N.ROOT/'authority.json');field=N.load();original=C.check()
    centers,source=C.bank(original)
    assert np.array_equal(centers,field.centers)
    assert np.array_equal(field.W,np.asarray(_read(N.T.MODEL)['paired']))
    assert all(not np.any(field.residual(z)[0]) for z in centers)
    assert set(q['id'] for q in original['held']).isdisjoint(original['model_training_release_ids'])
    cpu=controls=photos=0;executions=0;receipts={};sentinel=N.ROOT/'baseline-sentinel.json.gz'
    r=_read(sentinel);assert all(r['match'].values());q=r['record']
    controls+=len(q['actions']);photos+=(len(q['actions'])+1)//2;cpu+=q['cpu'];executions+=1;receipts[str(sentinel)]=_hash(sentinel)
    for c in p['held']:
        path=N.ROOT/f"held-{c['trial_index']:02}-centered.json.gz";q=_read(path);old=_read(Path(c['stock_source']))
        assert q['cut']==old['cut'] and q['exact'] and not q['censored']
        assert N.T.R.pair_result(q,c['leg'])==q['target']
        controls+=len(q['actions']);photos+=(len(q['actions'])+1)//2;cpu+=q['cpu'];executions+=1;receipts[str(path)]=_hash(path)
    comparisons=[]
    for c in p['old']:
        path=N.ROOT/f"old-{c['index']:02}-centered.json.gz";q=_read(path);a=_read(Path(c['baseline']))
        deck,index,_=N.full.context(N.full.check(),'retention',c['index'])
        N.S.match.verify_stream(q,deck,index);N.S.match.verify_stream(a,deck,index)
        actualids={z['card']['id'] for z in q['points']}
        assert actualids.isdisjoint(original['model_training_release_ids'])
        for z in q['points']:
            controls+=len(z['actions']);photos+=z['roi_counts']['scheduled_stereo']+z['roi_counts'].get('reacquired_full',0);cpu+=z['point_cpu_s'];executions+=1
        comparisons.append(dict(id=c['id'],exact_shared_receipts=N.full.historical.H.live.match_pair(a,q),
            first_changes=N.full.historical.H.trajectories(a,q),
            actual_points=[dict(id=z['card']['id'],paid=z['closing_count']-z['opening_count'],reason=z['reason']) for z in q['points']]))
        receipts[str(path)]=_hash(path)
    witness=_read(N.ROOT/'signed-witness.json');samples=steps=0
    for z in witness['proofs']:
        assert z['exact_events_placements'];steps+=z['controls']
        if 'CAD' in z:
            assert not z['CAD']['penetration_samples'];samples+=z['CAD']['samples']
        else:
            assert all(t['clearance']['clear'] for t in z['points']);samples+=sum(t['clearance']['samples'] for t in z['points'])
    clock=_read(N.ROOT/'native-clock.json');out=dict(native_protocol_sha256=_hash(N.PLAN),model_sha256=_hash(C.MODEL),
        report_source_sha256=_hash(Path(__file__)),receipts=receipts,
        training_stored_exactzero=len(centers),training_center_roots=len(original['training_centers']),
        held_roots_excluded_from_matrix_and_centers=4,
        novelpaid_material_everyeligibleclock=all(r['stock']['changed']==r['stock']['clocks'] for r in authority['held'] if r['originally_paid']),
        main_actual_executions=executions,main_actual_controls=controls,main_actual_stereo_photos=photos,
        summed_control_loop_cpu_s=cpu,main_cpu_s=clock['cpu_s'],main_wall_s=clock['wall_s'],
        witness_cpu_s=witness['cpu_s'],witness_wall_s=witness['wall_s'],witness_controls=steps,
        witness_CAD_samples=samples,all_witnesses_clear=True,
        total_native_cpu_s=clock['cpu_s']+witness['cpu_s'],total_native_wall_s=clock['wall_s']+witness['wall_s'],
        archive_only_authority_cpu_s=authority['cpu_s'],old_comparisons=comparisons,
        conclusion='Frozen centeredmatrix retains twoactualsource-heldrepairs but loses onenovelpaidcurrent '
            'and sharplyreducesbotholdfullstreaks. Exactzero atstoredTRAINstates is not protection of unseenpaidstates. '
            'No furtherparameter/center choice or largeracquisition inTT572.')
    _write(N.ROOT/'final-audit.json',out);print({k:v for k,v in out.items() if not isinstance(v,(dict,list))})


if __name__=='__main__':main()
