"""Recompute actual decisions from public inputs and frozen rewarded memories."""
from pathlib import Path
from time import process_time,perf_counter

import numpy as np

from . import tt585_whole_course as C
from .tt4_transfer_trial import _read,_write,_hash


def main():
    cpu,wall=process_time(),perf_counter();p=C.check();m=C.M.Memory();rows=[];windows=controls=0;errors=[]
    for stage,n in (('fresh',24),('old',12)):
        for i in range(n):
            for role in C.ROLES:
                f=C.path(stage,i,role)
                historic=stage=='old'and role=='repair'and not f.exists()
                if historic:f=C.M.old.whole.path('old',i,'center')
                if not f.exists():continue
                z=_read(f)
                if not z['complete']:continue
                row=dict(stage=stage,index=i,role=role,id=z.get('id'),source=str(f),source_sha256=_hash(f),windows=0,
                    historical_repair_reuse=historic,all_decisions_equal=True,all_public_inputs_actual=True)
                for pi,pt in enumerate(z['points']):
                    public=pt.get('public_control')
                    if public is not None:
                        if len(public)!=len(pt['actions']):errors.append((str(f),pi,'control_length'))
                        for sample,u in zip(public,pt['actions'],strict=True):
                            controls+=1
                            if sample['issued']!=u:errors.append((str(f),pi,'issued_control'))
                            if role=='base'and sample['base']!=u:errors.append((str(f),pi,'literal_baseline'))
                    for w in pt['windows']:
                        windows+=1;row['windows']+=1;cut=w['public_cut'];selected,why=m.decide(cut)
                        expected=0 if role=='base'else why['proposed']if role=='repair'else selected
                        if int(w['mode'])!=expected:errors.append((str(f),pi,w['t'],'decision'));row['all_decisions_equal']=False
                        if historic:continue
                        sample=public[w['t']]
                        if any(sample[a]!=cut[a]for a in ('x','q','ref','prev'))or sample['base']!=cut['u']:
                            errors.append((str(f),pi,w['t'],'public_input'));row['all_public_inputs_actual']=False
                        if w['real_reference']!=cut['ref']or w['real_baseline_u']!=cut['u']:
                            errors.append((str(f),pi,w['t'],'actual_reference_or_proposal'))
                        if w['true_reference_twin_error']!=0.:errors.append((str(f),pi,w['t'],'true_reference_twin'))
                        actual=w['episodic']['evidence'];feature=C.M.feature(cut)
                        for label,name in ((1,'paid'),(0,'failed')):
                            node=actual[name+'_node'];d=float(np.linalg.norm((m.X[node]-feature)/m.scale)/np.sqrt(len(feature)))
                            if m.Y[node]!=label or not np.isclose(d,actual[name+'_distance'],atol=1e-12,rtol=0.):
                                errors.append((str(f),pi,w['t'],name+'_rewarded_node'))
                        if actual['proposed']!=why['proposed']or actual['keep_baseline']!=why['keep_baseline']:
                            errors.append((str(f),pi,w['t'],'memory_boundary'))
                        dummy=w['episodic']['zero_reference_dummy']
                        fake=dict(cut,ref=dummy['reference'],u=dummy['nominal_u']);fake_choice,_=m.decide(fake)
                        if fake_choice!=dummy['choice']or not dummy['counterfactual_only']:
                            errors.append((str(f),pi,w['t'],'unissued_dummy_query'))
                rows.append(row)
    out=dict(protocol=_hash(C.PLAN),memory=_hash(C.M.MODEL),rows=rows,decisions_checked=windows,
        actual_signed_controls_checked=controls,errors=errors,pass_all=not errors,
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        feature_allowlist=['public_stereo_position_velocity','measured_encoders','true_reference_error',
            'measured_previous_encoder_difference','actual_TT553_proposed_signed_control'],
        observed_reward_history='Nearest trajectory labels come from completed actual baseline-owned '
            'receive rewards. Stored source/parent IDs identify evidence only and are not query features. '
            'Nothing reads live card, seed, request, width, native ball state or future scene.',
        limitation='Read-only decision/command replay on saved actual inputs, not an independent physics '
            'reissue. Actual baseline source parity and full signed native witnesses are separate.')
    _write(C.ROOT/'decision-audit.json',C.A.S.C.servo.util.normalize(out))
    print('TT585 actual decision audit',len(rows),windows,controls,'errors',errors,flush=True)
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
