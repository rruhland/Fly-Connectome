"""Summarize the preassigned TT310 diagnostic substitutions."""
import numpy as np

from . import tt310_issued_forecast as task
from .tt4_transfer_trial import _hash, _read, _write


def score(d,orig):
    z=d['public_and_native_receipt']; a=np.asarray(z['separation']); lab=z['observation']
    optic=np.asarray(lab['observed']['outbound']) if lab['label']=='timed_deflection' else None
    models={k:dict(touched=v['touched'],legal=v['legal'],patch_m=v['virtual_patch_m'],outgoing=v['outgoing'],
                        native_error_mps=None if v['outgoing'] is None else float(np.linalg.norm(np.asarray(v['outgoing'])-a)),
                        photo_error_mps=None if v['outgoing'] is None or optic is None else float(np.linalg.norm(np.asarray(v['outgoing'])-optic)))
              for k,v in d['models'].items()}
    # Use the same FK mapping on both simulated joints and actual encoders.
    valid=[r for r in d['models']['issued']['trace'] if r['step']+d['fork']<=d['impact_tick']]
    old=np.asarray([orig['tt305']['encoder_blade'][r['step']+d['fork']][7:10] for r in valid]); new=np.asarray([r['paddle'] for r in valid]); gap=np.linalg.norm(old-new,axis=1)
    command=d['future_command_first_diff_tick'];f=d['fork']
    return dict(id=d['id'],role=d['role'],decision=f,last_precontact_tick=d['impact_tick'],
                first_replaced_controls=None if command is None else command-f,
                normalized_command_rms=d['future_command_rms'],initial=d['true_in_world_only'],
                issued_last_center_error_same_fk_m=float(gap[-1]),issued_max_center_error_same_fk_m=float(max(gap)),
                issued_last_ball_error_m=d['clock_aligned_trace_error']['issued'][-1]['p'],
                official_legal=z['physical_paid'],native=a.tolist(),optical=None if optic is None else optic.tolist(),
                models=models,later_public_choices=d['both_plan_notes'][1:])


def contrast(a,b,axis):
    true=np.subtract(b['native'],a['native']); optics=None
    if a['optical'] is not None and b['optical'] is not None:
        optics=np.subtract(b['optical'],a['optical']).tolist()
    models={}
    for k,v in a['models'].items():
        l,r=v['outgoing'],b['models'][k]['outgoing']
        if l is None or r is None:
            models[k]=None
            continue
        d=np.subtract(r,l)
        models[k]=dict(delta_mps=d.tolist(),axis_mps=float(d[axis]),signed_axis_agrees=bool(d[axis]*true[axis]>0),
                       paired_error_mps=float(np.linalg.norm(d-true)))
    return dict(id=a['id'],axis=('lateral','forward','vertical')[axis],primary_exact=a['id']==9046,
                native_delta_mps=true.tolist(),optical_delta_mps=optics,models=models)


def run():
    p=task.seal(); data=[]
    docs={role:_read(task.source.tape(role)) for role in task.source.ROLES}
    for k in p['cases']:
        f=task.ROOT/f'{k["id"]}-{k["role"]}.json.gz';d=_read(f)
        if d['plan_sha256']!=_hash(task.PLAN):
            raise ValueError('Wrong fixed reconstruction artifact')
        data.append(score(d,docs[k['role']]['rows'][k['index']]))
    combos=[contrast(*[s for s in data if s['id']==k],j) for k,j in ((9046,1),(12756,2))]
    _write(task.ROOT/'results.json',dict(plan_sha256=_hash(task.PLAN),rows=data,contrasts=combos,
              no_native_control_changes=True,no_new_exposure=True))
    for k in combos:
        print(k['id'],k['axis'],k['native_delta_mps'],[(n,None if v is None else round(v['axis_mps'],4)) for n,v in k['models'].items()])


if __name__=='__main__':
    run()
