"""Independently authenticate TT285 physical tapes and inspect actual rim/face contacts."""

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt285_low_phase as phase, tt280_short_low_audit as low
from . import tt37_joint_report as proof
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import mujoco
from .tt4_transfer_trial import _hash, _read, _write


def faces(tape):
    card,r=tape['cards'][0],tape['rows'][0]
    samples=[]
    with low.stock.centered(tape['ready']),closing(low.opponent.arena()) as a:
        a.launch(r['shot'],card=card)
        a.partner.reset(seed=card['seed'])
        blade=a.model.geom('learner_racket').id
        ball=a.model.geom('ball').id
        native=a._contacts
        j=np.zeros((3,a.model.nv))
        aj=np.zeros_like(j)
        def capture(incoming):
            native(incoming)
            center=a.data.geom_xpos[blade]
            normal=a.data.geom_xmat[blade].reshape(3,3)[:,2]
            for idx,c in enumerate(a.data.contact):
                if c.efc_address<0 or set(c.geom)!={ball,blade}:
                    continue
                f=np.zeros(6)
                mujoco.mj_contactForce(a.model,a.data,idx,f)
                outward=c.frame[:3]*(1. if c.geom[0]==blade else -1.)
                delta=c.pos-center
                mujoco.mj_jac(a.model,a.data,j,aj,c.pos,a.model.geom_bodyid[blade])
                samples.append(dict(time_s=float(a.data.time),normal_force_n=float(f[0]),
                                    normal_alignment=float(outward@normal),
                                    outward_normal_xyz=outward.tolist(),
                                    radial_m=float(np.linalg.norm(delta-normal*(delta@normal))),
                                    racket_patch_world_velocity=(j@a.data.qvel).tolist()))
        with patch.object(a,'_contacts',capture):
            for u in r['actions']:
                a.exchange(u,low.stock.FAR_COMMAND)
        assert digest_json(a.events)==digest_json(r['events'])
        assert digest_json(a.point_placements())==digest_json(r['placements'])
    return samples


def main():
    book=_read(phase.ROOT/'results.json')
    paths=[phase.ROOT/(r['label']+'.json.gz') for r in book['counterfactuals']]
    tapes=[_read(p) for p in paths]
    stock=tapes[0]['rows'][0]
    common_t=book['counterfactuals'][0]['closest_disk']['t']
    c0=book['counterfactuals'][0]['closest_disk']['blade']
    axis=_read(phase.PLAN)['learned']['axis']
    out=[]
    for p,tape in zip(paths,tapes,strict=True):
        r=tape['rows'][0]
        changes=[(i,np.flatnonzero(np.asarray(u)!=v).tolist()) for i,(u,v) in enumerate(zip(
                stock['actions'],r['actions'])) if u!=v]
        if changes and any(k!=[axis] for _,k in changes):
            raise ValueError('Counterfactual changed other axes, including gripper')
        with patch.object(proof,'arena',low.opponent.arena):
            check=proof.replay_case(tape['ready'],'random',tape['cards'][0],r)
        assert check['clearance']['penetration_samples']==0
        assert digest_json(r['events'])==check['event_sha256']
        trajectory=np.asarray(r['tt285']['physical'])
        i=int(np.argmin(abs(trajectory[:,0]-common_t)))
        xyz=trajectory[i,7:10]
        speed=(xyz-trajectory[i-4,7:10])/(trajectory[i,0]-trajectory[i-4,0])
        hits=faces(tape)
        weights=np.asarray([max(0.,h['normal_force_n']) for h in hits])
        contact=None if not weights.sum() else dict(
            force_weighted_abs_normal_alignment=float(np.average([abs(h['normal_alignment']) for h in hits],weights=weights)),
            force_weighted_radial_m=float(np.average([h['radial_m'] for h in hits],weights=weights)),
            force_weighted_normal_xyz=np.average([h['outward_normal_xyz'] for h in hits],weights=weights,axis=0).tolist(),
            force_weighted_racket_patch_mps=np.average([h['racket_patch_world_velocity'] for h in hits],
                                                       weights=weights,axis=0).tolist())
        row=dict(label=tape['receipt']['label'],shot_sha256=_hash(p),changed_indices=changes,native_proof=check,
                 same_clock_s=float(trajectory[i,0]),blade_xyz_at_common_time=xyz.tolist(),
                 blade_displacement_xyz_m=(xyz-c0).tolist(),prearrival_center_speed_mps=speed.tolist(),
                 force_weighted_contact=contact,native_force_samples=hits)
        out.append(row)
        print(row['label'],row['blade_displacement_xyz_m'],speed,contact,flush=True)
    _write(phase.ROOT/'physical-proof.json',dict(evaluator_sha256=_hash(Path(__file__)),records=out))


if __name__=='__main__':
    main()
