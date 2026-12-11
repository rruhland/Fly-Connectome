"""Audit real command ownership and release-held episodic classifications."""
from pathlib import Path
from time import process_time,perf_counter
from collections import Counter

import numpy as np

from . import tt585_episodic_memory as M
from .tt4_transfer_trial import _read,_write,_hash


def reconstruct(f):
    q=f[6:11]
    return dict(x=f[:6],q=q,ref=q+f[11:16],prev=q-f[16:21],u=f[21:26])


def main():
    cpu,wall=process_time(),perf_counter();m=M.Memory();p=M.check()
    for f,h in m.meta['input_sha256'].items():
        if _hash(Path(f))!=h:raise ValueError('An actual baseline source changed')
    paid=m.X[m.Y==1];dp=m.trees[1].query(paid/m.scale)[0];df=m.trees[0].query(paid/m.scale)[0]
    rows=[]
    for i,e in enumerate(m.meta['episodes']):
        node=int(np.flatnonzero(m.E==i)[0]);f=m.X[node];cut=reconstruct(f);parent=e['parent']
        fail,fi=m.nearest(f,0,parent);success,pi=m.nearest(f,1,parent);proposed=M.head_choice(cut,m.head)
        rows.append(dict(episode=i,parent=parent,observed_baseline_reward=e['scalar_reward'],
            keep_baseline_without_any_same_parent=success<=fail,paid_distance=success,failed_distance=fail,
            prior_repair_proposal=proposed,actually_baseline_owned=True))
    excluded=set(p['excluded_ids']);parents=set(m.parents.tolist())
    if excluded&parents:raise ValueError('Held game entered actual baseline memory')
    out=dict(protocol=_hash(M.PLAN),model=_hash(M.MODEL),episodes=len(rows),frames=len(m.X),
        actual_trajectory_rewards=m.meta['trajectory_outcomes'],parents=len(parents),
        training_paid_frames=len(paid),training_paid_exact_zero_distance=int(sum(dp==0.)),
        training_paid_boundary_preserves_baseline=int(sum(dp<=df)),
        parent_omitted=rows,
        novel_paid=dict(episodes=sum(r['observed_baseline_reward']==1 for r in rows),
            prior_repair_proposals=sum(r['observed_baseline_reward']==1 and r['prior_repair_proposal']!=0 for r in rows),
            memory_keeps_baseline=sum(r['observed_baseline_reward']==1 and r['keep_baseline_without_any_same_parent']for r in rows)),
        novel_failed=dict(episodes=sum(r['observed_baseline_reward']==0 for r in rows),
            memory_permits_repair=sum(r['observed_baseline_reward']==0 and not r['keep_baseline_without_any_same_parent']for r in rows)),
        genuine_held_parents_excluded=True,frame_count_vote_used=False,privileged_node_features=False,
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        limitation='Exact interpolation of practiced positive nodes is separate from whole-parent omission. '
            'The original fixed repair head is not refit or parent-omitted in this memory-only diagnostic. '
            'No outcome for a hypothetical new action is inferred from baseline rewards. Only complete '
            'independent native games can verify retention and actual repairs. Zero-reference output '
            'is not invented offline; same-history clones will be compared in the native public controller.')
    normalize=M.acquired.A.S.C.servo.util.normalize
    _write(M.ROOT/'memory-audit.json',normalize(out))
    print('TT585 memory audit',out['frames'],out['episodes'],out['training_paid_boundary_preserves_baseline'],
          out['novel_paid'],out['novel_failed'],flush=True)


if __name__=='__main__':main()
