"""Evaluate the physically attained body offsets and their cross-release held action evidence."""
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from . import tt422_paired_body_feedback as t
from .tt4_transfer_trial import _hash, _read, _write


def audit():
    p=t.seal();a=_read(t.ACQ);f=t.fit()
    if [v['cut'] for v in a['rows']]!=p['roster']:raise ValueError('Source clock or assigned branch dropped')
    out=[]
    for r in a['rows']:
        c=r['cut']; variants=r['variants']; anchor={v[0]:v for v in variants[0]['controls']}; comparison=[]
        clk=c['tick'];pupil_end=clk+len(t.SHOCK)
        for z in variants[1:]:
            a0={v[0]:v for v in z['controls']}
            if anchor[clk][1:4]!=a0[clk][1:4] or not all(v in a0 and v in anchor for v in range(clk,pupil_end+1)):
                raise ValueError('Started from a different real public state or prematurely ended before main tutor')
            q=np.asarray(a0[pupil_end][2])-anchor[pupil_end][2];q0=np.asarray(a0[pupil_end-1][2])-anchor[pupil_end-1][2]
            pulse=np.asarray([np.asarray(a0[i][4])-anchor[i][4] for i in range(clk,pupil_end)])
            comparison.append(dict(dose=z['dose'],same_exact_ball=z['matches_source'] and variants[0]['matches_source'],
                paid_powered=[v['paid'] and v['powered_answer'] for v in (variants[0],z)],
                body_pose_delta_rad=float(np.linalg.norm(q)),body_rate_delta_rad_s=float(np.linalg.norm((q-q0)/t.DT)),
                actual_signed_prefix_command_change_rms=float(np.sqrt(np.mean(pulse*pulse)))))
        out.append(dict(id=c['id'],leg=c['leg'],clock=clk,phase=c['bucket'],pairs=comparison))
    pairs=[v for r in out for v in r['pairs']];d={}
    for name in ('body_pose_delta_rad','body_rate_delta_rad_s','actual_signed_prefix_command_change_rms'):
        d[name]=np.quantile([v[name] for v in pairs],[0,.50,.95,1]).tolist()
    with np.load(t.MODEL) as m:
        o,q,u,ids=(m[k] for k in ('pair_opt','pair_dx','pair_du','pair_id'))
        grade=[]
        # Fixed differential-only check. No new outputs, policy fit or held games are selected by it.
        for g in np.unique(ids):
            tr=ids!=g;te=~tr;tree=cKDTree(o[tr]);ox,qx,ux,gx=(v[tr] for v in (o,q,u,ids))
            predicted=[]
            for probe,b in zip(o[te],q[te],strict=True):
                ds,k=tree.query(probe,k=min(96,len(gx)));w=t.Reader.weights(ds,gx[k]);w/=w.sum();dQ,dU=qx[k],ux[k]
                W=np.linalg.solve(dQ.T@(w[:,None]*dQ)+.085*np.eye(len(b)),dQ.T@(w[:,None]*dU));predicted.append(np.clip(b@W,-.38,.38))
            a0=float(np.sqrt(np.mean(u[te]**2)));a1=float(np.sqrt(np.mean((np.asarray(predicted)-u[te])**2)))
            grade.append(dict(source=int(g),n=int(sum(te)),zero=a0,differential=a1))
    r=dict(protocol=_hash(t.PLAN),acquisition=_hash(t.ACQ),fit=_hash(t.FIT),physically_attained_pairs=out,
           pose_rate_summary=d,actual_prefix_counter=dict(Counter(str((x['same_exact_ball'],*x['paid_powered'])) for x in pairs)),
           release_excluded_difference_only=grade)
    _write(t.ROOT/'body-receipts.json',r)
    print('TT422 verified physical pose / rate perturbations',d,'release-excluded changed-cmd RMS (no response / fit)',
          np.median([v['zero'] for v in grade]),np.median([v['differential'] for v in grade]),flush=True)


if __name__=='__main__':audit()
