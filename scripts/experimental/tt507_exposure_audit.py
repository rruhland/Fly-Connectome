"""Did TT507 append novel, physically material examples to existing heads?"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import tt507_paid_phase_course as t
from .tt4_transfer_trial import _hash, _read, _write


OUT=t.ROOT/'exposure-audit.json'


def run():
    base=t.phase.seal();a,_,s=t.arrays(0);b,_,q=t.arrays(3);fresh=b[len(a):];ages=q[len(a):]
    ids=[];
    for i,f in enumerate(base['demos']):
        z=_read(Path(f));raw=z.get('id',i);ids.extend([raw]*len(z['record']['public_demonstration']))
    ids=np.asarray(ids)
    if len(ids)!=len(a) or not np.array_equal(a,b[:len(a)]):raise ValueError('Control corpus no longer has the same old rows')
    X=[];Y=[];Z=[]
    for i in range(5):
        k=s==i;j=ages==i;P=[];Q=cKDTree(a[k]).query(fresh[j])[0];
        for z0 in sorted(set(ids[k])):
            observed=k&(ids==z0);other=k&(ids!=z0);P.extend(cKDTree(a[other]).query(a[observed])[0]);
        X.extend(P);Y.extend(Q);Z.append(dict(age=i,old=len(P),new=len(Q),old_leave_release_out=np.quantile(P,[.1,.5,.9]),
                                              new_to_old=np.quantile(Q,[.1,.5,.9])))
    applied=[];student_creation=[]
    for n in (1,2,3):
        f=_read(t.block_credit(n));tape=_read(t.block_tape(n));by_id={p['id']:p for p in tape['rows']}
        for r in f['ledger']:
            row=by_id[r['id']]['record']['public'];owns={k for z in r['receipts'] if z['student_created'] for k in z['claim']};
            for tick in r['positive_public_clocks']:
                z=row[tick];act=float(np.max(abs(np.asarray(z['u'])-np.asarray(z['student_u']))));applied.append(act);
                if tick in owns:student_creation.append(act)
    q=t.util.normalize(dict(scope='Post-course novelty audit only. Euclidean units of the unchanged public key, not physical distance.',
           plan=_hash(t.PLAN),trained=t.digest(3),old_demos=len(set(ids)),by_age=Z,new_positive_n=len(applied),
           nearest_old_release_excluded=np.quantile(X,[.1,.5,.9]),new_nearest_old=np.quantile(Y,[.1,.5,.9]),
           issued_replacement_median_p90=np.quantile(applied,[.5,.9]),num_below025=sum(np.asarray(applied)<.025),
           positive_student_created_n=len(student_creation),student_created_magnitude_median_p90=np.quantile(student_creation,[.5,.9])));
    _write(OUT,q);return q


if __name__=='__main__':print(run(),flush=True)
