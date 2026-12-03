"""Audit the short model from an identical measured pre-action body, not a reached difference."""
from collections import defaultdict

import numpy as np

from . import tt452_short_model as t
from .tt4_transfer_trial import _hash,_read,_write


def array(s):return {r[0]:r for r in s}


def cut(a,b,full,act):
    if a[1:4]!=b[1:4] or a[1] is None:return None
    j=a[0]
    for z in full:
        r=z.get(j);past=z.get(j-1)
        if r is not None and past is not None and r[1:4]==a[1:4]:return past
    return act.get(j-1)


def run():
    t.seal();f,p=t.corpus();m,v=t.load();arch=defaultdict(list)
    for i,_,s in f:arch[i].append(array(s))
    evidence=[];rejected=defaultdict(int)
    for i,k,group in p:
        sp=t.split(i)
        if sp=='train':continue
        name,pr,ph,aa=group[0];A=array(aa)
        for lbl,paid,power,bb in group[1:]:
            B=array(bb);common=set(A)&set(B)
            start=next((j for j in sorted(common) if A[j][4]!=B[j][4]),None)
            if start is None:rejected['no_actual_change']+=1;continue
            r=A[start];j=start;prev=cut(r,B[start],arch[i],A)
            if prev is None:rejected['no_shared_exact_body_and_history']+=1;continue
            x=np.array(r[1]);q=np.array(r[2][:5]);R=np.array(r[3][:5]);w=q-np.asarray(prev[2][:5]);old=np.array(prev[4][:5]);rows=[]
            for H in (3,5,8):
                if not all(j+l in common for l in range(H+1)):continue
                def child(z):
                    r0=z[j+H];K,W=m.move(q,R,w,old,[(np.asarray(z[j+l][3][:5]),np.asarray(z[j+l][4][:5])) for l in range(H)])
                    y=t.board().predict(K)[0,:3];y1=t.board().predict(r0[2])[0,:3];s=None
                    if r0[1] is not None and r0[1][4]<-.80 and -.1>r0[1][1]>-1.68:
                        o=m.camera(x[None,:],np.array([j]),H);s=float(v.score(t.task(o,K,W))[0][0,1]);
                    return y,y1,s
                a,ao,u=child(A);b,bo,s=child(B)
                rows.append(dict(ticks=H,actual=(bo-ao).tolist(),predicted=(b-a).tolist(),same_inward_outcome_ranking=[u,s]))
            if rows:evidence.append(dict(source_id=i,scope=sp,group=k,alt=lbl,powered=[ph,power],clock=j,h=rows))
    by={}
    for H in (3,5,8):
        rows=[(z,h) for z in evidence for h in z['h'] if h['ticks']==H];U=np.asarray([h['actual'] for _,h in rows]);V=np.asarray([h['predicted'] for _,h in rows]);
        use=abs(U[:,0])>.003 if len(U) else []
        mix=[(z,w['same_inward_outcome_ranking']) for z,w in rows if None not in w['same_inward_outcome_ranking'] and z['powered'][0]!=z['powered'][1]]
        by[str(H)]=dict(n=len(rows),sources=len({z['source_id'] for z,_ in rows}),lateral_material=int(np.sum(use)),
                        lateral_correct=int(np.sum(U[use,0]*V[use,0]>0.)) if len(U) else 0,rms=float(np.sqrt(np.mean((U-V)**2))) if len(U) else None,
                        zero=float(np.sqrt(np.mean(U**2))) if len(U) else None, observed_late_inward_flips=len(mix),
                        powered_direction_correct=sum((s[1]>s[0])==z['powered'][1] for z,s in mix))
    r=dict(main_fit=_hash(t.MOD),method='Start on the exact same public camera and encoder/reference pose before first issued '
           'control divergence. Reconstruct older encoders/action from its unchanged measured history when available. Feed '
           'both factual future signed control streams from this common initial condition. No native contact position.',
           scopes=['validation','held'],excluded=dict(rejected),results=by,rows=evidence)
    _write(t.ROOT/'common-origin.json',r);print('TT452 physically common origin',by,dict(rejected),flush=True)
    return r


if __name__=='__main__':run()
