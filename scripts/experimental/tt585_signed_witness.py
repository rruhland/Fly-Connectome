"""Independent signed physical and rewarded-source proofs for frozen TT585."""
from bisect import bisect_left
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt585_whole_course as C,tt462_streak_witness as W
from .tt4_transfer_trial import _read,_write,_hash


def source_certificate(m,node):
    e=m.meta['episodes'][int(m.E[node])];r=_read(Path(e['source']));previous=np.asarray(r['cut']['prev'])
    reward=C.M.ledger(r);start=r['cut']['t']/60.;ends=[(t,1)for t in reward['awards']if t>=start-1e-9]
    if reward['fault']is not None and reward['fault']>=start:ends.append((reward['fault'],0))
    ends.sort();times=[t for t,_ in ends];outward=not bool(e['option'])
    for row,issued,cmd in zip(r['public_suffix'],r['actual_suffix'],r['command_trace'],strict=True):
        q=np.asarray(row['q']);x=row['x'];t=row['t']/60.
        if x is not None and x[4]>.85:outward=True
        if x is not None:
            f=C.M.feature(dict(x=x,q=q,ref=row['ref'],prev=previous,u=issued))
            if np.array_equal(f,m.X[node]):
                j=bisect_left(times,t-1e-9)
                if j>=len(ends)or ends[j]!=(e['award_or_fault_time_s'],e['scalar_reward']):raise ValueError('Stored node reward does not match actual own ledger')
                if cmd['base']!=issued or cmd['issued']!=issued:raise ValueError('Intervention-owned node mislabeled baseline')
                if e['option']and not(outward and t>ends[0][0]+1e-9):raise ValueError('Current intervention reward entered baseline memory')
                return dict(node=node,episode=int(m.E[node]),source=e['source'],source_sha256=_hash(Path(e['source'])),
                    actual_clock=row['t'],reward=e['scalar_reward'],reward_time_s=e['award_or_fault_time_s'],
                    feature_exact=True,issued_baseline_command=issued,actual_reference=row['ref'],
                    ownership=e['ownership'],parent=e['parent'])
        previous=q
    raise ValueError('Nearest episodic node does not reconstruct from actual public/action history')


def seal():
    plan=C.ROOT/'signed-protocol.json'
    if plan.exists():return _read(plan)
    result=_read(C.ROOT/'whole-results.json')
    if not result['complete']:raise ValueError('Whole course is not complete')
    requested=[];decisions=[]
    for name,key,opponent in (('first_true_repair','genuine_paired_repairs','base'),
                              ('first_payment_preserved','baseline_payments_retained_against_repair','repair'),
                              ('first_paid_loss','genuine_paired_paid_losses','base')):
        if not result[key]:continue
        q=result[key][0];i=next(i for i,c in enumerate(C.check()['deck']['assessment'])if c['id']==q['id'])
        decisions.append(dict(kind=name,record=q))
        requested.extend((('fresh',i,opponent),('fresh',i,'episodic')))
    requested.extend((('old',0,'episodic'),('old',1,'episodic')))
    unique=list(dict.fromkeys(requested));files=[C.path(*q)for q in unique]
    out=dict(protocol=_hash(C.PLAN),memory=_hash(C.M.MODEL),decisions=decisions,
        cases=[dict(stage=s,index=i,role=r,source=str(C.path(s,i,r)),sha256=_hash(C.path(s,i,r)))for s,i,r in unique],
        pins={str(p):_hash(p)for p in [Path(__file__),C.PLAN,C.M.MODEL,C.M.META,*files]},
        selection='After the complete frozen cohort: first exact shared-input actual repair, first '
            'paid baseline retained against repair, first lost paid baseline, each with its counterpart. '
            'Also fixed originalold53/19roles to verify full retained play and legitimate changed win-carry. '
            'Outcome-selected witnesses are reproduction evidence, not additional fresh assessment.')
    _write(plan,out);return out


def main():
    p=seal();S=C.A.S;os.sched_setaffinity(0,{1});m=C.M.Memory();cpu,wall=process_time(),perf_counter();proof=[]
    provenance=[]
    for decision in p['decisions']:
        q=decision['record'];e=q['right_memory']['evidence']
        provenance.append(dict(kind=decision['kind'],id=q['id'],clock=q['clock'],decision=q['right_memory'],
            paid_source=source_certificate(m,e['paid_node']),failed_source=source_certificate(m,e['failed_node'])))
    ready=_read(S.C.NEAR.source.PLAN)['ready']
    with(S.C.speed.fast_court(),W.court(ready)as(a,cad),S.C.NEAR.local.partner.enabled([]),
         patch.object(S.M.C.core,'draw',C.A.DRAW)):
        for c in p['cases']:
            z=_read(Path(c['source']));d,k,ident=C.context(C.check(),c['stage'],c['index']);S.match.verify_stream(z,d,k)
            count=0;points=[]
            for row in z['points']:
                q=W.replay_point(a,cad,row,'tt585-'+c['role']);count=W.validate_record(q,row,count)['closing']
                if not q['clearance']['clear']:raise ValueError('Actual episodic physical clearance fails')
                points.append(q)
            if count!=z['returns']:raise ValueError('Independently reissued complete streak differs')
            proof.append(dict(**c,id=ident,score=count,controls=sum(q['controls']for q in points),points=points))
            print('TT585 signed',c['stage'],ident,c['role'],count,flush=True)
    _write(C.ROOT/'independent-signed-witness.json',dict(protocol=p,proofs=proof,rewarded_source_provenance=provenance,
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,near_policy_used=False,camera_used=False,forced_contacts=False))


if __name__=='__main__':main()
