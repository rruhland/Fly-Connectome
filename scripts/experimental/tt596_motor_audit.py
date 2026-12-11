"""Read-only before/after-rails authority and factual outcomes for TT596."""
from argparse import ArgumentParser
from collections import defaultdict
from statistics import median
from pathlib import Path
from time import process_time,perf_counter
import gzip,json

import numpy as np
from . import tt583_incoming_audit as physical

ROOT=Path('artifacts/tt596_optical_motor_search')


def read(p):
    with(gzip.open(p,'rt')if str(p).endswith('.gz')else open(p))as f:return json.load(f)


def digest(q):
    from hashlib import sha256
    return sha256(json.dumps(q,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def run(require_complete=False):
    cpu,wall=process_time(),perf_counter();p=read(ROOT/'protocol.json');m=read(ROOT/'fit.json')
    errors=[];pending=[];attrition=[];rows=[];contexts=[]
    for c in p['cases']:
        i=c['index'];f=ROOT/f'trial-{i:02d}-zero-00.json.gz';invalid=ROOT/f'invalid-{i:02d}.json'
        if invalid.exists():
            attrition.append(dict(index=i,id=c['id'],source=str(invalid),reason=read(invalid)['zero'].get('reason')));continue
        if not f.exists():pending.append(str(f));continue
        base=read(f);b=base['trial'];seqs={digest(b['actual_suffix'][:5])};lawset=set()
        pairnorms={};expected=base['options']
        for role in ('warm','blind'):
            for j in range(4):
                path=ROOT/f'trial-{i:02d}-{role}-{j:02d}.json.gz'
                if not path.exists():pending.append(str(path));continue
                z=read(path);trial=z['trial'];theta=np.asarray(z['theta']);trace=z['command_trace']
                if theta.tolist()!=expected[role][j]:errors.append([i,role,j,'changed sealed proposal'])
                if trial['cut']!=b['cut']:errors.append([i,role,j,'public cut differs'])
                if [v['issued']for v in trace]!=trial['actual_suffix'][:len(trace)]:errors.append([i,role,j,'actual signed issue differs'])
                pre=[];post=[]
                for k,v in enumerate(trace):
                    r=trial['public_suffix'][k]
                    if any(v[q]!=r[q]for q in ('x','q','ref')):errors.append([i,role,j,k,'actual public trace differs'])
                    x=v['x'];raw=np.zeros(5)
                    if x is not None:
                        speed=float(x[4]);depth=float(x[1]);amount=0.
                        if speed<-.60 and -1.74<depth<-.34:
                            a=np.clip([(-.60-speed)/.88,(-.34-depth)/.29,(depth+1.74)/.26],0.,1.)
                            amount=float(np.prod(a*a*(3.-2.*a)))
                        mix=np.clip((-depth-.60)/.90,0.,1.)
                        raw=amount*(theta[0]*(1.-mix)+theta[1]*mix)
                    pre.append(raw);post.append(np.asarray(v['delta'])[:5])
                    if not np.array_equal(np.asarray(v['issued'])-v['base'],v['delta']):errors.append([i,role,j,k,'wrong signed delta'])
                before=np.asarray(pre);after=np.asarray(post)
                attained=None
                if len(trial['public_suffix'])>5 and len(b['public_suffix'])>5:
                    attained=float(np.linalg.norm(np.asarray(trial['public_suffix'][5]['q'])[:5]-np.asarray(b['public_suffix'][5]['q'])[:5]))
                norms=np.linalg.norm(theta,axis=1).tolist();pairnorms[(role,j)]=norms
                target=trial.get('target');exact=z['exact']
                item=dict(index=i,id=c['id'],kind=c['kind'],width=c['width'],role=role,sample=j,
                    group='mean'if role=='warm'and j==0 else'covariance'if role=='warm'else'blind_mean_dose'if j==0 else'blind_covariance_dose',
                    exact=exact,paid=bool(exact and target and target['legal']),
                    answered=bool(exact and target and target['powered']),following=bool(exact and target and target['next_legal']is True),
                    coefficient_norms=norms,raw_requested_rms=float(np.sqrt(np.mean(before**2)))if len(before)else 0.,
                    actually_added_rms=float(np.sqrt(np.mean(after**2)))if len(after)else 0.,
                    actually_added_max=float(np.max(abs(after)))if len(after)else 0.,
                    material_clocks=int(sum(np.max(abs(d))>=.025 for d in after)),attained_5clock_dq_l2=attained,
                    coefficient_nearest_prior=z['distance_to_prior_law'],source=str(path),controls=len(trial['actual_suffix']))
                if not exact:
                    item['unmatched_physical_payment']=bool(target and target['legal'])
                    item['incoming_difference']=physical.same(physical.incoming(b,c['leg']),physical.incoming(trial,c['leg']))
                rows.append(item);seqs.add(digest(trial['actual_suffix'][:5]));lawset.add(digest(theta.tolist()))
        for j in range(4):
            if('warm',j)in pairnorms and('blind',j)in pairnorms and not np.allclose(pairnorms['warm',j],pairnorms['blind',j],rtol=0.,atol=1.e-12):
                errors.append([i,j,'blind coefficient dose mismatch'])
        contexts.append(dict(index=i,id=c['id'],kind=c['kind'],actual_first5_sequences=len(seqs),coefficient_vectors=len(lawset),zero_paid=b['target']['legal']))
    summary={}
    for group in ('mean','covariance','blind_mean_dose','blind_covariance_dose'):
        for kind in ('all','fault','paid','compact','lateral'):
            rr=[r for r in rows if r['group']==group and(kind=='all'or r['kind']==kind or r['width']==kind)]
            if not rr:continue
            def med(key):return median(r[key]for r in rr if r[key]is not None)
            summary[group+'/'+kind]=dict(n=len(rr),paid=sum(r['paid']for r in rr),answered=sum(r['answered']for r in rr),
                following=sum(r['following']for r in rr),coefficient_norm_median=median(v for r in rr for v in r['coefficient_norms']),
                requested_rms_median=med('raw_requested_rms'),actual_rms_median=med('actually_added_rms'),
                material_clocks_median=med('material_clocks'),attained5_median=med('attained_5clock_dq_l2'))
    # Training intervention coefficient zero is an actual issued baseline, not a
    # dummy reference. Whole-parent separation must hold even for carry IDs.
    overlap=set(m['source_parents'])&{c['parent_id']for c in p['cases']}
    if overlap:errors.append(['training parent overlap',sorted(overlap)])
    out=dict(protocol=digest(p),rows=rows,contexts=contexts,summary=summary,errors=errors,pending=pending,assigned_attrition=attrition,
        complete=not pending and len(contexts)+len(attrition)==12,pass_all=not errors,
        actual_intervention_controls=sum(r['controls']for r in rows),training_parent_overlap=sorted(overlap),
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        units='Coefficient and added control are normalized signed servo-rate units; attained encoder difference is radians at five actual controls. '
            'Added delta compares intervention with current actual-state nominal, not a different baseline-state command. '
            'This is read-only tape validation, not an additional physical rollout.')
    (ROOT/'motor-audit.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
    print('TT596 motor audit',len(rows),'pending',len(pending),'attrition',len(attrition),'errors',errors[:8],flush=True)
    if errors or require_complete and not out['complete']:raise SystemExit(1)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('--require-complete',action='store_true');q=a.parse_args();run(q.require_complete)
