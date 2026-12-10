"""Phase, latency and verified same-ball impact readout for TT536's original tapes."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np
from . import tt536_interleaved_vision as M
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

OUT=M.ROOT/'impact-and-cost.json'

def scalar(a):
    return dict(n=len(a),mean=float(np.mean(a)),p90=float(np.percentile(a,90))) if len(a) else dict(n=0,mean=None,p90=None)

def optical_breakdown(R):
    per=[];cpu={'0':[],'1':[]};stop_at='native_post_bounce_20ms'
    for a in R:
        w=[]
        for z in a['optical_rows']:
            n=z['native_evaluation_only'];i=z['t'];p=str(i%2)
            if not (-1.64<n[1]<-.50 and n[4]<-1.10 and n[2]>.74):continue
            cpu[p].append(a['camera_and_readout_cpu_wall_samples'][p][i//2][0]*1000.)
            if i%2 and z['base'] is not None and z['used'] is not None:w.append(z)
        def sample(rows):
            if not rows:return dict(n=0)
            E=lambda m:np.asarray([np.asarray(z[m])-z['native_evaluation_only']for z in rows])
            def vals(m):
                d=E(m)
                return dict(position_mm=float(np.mean(np.linalg.norm(d[:,:3],axis=1))*1000.),
                            velocity_mps=float(np.mean(np.linalg.norm(d[:,3:],axis=1))))
            return dict(n=len(rows),stock=vals('base'),interleaved=vals('used'))
        per.append(dict(id=a['id'],width=a['width'],previous_opening_paid=a['old_flag'],all=sample(w),
            near_rebound=sample([z for z in w if z[stop_at]]),outside_immediate_rebound=sample([z for z in w if not z[stop_at]])))
    groups={}
    for key in ('compact','lateral','old_paid','old_fault','overall'):
        I=[r for r in per if (r['width']==key or key=='old_paid' and r['previous_opening_paid']
                              or key=='old_fault' and not r['previous_opening_paid'] or key=='overall') and r['all']['n']]
        groups[key]=dict(sources=len(I),clocks=sum(r['all']['n'] for r in I))
        for m in ('stock','interleaved'):
            groups[key][m]={f:float(np.mean([r['all'][m][f]for r in I])) for f in ('position_mm','velocity_mps')}
    return dict(per_case=per,equal_case_odd_error=groups,physical_approach_sensor_cpu_ms={k:scalar(v) for k,v in cpu.items()})

def actual_branch(r):
    d=r['placements']['delivered'];O=rally_outcomes(r['events']);out=[]
    for a,b in zip(d,O,strict=True):
        hit=a['near_contact']
        out.append(dict(legal=b['legal'],powered=b['powered'],contact=None if hit is None else dict(
            time_s=hit['time'],ball_xyz_m=hit['ball'],surface_contact_xyz_m=hit['location'],
            racket_center_offset_mm=float(1000.*np.linalg.norm(np.asarray(hit['location'])-hit['racket'])))))
    return out

def native_breakdown(plan):
    Rs=[[M._read(M.filename('live',role,i)) for i in range(len(plan['live_pilot']))] for role in ('stock','dense')]
    stage=M._read(M.RESULT);sums={};rows=[]
    for role,D in zip(('stock','dense'),Rs):
        horizon=sum(len(v['actions'])for v in D)
        sensors=[q for v in D for parity in ('0','1') for q in v['camera_and_readout_cpu_wall_samples'][parity]]
        A=[b for r in D for b in actual_branch(r)]
        rays=[b['contact']['racket_center_offset_mm'] for b in A if b['contact']]
        t=sum(r['cpu_s']for r in D);w=sum(r['wall_s']for r in D);real=sum(r['physical_s']for r in D)
        sums[role]=dict(controls=horizon,native_physical_seconds=real,total_cpu_s=t,total_wall_s=w,
            mean_full_control_cpu_ms=1.e3*t/horizon,mean_full_control_wall_ms=1.e3*w/horizon,
            mean_sensor_cpu_ms=1.e3*np.mean(np.asarray(sensors)[:,0]),received=len(A),
            contacts=sum(x['contact'] is not None for x in A),legal=sum(x['legal']for x in A),
            powered=sum(x['powered']for x in A),racket_center_distance_mm=scalar(rays),
            rgb_even=sum(r['captures'].get('rendered_0',0) for r in D),rgb_odd=sum(r['captures'].get('rendered_1',0) for r in D))
    for z,a,b in zip(stage['rows'],*Rs,strict=True):
        A,B=map(actual_branch,(a,b))
        rows.append(dict(registered_opening=z,stock=A,dense=B))
    return dict(roles=sums,outcomes=rows,score_tape_hash=_hash(M.RESULT))

def run():
    p=M.seal();R=[M._read(M.filename('audit','dense',i)) for i in range(len(p['optical_audit']))]
    out=dict(plan_sha256=_hash(M.PLAN),fixed_optical=optical_breakdown(R),
             pilot=native_breakdown(p) if M.RESULT.exists() else None,
             notes='Exact matched positional scores on original signed trajectory do not guarantee frozen direct policy gains. Later native contacts are not paired unless separately verified.')
    _write(OUT,M.C.servo.util.normalize(out));return out

if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.parse_args();run()
