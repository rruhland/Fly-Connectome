"""Test timestamp/geometry mismatch with stock camera state held fixed."""
from collections import Counter
import numpy as np

from . import tt213_delayed_innovation as trained
from .tt4_transfer_trial import _hash,_read,_write

OUT=trained.ROOT/'admission-clock.json'
Y=-1.53
K=7
LOW=1.025


def fixed_projection(x):
    p=x[:3].copy();v=x[3:].copy()
    h=1./240.
    for _ in range(99):
        a=trained.acceleration(v)
        q=p+h*(v+.5*h*a)
        if p[2]>=trained.BOUNCE_Z>q[2] and v[2]<0 and abs(q[0])<.76 and abs(q[1])<1.37:
            f=np.clip((p[2]-trained.BOUNCE_Z)/max(1.e-12,p[2]-q[2]),0.,1.)
            p=p+f*(q-p);p[2]=trained.BOUNCE_Z
            v=(v+f*h*a)*[.978,.978,-.83]
            left=h*(1-f)
            a=trained.acceleration(v)
            q=p+left*(v+.5*left*a)
            v=v+left*a
        else:v=v+h*a
        if p[1]>Y>=q[1]:
            f=(Y-p[1])/(q[1]-p[1])
            return float(p[2]+f*(q[2]-p[2]))
        if q[2]<.61:return None
        p=q
    return None


def first_measure(frames,begin,end,y):
    seq=[g for g in frames if begin<g['t']/60.<end]
    for l,r in zip(seq,seq[1:]):
        a=np.asarray(l['truth']);b=np.asarray(r['truth'])
        if a[1]>y>=b[1]:
            u=(y-a[1])/(b[1]-a[1])
            return [float((l['t']+u*(r['t']-l['t']))/60.),a+u*(b-a)]
    return None


def run():
    plan=_read(trained.PLAN)
    hold=set(plan['exact_legacy_hold'])
    result=[];missing=Counter()
    src=_read(trained.CLOCK)
    for d in src['rows']:
        if d['id'] not in hold:continue
        frames=d['frames'];e=d['events']
        for b in (v for v in e if v['kind']=='legal_return' and v.get('side')==-1):
            start=next((v['time'] for v in reversed(e) if v['time']<b['time'] and
                        v['kind']=='contact' and v['side']==-1),None)
            end=next((v['time'] for v in e if v['time']>b['time'] and v['kind'] in ('contact','point')),
                     frames[-1]['t']/60.+1.e-7)
            missing['all_native_offers']+=1
            if start is None:continue
            actual=first_measure(frames,b['time'],end,-1.10)
            if actual is None:
                missing['no_measured_native_y_-1.10_before_touch_or_capture_end']+=1
                continue
            reference=trained.project(actual[1])
            if reference is None:continue
            x=None;times=[];inside=[]
            for s in frames:
                t=s['t']/60.;p=trained.safe(s['standard'],6)
                if not s['exposure'] or p is None or not start<t<end:continue
                h=trained.project(p)
                # Return early once a calibrated stock camera ray has actually settled.
                if t>=b['time'] and h is not None and abs(h-reference)<=.025:
                    times.append(t)
                    if -.96<p[1]<-.52:inside.append(t)
                if x is None and -.96<p[1]<-.52 and p[4]<-.9:
                    x=(t,p,h)
            if x is None:
                missing['no_public_admission_window']+=1
                continue
            clock,p,flat=x
            curve=fixed_projection(p)
            hit=next((e['time'] for e in d['events'] if e['time']>b['time'] and
                      e['kind']=='contact' and e.get('side')==1),None)
            if hit is not None and hit>end+1.e-8:hit=None
            result.append(dict(release=d['id'],time=clock,measured_y=-1.10,current_pv=p.tolist(),
               truth_z=reference,flat_z=flat,table_z=curve,native_bounce_time=b['time'],before_table=clock<b['time'],
               cue_time_to_real_touch=None if hit is None else hit-clock,
               first_settled_time=times[0] if times else None,
               first_settled_in_old_y_band=inside[0] if inside else None,
               settled_time_to_real_touch=hit-times[0] if hit is not None and times else None))
    measures={}
    for name,cond in [('before',True),('after',False)]:
        scope=[v for v in result if v['before_table']==cond]
        both=[v for v in scope if v['flat_z'] is not None and v['table_z'] is not None]
        stats={}
        for k in ('flat_z','table_z'):
            stats[k]=dict(coverage=sum(v[k] is not None for v in scope),
                paired_mae_mm=None if not both else float(1000*np.mean([abs(v[k]-v['truth_z']) for v in both])),
                paired_threshold_correct=sum((v[k]<=LOW)==(v['truth_z']<=LOW) for v in both))
        actions=[v for v in scope if v['cue_time_to_real_touch'] is not None]
        measures[name]=dict(scope=len(scope),pairs=len(both),methods=stats,
            actual_contacts_with_cue=len(actions),settled_inside_old_y_band_with_seven_controls=sum(
                r['first_settled_in_old_y_band'] is not None and
                r['time']+r['cue_time_to_real_touch']-r['first_settled_in_old_y_band']>=K/60. for r in actions),
            actually_settled_with_seven_controls=sum(
            v['settled_time_to_real_touch'] is not None and v['settled_time_to_real_touch']>=K/60. for v in actions))
    _write(OUT,dict(input=_hash(trained.CLOCK),fixed_hold=sorted(hold),no_native_jobs=True,
       comparator='Same archived public p/v for the original gravity-only geometry and a fixed table-impact '
                  'carrier. First real public admission-band observation per native offer. Actual contact and later '
                  'y=-1.10 p/v annotate timing and projection error only. Not a learned observer, selection retune, '
                  'or native action claim. True deep height is a projected evaluator metric before touch.',
       missing=dict(missing),measures=measures,rows=result))
    print(measures)

if __name__=='__main__':
    run()
