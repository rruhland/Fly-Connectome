"""Read-only summarize TT302 optical identifiability and recorded-output parity."""
from collections import Counter
from pathlib import Path

import numpy as np
from . import tt302_original_stereo_replay as base
from .tt4_transfer_trial import _read,_write,_hash

EARLIER=Path('artifacts/tt295_moving_capture/10756-stock.json.gz')


def aux():
    p=base.seal()
    old=_read(EARLIER)
    v=next(e for e in p['roster'] if e['source']=='root-10756-after')
    new=_read(base.ROOT/(base.key(v)+'.json.gz'))
    optics={j:s for j,s,_,_ in new['public_estimate']}
    enc={j:r[:6] for j,*r in new['encoder_blade']}
    avail=0;matches=0;all_equal=0;err=0.;same_avail=0
    for x in old['public']:
        j=x['tick']
        u=x['pv'];w=optics[j]
        ok=u is not None and w is not None
        avail+=ok
        same_avail+=int((u is None)==(w is None))
        if ok:
            matches+=int(u==w)
            err=max(err,float(np.max(np.abs(np.asarray(u)-w))))
        all_equal+=int(x['q']==enc[j])
    return dict(path=str(EARLIER),sha256=_hash(EARLIER),frames=len(old['public']),
                both_estimates=avail,exact_vectors=matches,max_abs_difference=err,
                exact_encoders=all_equal,availability_matches=same_avail)


def run():
    path=base.ROOT/'results.json'; outputs=_read(path); p=base.seal()
    if outputs['plan_sha256']!=_hash(base.PLAN):
        raise ValueError('Complete report changed')
    docs={k:_read(f) for k,f in base.SOURCES.items()}
    raw=Counter(); options=Counter(); visible=[]; errors={}; timed=[]
    for run in outputs['runs']:
        v=run['source']; b=_read(base.ROOT/(base.key(v)+'.json.gz'))
        trace=docs[v['source']]['rows'][v['i']]
        raw.update({k:len(b['stereo_exposures']) if k=='exposures' else int(b[k])
                for k in ('exposures','physical_controls','original_search_clocks','exact_original_search_outputs')})
        for lab in run['labels']:
            if lab['physical_outgoing'] is None:
                continue
            offered=trace['placements']['delivered'][lab['leg']]
            dep=base.earlier.outgoing(trace['events'],offered)
            opp=base.earlier.elapsed(trace['events'],dep)
            ticks=[x*2 for x in opp['scheduled_30hz_between']]
            actual=[x for x in b['stereo_exposures'] if x['tick'] in ticks and x['point'] is not None
                  and x['reprojection_px']<=1.8]
            group=lab['scope']
            options[group]+=1
            key=lab['observer']['label']
            rec=dict(scope=group,id=v['id'],source=v['source'],leg=lab['leg'],possible_clocks=len(ticks),
                actual_usable_prebounce_stereo=len(actual),two_or_more=len(actual)>=2,observer_label=key)
            if key=='timed_deflection':
                r=lab['observer']; timed.append(dict(scope=group,id=v['id'],error_mps=r['error_mps'],
                    norm_error_mps=r['norm_error_mps'],correct_longitudinal=r['direction_y_matches'],
                    observation_delay_s=r['lead_after_actual_separation_s']))
            visible.append(rec)
    for group in options:
        rs=[r for r in timed if r['scope']==group]
        if rs:
            errors[group]=dict(n=len(rs),p90_axis_abs_mps=np.quantile(abs(np.asarray([r['error_mps'] for r in rs])),.90,axis=0).tolist(),
                 median_norm_error_mps=float(np.median([r['norm_error_mps'] for r in rs])),
                 longitudinal_correct=sum(r['correct_longitudinal'] for r in rs),
                 median_delay_s=float(np.median([r['observation_delay_s'] for r in rs])))
    _write(base.ROOT/'sensor-support.json',dict(report_sha256=_hash(path),counts=dict(raw),
        further_archived_public_parity=aux(),actual_postseparation_visibility=visible,
        primary_observer_errors=errors,timed_details=timed))
    print(dict(raw),errors,aux(),flush=True)


if __name__=='__main__':
    run()
