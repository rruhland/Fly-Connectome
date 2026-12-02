"""Summarize held encoder authority and distinguish source public misses from wins."""
from pathlib import Path

import numpy as np

from . import tt339_achieved_inverse as s
from .tt4_transfer_trial import _hash, _read, _write

OUT=s.ROOT/'public-context-report.json'


def summarize():
    p=s.checked(); d=_read(s.ENDPOINT)
    if not d['complete'] or d['plan']!=_hash(s.PLAN) or d['fit']!=_hash(s.FIT):
        raise ValueError('Complete original independent endpoint comparison first')
    subsets={'source_publicly_paid':[],'source_publicly_unpaid':[],'unclear_public_assignment':[]}
    points=[]
    for a,row in zip(p['held'],d['rows'],strict=True):
        source=s.streams(a)
        clock=a['tick']*s.DT
        messages=source['score_messages']
        chosen=[(j,t) for j,(side,t) in enumerate(messages) if side==-1 and abs(t-clock)<.33]
        if len(chosen)!=1:
            role='unclear_public_assignment'
        else:
            j,_=chosen[0]
            role='source_publicly_paid' if j+1<len(messages) and messages[j+1][0]==1 else 'source_publicly_unpaid'
        subsets[role].append(row)
        points.append(dict(id=a['id'],tick=a['tick'],body_move_from=source['q'][a['tick'],:s.LANES].tolist(),
                           observed_ball_now=source['x'][a['tick']].tolist(),classification=role,
                           close_public_far_pay=[t for _,t in chosen],roles={k:[z['axis_rms_rad'],z['axis_rms_rate_rad_s']]
                           for k,z in row['roles'].items()}))
    spans={}
    for k,arr in subsets.items():
        if not arr:continue
        spans[k]=dict(ids=[r['id'] for r in arr], median={role:[
                    float(np.median([r['roles'][role][m] for r in arr])) for m in ('axis_rms_rad','axis_rms_rate_rad_s')]
                    for role in s.ROLES})
    _write(OUT,dict(endpoint_source=_hash(s.ENDPOINT),summary_source=_hash(Path(__file__)),
            historical_score_classification=spans,points=points,
            engine_cpu_s=sum(sum(q['cpu_s'] for q in v['roles'].values()) for v in d['rows']),
            scope='Only nearby official far and ensuing own awards categorize source movements. No native touch '
                  'clock, position, extrapolation, current paid contact, or grade of ball handling enters the label.'))


if __name__=='__main__':
    summarize()
