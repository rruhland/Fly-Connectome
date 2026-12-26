"""CL1634. Compare withheld onsets and measured routes on nominal branches."""
import json
from pathlib import Path

import numpy as np

from . import late_meeting_drive as study
from .late_meeting_capture import ROOT, SOURCE, history, cpu, pins


def outcome(arm,old,result):
    center = result['cases'][str(study.ZERO)]
    code = old['codes'][old['best']-1]
    clock = 60*old['f'][2]+code[10]
    k = round(clock)
    ref = np.add(old['ref'],code[:5])
    err = angle = None
    if k<len(center['q']):
        q = np.array(center['q'][k])
        err = (q-ref).tolist()
        normals = arm.pose(np.stack((ref,q)))[:,3:]
        angle = float(np.degrees(np.arccos(np.clip(normals[0]@normals[1],-1.,1.))))
    hit = result['hit'][study.ZERO]
    other = center['exit']
    return dict(hits=sum(result['hit']),legal=sum(result['wins']),stable=sum(result['stable']),
                shifted=len(result['indices']),center_hit=hit,center_legal=result['wins'][study.ZERO],
                center_stable=result['stable'][study.ZERO],center_clock=clock,
                center_hit_tick=center['approach'][0]*60 if hit else None,
                center_velocity=other[2:5] if other[1]==1 else None,
                center_radius_mm=1000*other[8] if other[1]==1 else None,
                center_error=err,center_angle_deg=angle,selected=result['selected'])


def describe(arm,old,row,original):
    detail = dict(id=row['id'],offset=row['offset'])
    for mode in ('late','immediate'):
        if mode in row:
            detail[mode] = outcome(arm,old,row[mode])
    if 'late' in row and 'immediate' in row:
        cases = [old]+[row[mode]['cases'][str(study.ZERO)] for mode in ('late','immediate')]
        n = min(old['steps'][0],*(v['steps'] for v in cases[1:]))
        t = old['tick']-1
        u0 = original['actions'][t][:5]
        q0 = original['obs'][t][2]
        def motion(u,q):
            return history.motion(np.vstack((u0,u[:n])),np.vstack((q0,q[:n])))
        detail['window'] = n
        detail['movement'] = dict(original=motion(old['rates'][0],old['q'][0]),
            late=motion(cases[1]['rates'],cases[1]['q']),
            immediate=motion(cases[2]['rates'],cases[2]['q']))
    return detail


def summarize(details):
    changed = [d for d in details if not d['offset'] and 'movement' in d]
    motion = {}
    for k in ('original','late','immediate'):
        group = [d['movement'][k] for d in changed]
        motion[k] = {name:float(np.mean([np.sum(entry[name]) for entry in group]))
                     for name in group[0] if name!='peak_speed'}
    return dict(n_motion=len(changed),motion=motion,
                grades=sum(105+2*d[k]['shifted'] for d in details
                           for k in ('late','immediate') if k in d),rows=details)


def main():
    from scripts.experimental import tt1065_rotary_transfer as body
    archive = ROOT/'drive.json.gz'
    prior = ROOT/'trials.json.gz'
    data = history.load(archive)
    old = history.load(prior)
    actual = history.load(SOURCE)
    arm = body.Arm()
    report = summarize([describe(arm,a,b,c) for a,b,c in zip(
        old['rows'],data['rows'],actual['rows'],strict=True)])
    report.update(pins=pins({archive,prior,SOURCE,Path(__file__),Path(body.__file__),
                            body.MODEL,Path(study.__file__)}),cpu=cpu())
    with (ROOT/'routes.json').open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(report['motion'],report['grades'],cpu())


if __name__=='__main__':
    main()
