"""CL1830. Reconstruct delivered velocity evidence and audit size eligibility."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import subprocess
from time import process_time

import numpy as np

from . import desk_evidence, flexible_desk, measured_gap, long_offer, paired_position
from . import sensor_residual, separation

ROOT = Path('artifacts/cl1830_packet_access')
OLD = desk_evidence.SOURCE.split(':')[0]+':scripts/continual/bounce_rebound8.py'


def usable(ball,lock):
    return bool(ball and (lock is None or .65*lock[2]<ball[2]<1.45*lock[2]))


def trace(record,audit=True):
    """Run the archived side and wrist observer with the recorded prior decisions."""
    ordinary, narrow = measured_gap.Gap(), measured_gap.Gap()
    active = False
    start = None
    rows = []
    marks = iter(record['detections'])
    for step in record['trace']:
        now = step['obs']['now']
        if start is None and step['started']:
            start = now
        for original in step['obs']['samples']:
            mark = next(marks)
            assert now==mark['gate']['read']
            view = dict(stamp=mark['gate']['stamp'],ball=mark['ball'],face=mark['face'])
            p = ordinary.position(view,mark['wrist'],now,active)
            packet = dict(t=view['stamp']+.5,**{k:p[k] for k in ('y','z','vz')}) if p else None
            if audit:
                assert original==packet,(record['seed'],step['i'],original,packet)
            right = usable(mark['ball'],narrow.lock)
            posed = dict(view,ball=None) if not right else view
            q = narrow.position(posed,mark['wrist'],now,active)
            if not right and view['ball']:
                # A rejection invalidates both the derivative and single-blank bridge.
                narrow.anchor = None
                narrow.gaps = 0
            ratio = float(mark['ball'][2]/ordinary.lock[2]) if mark['ball'] and ordinary.lock is not None else None
            rows.append(dict(t=view['stamp'],read=now,ratio=ratio,normal=p is not None,
                             strict=q is not None,ok=right,active=active))
        active = bool(step.get('choice'))
    assert not list(marks)
    return dict(seed=record['seed'],start=start,rows=rows,bridged=len(ordinary.events))


def summarize(group):
    early = []
    affected,large = [],[]
    for d in group:
        if d['start'] is None:
            continue
        first = d['start']
        window = [x for x in d['rows'] if first<=x['read']<first+.150]
        early.extend(window)
        if any(x['ratio'] is not None and x['ratio']>=1.45 for x in window):
            large.append(d['seed'])
        if any(x.get('normal') and not x['strict'] for x in window):
            affected.append(d['seed'])
    values = [x['ratio'] for x in early if x['ratio'] is not None]
    result = dict(offers=len(group),active=sum(d['start'] is not None for d in group),
                  frames=len(early),visible=len(values),large=sum(x>=1.45 for x in values),
                  small=sum(x<=.65 for x in values),max=max(values,default=None),
                  repeats=sum(x['ratio'] is not None and x['ratio']==y['ratio'] and x['read']>=d['start']
                              and x['read']<d['start']+.15
                              for d in group if d['start'] is not None for y,x in zip(d['rows'],d['rows'][1:])),
                  affected=affected,enlarged=large)
    if early and 'normal' in early[0]:
        missing = [x for x in early if x['normal'] and not x['strict']]
        result.update(packets=sum(x['normal'] for x in early),strict=sum(x['strict'] for x in early),
                      direct=sum(not x['ok'] for x in missing),following=sum(x['ok'] for x in missing),
                      bridged=sum(d['bridged'] for d in group),
                      changes=sum(x['normal']!=x['strict'] for d in group for x in d['rows']))
    return result


def paths():
    return {'1813':[Path('artifacts/cl1813_repeat_land')/str(i//24)/f'active-{i%24}.json.gz'
                    for i in range(48)],
            '1824':[Path('artifacts/cl1824_time_play/landing')/f'active-{i}.json.gz' for i in range(20)]}


def main():
    desk,pins = desk_evidence.sources()
    pins[OLD] = sha256(subprocess.check_output(['git','show',OLD])).hexdigest()
    files = [ROOT/'PROTOCOL.md',Path(__file__),*(Path(m.__file__) for m in
        (desk_evidence,flexible_desk,measured_gap,paired_position,long_offer,separation,sensor_residual))]
    real = [dict(seed=i,start=0.,rows=[dict(read=float(x['read_ms'])*.001,
            ratio=float(x['ball_radius_ratio']) if x['ball_radius_ratio'] else None)
            for x in desk['optical'] if int(x['id'])==i]) for i in range(51,59)]
    groups = dict(desk=real)
    for k,paths_ in paths().items():
        groups[k] = [trace(json.loads(gzip.decompress(p.read_bytes()))[0]) for p in paths_]
        files.extend(paths_)
    pins.update({str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    stats = {k:summarize(v) for k,v in groups.items()}
    combined = summarize(groups['1813']+groups['1824'])
    out = dict(pins=pins,groups=groups,stats=stats,combined=combined,
               advance=4*len(combined['affected'])>=combined['active'],cpu=process_time())
    print(stats,combined)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    main()
