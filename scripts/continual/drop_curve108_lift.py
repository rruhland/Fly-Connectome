"""Record an offline public encoder-displacement reference for the optical reviewer."""
import csv
import json
from pathlib import Path
import subprocess
from time import process_time

from . import drop_curve108_stroke as stroke
from .drop_curve108_score import PUBLIC, ROOT, sim, sha256


def main():
    t = process_time()
    paths = {Path(__file__),Path(stroke.__file__),ROOT/'demo.json',ROOT/'LIFT.md'}
    git = {}
    def table(name):
        key = PUBLIC+':artifacts/real_bouncing/desk65/'+name+'.csv'
        data = subprocess.check_output(['git','show',key])
        git[key] = sha256(data).hexdigest()
        return list(csv.DictReader(data.decode().splitlines()))
    readings = table('readings')
    rows = {}
    for r in table('attempts'):
        if r['build']!='8':
            continue
        key = r['id']
        points = [(float(v['read_ms'])*.001,float(v['lift_mm'])*.001)
                  for v in readings if v['id']==key]
        assert all(a[0]<b[0] for a,b in zip(points,points[1:]))
        rows[key] = {str(ms):stroke.required(points,.001*(int(r['crossing_ms'])+ms))
                     if r['crossing_ms'] else None for ms in range(-30,31,10)}
        if rows[key]['0']:
            assert abs(rows[key]['0']['up']*1000-int(r['speed_mm_s']))<3
    demo = json.loads((ROOT/'demo.json').read_bytes())['simulated']
    result = dict(simulated={k:stroke.compare(v,rows) for k,v in demo.items()})
    with (ROOT/'lift_windows.json').open('x') as f:
        json.dump(dict(notice=stroke.NOTICE,source=git,windows=rows,pins=sim.pin(paths),
                       cpu=process_time()-t),f,indent=1,allow_nan=False)
        f.write('\n')
    with (ROOT/'lift_demo.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print({k:v['counts'] for k,v in result['simulated'].items()})


if __name__=='__main__':
    main()
