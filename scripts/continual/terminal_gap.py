"""CL1597. Describe the old public projected gap at the requested and reached poses."""
import json
from pathlib import Path

import numpy as np

from scripts.experimental import tt1065_rotary_transfer as body
from . import landing_freedom as spatial
from .terminal_lag_score import ROOT, archive


def measure(rows):
    arm, shift = body.Arm(), spatial.engine.load_shift()
    groups = {k: [] for k in ('legal','fault','miss')}
    for r in rows:
        f = np.asarray(r['f'])
        code = np.array(r['codes'][0])
        t = 60*f[2]+code[10]
        j = int(t)
        if j < 0 or j+1 >= min(r['steps']):
            continue
        q = np.asarray(r['q'])
        actual = q[:,j]+(t-j)*(q[:,j+1]-q[:,j])
        origins = [np.asarray(r['ref']),*(actual[:2]-code[:5])]
        gap = [1000*spatial.offset(arm,shift,o,dict(f=f,code=code)) for o in origins]
        role = 'legal' if r['wins'][0][0] else 'fault' if r['hit'][0] else 'miss'
        groups[role].append(gap)
    return {k: dict(n=len(a),mm=np.median(a,axis=0).tolist(),
                    wide=(np.asarray(a)>55.).sum(0).tolist()) for k,a in groups.items()}


if __name__=='__main__':
    trial = ROOT/'trials.json.gz'
    files = [ROOT/'GAP.md',trial,Path(__file__),Path(spatial.__file__),Path(spatial.fit.__file__),
             body.MODEL,Path(body.__file__),spatial.engine.forecast.optics.gap.DATA,Path(spatial.engine.__file__)]
    stats = measure(archive.read(trial)['rows'])
    pins = {str(Path(p).resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    print(stats)
    with (ROOT/'gap.json').open('x') as out:
        json.dump(dict(stats=stats,pins=pins),out,indent=2,allow_nan=False)
        out.write('\n')
