"""CL1376. Value of associating a prior material cue with a movement."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import rebound_context as fit
from .rebound_context import study,ROOT,MODEL,DEFAULT

ORDER = ('context','neutral','reverse','shared','initial','flat','wrong','weak','lively')


def main():
    t = process_time()
    data = json.loads(MODEL.read_text())
    files = {Path(__file__),MODEL,*map(Path,data['pins'])}
    models = data['models']
    earlier = json.loads(study.practice.MODEL.read_text())['models']
    rows = []
    with ExitStack() as stack:
        tests = study.plants(stack)
        for r in study.packets():
            assert r['seed'] not in data['training']
            row = dict(seed=r['seed'],level=r['level'],offer=r['offer'],runs={})
            for k,delta in study.DELTA.items():
                prior = r['level']+delta
                def variants(key):
                    m = np.array(models[key]['w'])
                    return [fit.readout(m,x) for x in (prior,DEFAULT,2*DEFAULT-prior)]
                w = np.stack([*variants('context'),variants('shared')[0],*variants('initial'),
                              earlier['weak']['w'],earlier['lively']['w']])
                out = tests[k](r['params'],study.actions(r,w))
                row['runs'][k] = study.power(out).tolist()
            rows.append(row)
    stats = {}
    print(ORDER)
    for level in (*study.run.LEVEL,'all'):
        group = [r for r in rows if level=='all' or r['level']==level]
        stats[level] = {}
        for k in (*study.DELTA,'all'):
            stats[level][k] = s = study.counts([u for r in group for key,u in r['runs'].items()
                                                  if k=='all' or key==k])
            print(level,k,s['hits'],s['pairs'])
    d = dict(rows=rows,stats=stats,order=ORDER,cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
