"""Post-hoc native diagnostic. Compare CL374 outcomes with the standard tool."""
from pathlib import Path
import numpy as np
from .tool_control import ROOT,ROLES,trial,digest,_write


def report():
    files = {Path(__file__)}
    def outcomes(i):
        rows = trial.load(ROOT/f'trial-{i}.json.gz',files)['rows'][1:]
        return {r['id']:r['groups'][0]['results'] for r in rows}
    stock = outcomes(4)
    changed = [outcomes(i) for i in range(4)]
    def measure(k):
        pairs = [(r[k],stock[i]['frozen']) for group in changed for i,r in group.items()
                 if r[k]['hit'] and stock[i]['frozen']['hit']]
        err = {key:float(np.median([np.linalg.norm(np.subtract(x[key],y[key])) for x,y in pairs]))
               for key in ('elevation','speed','tick','exit','position')}
        return dict(n=len(pairs),**err)
    return dict(errors={k:measure(k) for k in ROLES},
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    print(d['errors'])
    _write(ROOT/'tracking.json',d)
