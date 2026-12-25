"""CL1076. Distill the full arm response into a direct reference filter."""
from pathlib import Path
import json
import subprocess
import resource
from time import process_time
import numpy as np

from . import table_reach as old
from .table_reach import study,digest

ROOT = Path('artifacts/cl1076_inverse_response')
SCRIPT = Path(__file__).with_suffix('.cjs')


def posterior(rows,prior):
    q = np.array([r['q'] for r in rows])
    u = np.array([r['u'][1:4] for r in rows])
    du = np.diff(u,axis=0,prepend=np.zeros((1,3)))[:-1]
    history = np.lib.stride_tricks.sliding_window_view(np.pad(du,((7,0),(0,0))),8,axis=0)[:,:,::-1]
    x = (np.eye(3)[None,:,:,None]*history[:,:,None,:]).reshape(-1,24)
    precision = np.linalg.inv(prior['P'])
    rhs = precision@prior['mean']+x.T@np.diff(q,axis=0).ravel()
    cov = np.linalg.inv(precision+x.T@x)
    return dict(mean=(cov@rhs).tolist(),P=cov.tolist())


def inverse(w):
    kernel = np.array(w,dtype=float)
    matrix = np.stack([np.pad(kernel,(j,14-j)) for j in range(15)],axis=1)
    filt = np.linalg.solve(matrix.T@matrix+.1*np.eye(15),matrix[7])
    assert filt.sum()>.1
    return filt/(filt.sum()*np.clip(kernel.sum(),.5,1.5))


def arm(session,initial,cold):
    rows = session['rows']
    fit = posterior(rows,initial)
    models = dict(carry=fit,prepared=posterior(rows[:session['stop']],initial),
                  table=initial,generic=posterior(rows,cold))
    filters = {k:[inverse(w).tolist() for w in np.reshape(m['mean'],(3,8))] for k,m in models.items()}
    filters['other'] = [filters['carry'][j] for j in (1,0,2)]
    return dict(posterior=fit,filters=filters,sign=session['sign'],alternate=session['alternate'])


def screen(scores):
    a,b = scores['carry'],scores['center']
    return dict(reversal=a['reversal']<min(.144,b['reversal']),mean=a['all']<=b['all'],
                **{k:a['actual_'+k]<=1.1*b['actual_'+k] for k in ('jerk_per_speed','reversals','path_deg')})


def main():
    start = process_time()
    previous = old.ROOT/'results.json'
    baseline = json.loads(previous.read_text())
    files = {Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',previous,Path(old.__file__),*map(Path,baseline['pins'])}
    raw = json.loads(study.corrected.STATE.read_text())
    arms = [arm(old.session(i,files),raw['broad'],study.body.prior(raw,'cold')) for i in range(4)]
    goals = baseline['goals']
    data = json.loads(subprocess.check_output(['node',SCRIPT],input=json.dumps(dict(arms=arms,targets=goals)),
                                              text=True))
    files.update(map(Path,data['files']))
    rows = [[{k:old.measure(goal,r) for k,r in result.items()}
             for goal,result in zip(goals,group,strict=True)] for group in data['trials']]
    for i,group in enumerate(rows):
        for j,r in enumerate(group):
            assert r['center']==baseline['rows'][i][j]['frozen']
    result = old.grade(rows,arms)
    result['checks'] = screen(result['scores'])
    result['passed'] = all(result['checks'].values())
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result.update(rows=rows,filters=[r['filters'] for r in arms],node=data['node'],
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files},
                  cpu=process_time()-start+usage.ru_utime+usage.ru_stime)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,r in result['scores'].items():
        print(k,*[round(x,4) for x in r.values()])
    print(result['checks'],result['cpu'])


if __name__=='__main__':
    main()
