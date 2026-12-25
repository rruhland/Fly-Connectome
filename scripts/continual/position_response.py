"""CL1071. Prequential arm identification on supervised bounce histories and desk logs."""
from hashlib import sha256
from pathlib import Path
import gzip
import resource
import json
from statistics import mean
from time import process_time
import subprocess
import numpy as np

from . import real_envelope as desk, body_diversity as body, body_recheck as corrected

ROOT = Path('artifacts/cl1071_position_response')
SCRIPT = Path(__file__).with_suffix('.cjs')
LEVER = np.deg2rad([-.282784,-.309566,-.237982])*30000


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def readout(t):
    enc = t['encoder']
    return dict(q=enc if len(enc)==3 else enc[1:4],u=t['issued'][1:4])


def sessions(files):
    data,expected = [],[]
    for g in range(4):
        path = ROOT.parent/'cl1052_blade_sessions'/f'part-{g}.json.gz'
        files.add(path)
        with gzip.open(path) as f:
            records = json.load(f)
        rows,models = [],[]
        for r in records[:10]:
            assert r['role']=='nearest'
            prep = r['warm']+r['idle']+r['prefix']['prep']
            rows.append(dict(prefix=list(map(readout,prep)),origin=r['prefix']['origin'][1:4],
                             play=list(map(readout,r['trace']))))
            models.append([t['pred'] for t in r['trace']])
        data.append(rows)
        expected.append(models)
    trials,_ = desk.public_rows()
    data.append([dict(prefix=[],reset=True,origin=[0.]*3,play=[dict(q=q.tolist(),u=u.tolist())
                 for q,u in zip(t.encoder,t.target,strict=True)]) for t,_ in trials.values()])
    return data,expected


def measure(episode,output):
    q,u = (np.array([r[k] for r in episode['play']]) for k in ('q','u'))
    du = np.diff(u,axis=0,prepend=[episode['origin']])[:-1]
    changed = (du!=0).any(axis=1)
    movement, = np.nonzero(np.convolve(changed,np.ones(8))[:len(du)])
    if len(movement)<6:
        return None
    turns = np.zeros_like(du,dtype=bool)
    for j,x in enumerate(du.T):
        i = np.flatnonzero(x)
        turns[i[1:][np.diff(np.sign(x[i]))!=0],j] = True
    early = movement[:6]
    def mae(x):
        return float(abs(x).mean()) if x.size else None
    result = {}
    for k in output[0]:
        err = np.diff(q,axis=0)-np.array([v[k] for v in output[1:]])
        result[k] = dict(early=mae(err[early]),vertical=mae(err[early]@LEVER),
                         later=mae(err[movement[6:]]),turn=mae(err[turns]),hold=mae(err[du==0]),
                         all=mae(err),cycle=abs(err[early]).mean(axis=1).tolist())
    return result


def summary(rows):
    def avg(values):
        valid = [v for v in values if v is not None]
        return float(np.mean(valid)) if valid else None
    return {k:{m:avg([r[k][m] for r in rows]) for m in list(next(iter(rows[0].values()))) if m!='cycle'}
            for k in rows[0]}


def run():
    start = process_time()
    files = {Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',Path(desk.__file__),Path(body.__file__),
             Path(corrected.__file__),Path(body.source.__file__),corrected.STATE}
    data,expected = sessions(files)
    arms = json.loads(corrected.STATE.read_text())
    inputs = dict(sessions=data,initial=body.prior(arms,'broad'),generic=body.prior(arms,'cold'))
    out = json.loads(subprocess.check_output(['node',SCRIPT],input=json.dumps(inputs),text=True))
    files.update(map(Path,out['files']))
    rows = []
    for g,(history,prediction) in enumerate(zip(data,out['results'],strict=True)):
        group = []
        for i,(episode,p) in enumerate(zip(history,prediction,strict=True)):
            if g<4:
                assert [t['original'] for t in p]==expected[g][i]
            scores = measure(episode,p)
            if scores is not None:
                group.append(dict(i=i,scores=scores))
        rows.append(group)
    sim = [r['scores'] for group in rows[:4] for r in group]
    groups = dict(sim=summary(sim),first=summary([v[0]['scores'] for v in rows[:4]]),
                  real=summary([r['scores'] for r in rows[-1]]))
    by_session = [summary([r['scores'] for r in group]) for group in rows[:4]]
    contrasts = {}
    for role in ('position','continuous'):
        vs = {}
        for k in groups['sim']:
            diff = [v[k]['early']-v[role]['early'] for v in by_session]
            vs[k] = dict(diff=diff,omit=mean(sorted(diff)[:-1]),
                         early=groups['sim'][k]['early']-groups['sim'][role]['early'],
                         later=groups['sim'][k]['later']-groups['sim'][role]['later'])
        contrasts[role] = vs
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    d = dict(rows=rows,groups=groups,by_session=by_session,contrasts=contrasts,node=out['node'],
             desk=desk.PUBLIC,desk_sha=sha256(subprocess.check_output(['git','show',desk.PUBLIC])).hexdigest(),
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files},
             cpu=process_time()-start+usage.ru_utime+usage.ru_stime)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    for name,group in groups.items():
        print(name,{k:list(np.round(list(r.values()),4)) for k,r in group.items()})
    print(list(map(len,rows)),d['cpu'])


if __name__=='__main__':
    run()
