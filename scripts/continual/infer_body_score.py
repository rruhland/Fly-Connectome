"""CL1354. Compare anonymous consolidation with known, pooled and reset experience."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import infer_body as model, servo_state, servo_switch_score as prior
from .servo_switch_score import profile,records,BOUNCE,SOURCE

ROOT = Path('artifacts/cl1354_infer_body')


def coast(requests):
    """Mark forecasts following the first three repeats of a changed command."""
    out = []
    still = 4
    for i,u in enumerate(requests[:-1]):
        if i:
            still = still+1 if np.max(abs(np.subtract(u,requests[i-1])))<1.e-8 else 0
        if 1<=still<=3:
            out.append(i)
    return out


def average(rows,key):
    selected = [row for row in rows if row[key]]
    if not selected:
        return None
    return {k:float(np.average([r[key][k] for r in selected],weights=[r['n_'+key] for r in selected]))
            for k in selected[0][key]}


def run(blocks):
    initial = json.loads(profile.PRIOR.read_text())['broad']
    stream = model.Memory(initial)
    assisted = {}
    result = {}
    for name,block in blocks:
        task = name.split('_')[0]
        expert = assisted.setdefault(task,model.Body(initial))
        rows = []
        for key,tape in block:
            stream.begin()
            expert.reset()
            predictions = [dict(stream.tick(u,q),known=expert.tick(u,q)['adaptive']) for _,u,q in tape]
            actual = np.diff([q for _,u,q in tape],axis=0)
            errors = {k:abs(np.stack([p[k] for p in predictions[:-1]])-actual) for k in predictions[0]}
            ids = coast([u for _,u,_ in tape])
            rows.append(dict(key=key,n_all=len(actual),n_coast=len(ids),n_early=1,
                             weights=stream.weights.tolist(),write=stream.finish(),
                             early={k:float(v[:5].mean()) for k,v in errors.items()},
                             coast={k:float(v[ids].mean()) for k,v in errors.items()} if ids else None,
                             all={k:float(v.mean()) for k,v in errors.items()}))
        result[name] = dict(rows=rows,first=rows[0]['all'],**{k:average(rows,k) for k in ('all','early','coast')})
    return result


def main():
    start = process_time()
    src = prior.ROOT/'results.json'
    base = json.loads(src.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(model.__file__),Path(servo_state.__file__),src,
             *map(Path,base['pins'])}
    with gzip.open(SOURCE) as f:
        games = json.load(f)['games']
    saved = profile.logs.recorded()
    assert {profile.logs.SOURCE:sha256(saved.encode()).hexdigest()}==base['recordings']
    desk = list(profile.logs.read(StringIO(saved)))
    runs = []
    for g in range(4):
        path = BOUNCE/'new'/'initial'/f'part-{g}.json.gz'
        with gzip.open(path) as f:
            bounce = [(r['seed'],profile.native(records.convert(r))) for r in json.load(f)[:8]]
        points = [(i,prior.opening(games[i])) for i in range(6*g,6*g+6)]
        trial = run([('table',points[:3]),('sim',bounce[:4]),('desk',desk[:10]),
                     ('table_return',points[3:]),('sim_return',bounce[4:]),('desk_return',desk[10:])])
        for name,block in trial.items():
            assert [(r['key'],r['n_all']) for r in block['rows']]==[
                (r['key'],r['n']) for r in base['runs'][g][name]['rows']]
        runs.append(trial)
        print('Verified',g)
    stats = {}
    for block,d in runs[0].items():
        stats[block] = {w:average_histories([r[block][w] for r in runs]) for w in ('first','early','all','coast')}
        print(block,{k:round(v,5) for k,v in stats[block]['all'].items()})
    d = dict(stats=stats,runs=runs,recordings=base['recordings'],cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


def average_histories(rows):
    present = [r for r in rows if r]
    if present:
        return {k:float(np.mean([r[k] for r in present])) for k in present[0]}


if __name__=='__main__':
    main()
