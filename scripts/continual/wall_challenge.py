"""CL1141. Visual counterexamples, with no actuator."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import desk_visibility as backdrop,local_contrast_panel as panel,descent_shape_score as check
from .local_contrast_panel import sim,scene,host,POS,NEG,TWIN

ROOT = Path('artifacts/cl1141_wall_challenge')


def path(name,i):
    return ROOT/f'{name}-{i}.json.gz'


def generate(task):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    name,i = task
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(host.CAL.read_text())['cutoff_ms']
    # The reference observer sees exactly the same order of camera samples.
    with (host.delivery(cost),patch.object(scene,'wall',lambda lens,room:backdrop.wall(lens,room,name)),
          patch.object(panel.study,'METHODS',dict(original=panel.study.METHODS['original']))):
        seed = panel.SEEDS[i]
        rows = [panel.fresh(seed,k,model) for k in (*POS,*NEG,TWIN)]
    sim.play.save(path(name,i),rows)
    print(name,i,flush=True)
    return process_time()-start


def audit(rows):
    trials = {}
    for r in rows:
        seed,kind = r['seed'],r['kind']
        if kind==TWIN:
            twin = next(v for v in rows if v['seed']==seed and v['kind']=='drop')
            assert all(twin[k]==r[k] for k in ('digests','frames'))
        x = check.evaluate(seed,kind,r['frames'],r['deadline'])
        key = f'{seed}-{kind}'
        assert key not in trials
        trials[key] = dict(x,timely=bool(kind in POS and x['combined'] and 0<=x['read']<x['deadline']))
    assert len(trials)==120
    decisions = [k for k,x in trials.items() if x['combined']]
    timely = [k for k,x in trials.items() if x['timely']]
    wrong = [k for k in decisions if trials[k]['kind'] in NEG]
    counts = dict(timely=len(timely),accepted=sum(trials[k]['kind'] in POS for k in decisions),
                  errors=len(wrong),twins=sum(trials[k]['kind']==TWIN for k in decisions),
                  by_kind=dict(Counter(trials[k]['kind'] for k in wrong)))
    return dict(trials=trials,counts=counts,wrong=wrong,timely=timely)


def main(replay):
    start = process_time()
    tasks = [(name,i) for i in range(8) for name in backdrop.COLORS]
    cpu = 0.
    if not replay:
        with ProcessPoolExecutor(4) as pool:
            cpu = sum(pool.map(generate,tasks))
    else:
        cpu = json.loads((ROOT/'results.json').read_text())['generation']
    source = check.ROOT/'results.json'
    files = {Path(__file__),Path(backdrop.__file__),Path(panel.__file__),Path(check.__file__),
             Path(scene.__file__),Path(panel.render.__file__),Path(panel.study.__file__),
             check.ARCHIVE,ROOT/'PROTOCOL.md',source,host.CAL,*[path(*t) for t in tasks]}
    data = dict(original=audit(sim.play.read(check.ARCHIVE)['fresh']))
    for name in backdrop.COLORS:
        d = data[name] = audit([r for i in range(8) for r in sim.play.read(path(name,i))])
        d['new'] = sorted(set(d['wrong'])-set(data['original']['wrong']))
        d['lost'] = sorted(set(data['original']['timely'])-set(d['timely']))
        d['passed'] = not (d['new'] or d['lost'] or d['wrong'])
    for k,v in data.items():
        print(k,v['counts'],len(v.get('new',[])),len(v.get('lost',[])))
    d = dict(data=data,generation=cpu,cpu=cpu+process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main('--replay' in sys.argv)
