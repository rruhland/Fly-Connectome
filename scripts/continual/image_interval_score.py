"""CL1212. Evaluate on a different simulated history and published camera readings."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time

from . import camera_margin as margin,desk_landmarks as lens,early_energy_score as sources
from . import image_interval as model

ROOT = Path('artifacts/cl1212_image_interval')


def simulated(r):
    marks = lens.sim_marks(r['detections'])
    info = model.observe(marks)
    if info and len(r['contacts'])>=2:
        begin = next(d['gate']['read'] for d in r['detections'] if d['gate']['verified'])
        info.update(physical=1000*(r['contacts'][1]['time']-begin)-info['first']+r['delay_ms'])
    return dict(info,seed=r['seed'])


def score(rows,target):
    available = [r for r in rows if target in r]
    if not available:
        return dict(n=0)
    errors = {k:[abs(r['pred'][k]-r[target]) for r in available] for k in available[0]['pred']}
    deltas = {k:[x-y for x,y in zip(v,errors['online'],strict=True)] for k,v in errors.items()}
    return dict(n=len(available),mae={k:mean(v) for k,v in errors.items()},
                omit={k:sum(v)-max(v) for k,v in deltas.items()})


def budgets(rows,openings,lag):
    past = []
    results = []
    for r in rows:
        opening = openings[r['seed']]['opening']
        if 'interval' in r and opening is not None:
            left = r['first']-r['at']-lag
            if past:
                results.append(dict(seed=r['seed'],margin=left+r['interval']-opening,
                           pred={k:left+v-median(past) for k,v in r['pred'].items()}))
            past.append(opening)
    return dict(rows=results,optimistic={k:sum(r['margin']<=0<r['pred'][k] for r in results)
                                        for k in results[0]['pred']})


def main():
    start = process_time()
    images = subprocess.check_output(['git','show',lens.DESK],text=True)
    motor = margin.joints.recorded()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[Path(m.__file__) for m in
             (model,margin,margin.optical,margin.optical.spot,lens,margin.joints,sources)]}
    groups = {}
    for key,role in sources.SOURCES.items():
        groups[role] = []
        for g in range(4):
            path = ROOT.parent/f'cl{key}/part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                stream = [simulated(r) for r in json.load(f) if r['role']==role and r['level'] is not None]
            assert len(stream)==8
            groups[role].append(stream)
    groups['desk'] = [[dict(model.observe(m),seed=k) for k,m in margin.optical.read(StringIO(images))]]
    results = {}
    for key,streams in groups.items():
        weights = model.prior(s for k,parts in groups.items() if k not in ('desk',key) for s in parts)
        rows = [r for s in streams for r in model.replay(s,weights)]
        result = results[key] = dict(rows=rows,weights=weights.tolist(),attempts=len(rows),
                                    issued=sum('pred' in r for r in rows))
        if key=='desk':
            openings = margin.review(images,motor)
            for r in rows:
                b = openings[r['seed']]
                assert abs(b['second']-b['first']-r['interval'])<1e-8 and r['at']==b['observations'][0]['read']
            result['budgets'] = {lag:budgets(rows,openings,lag) for lag in (10,40,70)}
        for tag,field in [('first','interval'),('later','interval'),('physical','physical')]:
            values = [r for r in rows if tag=='physical' or (tag=='first')==(r['n']==0)]
            scores = result[tag] = score(values,field)
            if scores['n']:
                print(key,tag,scores['n'],{k:round(v,1) for k,v in scores['mae'].items()},
                      [round(scores['omit'][k],1) for k in ('cold','frozen')])
    d = dict(panels=results,inputs={lens.DESK:sha256(images.encode()).hexdigest(),
             margin.joints.SOURCE:sha256(motor.encode()).hexdigest()},cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
