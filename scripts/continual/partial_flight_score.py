"""CL1221. Learn from incomplete optical trajectories before a new drop."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time

from . import descent_clock_score as prior,partial_flight as model

ROOT = Path('artifacts/cl1221_partial_flight')


def replay(group,records):
    learner = model.Response(prior.PRIOR,prior.RATIO)
    rows = []
    for j,(seed,marks,evaluation) in enumerate(records):
        issued = learner.predict([m for m in marks if m.read<=0])
        peak = model.estimate(marks)
        if peak:
            assert peak==model.estimate(m for m in marks if m.read<=peak['read'])
        low = model.eye.inspect(marks)
        interval = low.get('interval') if low['state']=='in window' else None
        visible = low['first']+interval if interval is not None else None
        learner.learn(issued,interval,peak)
        rows.append(dict(seed=seed,group=group,j=j,issued=issued,peak=peak,interval=interval,
                         observed=visible,evaluation=evaluation))
    return rows


def grade(rows,physical):
    errors = []
    for r in rows:
        e,x = r['evaluation'],r['issued']
        target = e.get('second') if physical else r['observed']
        if not r['j'] or not x or target is None:
            continue
        lag = e['lag'] if physical else 0.
        errors.append((r['group'],{k:abs(v-lag-target) for k,v in x['forecast'].items()}))
    if not errors:
        return None
    scores = {k:mean(x[k] for _,x in errors) for k in errors[0][1]}
    d = dict(n=len(errors),mae=scores)
    for a,b in [('masked','frozen'),('partial','complete')]:
        gains = [x[b]-x[a] for _,x in errors]
        ids = sorted({g for g,_ in errors})
        changes = [sum(x[b]-x[a] for g,x in errors if g==i) for i in ids] if len(ids)>1 else gains
        d[a] = dict(gains=changes,passed=scores[a]<=.9*scores[b] and sum(changes)>max(changes))
    return d


def report(rows):
    seen = [r for r in rows if r['issued']]
    common = [r for r in seen if r['peak'] and r['interval'] is not None]
    grade_a = grade(rows,False)
    return dict(rows=rows,offers=len(rows),issued=len(seen),complete=sum(r['interval'] is not None for r in seen),
                peak=sum(bool(r['peak']) for r in seen),extra=[r['seed'] for r in seen if r['peak'] and not r['interval']],
                peak_mae=mean(abs(r['peak']['interval']-r['interval']) for r in common) if common else None,
                lead=median(r['observed']-r['peak']['read'] for r in common) if common else None,
                visible=grade_a,physical=grade(rows,True))


def main():
    start = process_time()
    src = prior.ROOT/'results.json'
    data = json.loads(src.read_text())
    files = {src,Path(__file__),Path(model.__file__),ROOT/'PROTOCOL.md',*map(Path,data['pins'])}
    raw = subprocess.check_output(['git','show',prior.lens.DESK],text=True)
    digest = sha256(raw.encode()).hexdigest()
    assert digest==data['inputs'][prior.lens.DESK]
    panels = dict(desk=report(replay(0,[(s,m,{}) for s,m in prior.tool.return_track.read(StringIO(raw))])))
    for folder,role in [('1094_one_setup','carry'),('1164_short_margin','wide'),
                         ('1219_response_return/switch','carry'),('1219_response_return/stable','carry')]:
        rows = []
        for g in range(4):
            path = ROOT.parent/f'cl{folder}/part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                selected = [r for r in json.load(f) if r['level'] is not None and r['role']==role]
            assert len(selected)==8
            rows.extend(replay(g,[(r['seed'],*prior.simulated(r)) for r in selected]))
        panels[folder] = report(rows)
    for name,s in panels.items():
        print(name,s['issued'],s['complete'],s['peak'],len(s['extra']),s['peak_mae'],s['lead'])
        for k in ('visible','physical'):
            if s[k]:
                print(k,s[k]['n'],[round(v,1) for v in s[k]['mae'].values()],s[k]['masked']['passed'])
    d = dict(panels=panels,cpu=process_time()-start,inputs={prior.lens.DESK:digest},
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
