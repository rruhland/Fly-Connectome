"""CL1374. Match forecasts at the same lead requirement before comparing errors."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time

from . import flight_revision as model, rise_transfer as legacy
from .motion_novelty_score import old,ready,arc,study,TEST
ROOT = model.ROOT.relative_to(Path.cwd())
LEAD = 2000/30


def work(job):
    start = process_time()
    path,roles = job
    with gzip.open(path) as f:
        raw = json.load(f)
    sessions = {}
    for role in roles:
        rows = []
        for r in raw:
            if r['role']!=role or r['offer']>=8:
                continue
            x = ready.simulated(r)
            obs = model.inputs(*arc.report.native(x))
            label = dict(seed=r['seed'],offer=r['offer'])
            if len(r['contacts'])>=2:
                hit = r['contacts'][1]
                label['actual'] = hit['rise']*1000
                if obs:
                    label.update(rise=label['actual'],deadline=1000*(hit['time']+100-x['active']))
            rows.append((obs,label))
        assert len(rows)==8
        sessions[role] = rows
    return sessions,process_time()-start


def report(rows):
    info = dict(n=len(rows),contacts=sum('actual' in r for r in rows),
                first=sum(r.get('original',0)>=LEAD for r in rows),
                revised=sum('when' in r for r in rows),
                late=sum(r.get('lead',1)<=0 for r in rows))
    info['available'] = old.score(rows,'rise')
    for k,group in [('enough',rows),('later',[r for r in rows if r['n']]),
                    ('new',[r for r in rows if not r['n']])]:
        info[k] = old.score([r for r in group if r.get('lead',0)>=LEAD],'rise')
    for v in info.values():
        if isinstance(v,dict):
            v.pop('omit',None)
    return info


def main():
    start = process_time()
    src = legacy.ROOT/'results.json'
    ref = json.loads(src.read_text())
    files = {src,ROOT/'PROTOCOL.md',model.MODEL,Path(__file__),Path(model.__file__),*map(Path,ref['pins'])}
    lookup = {k:['nearest' if k.startswith('cl1321') else 'online'] for k in old.TRAIN+TEST}
    names = {n:next(ROOT.parent.glob(f'cl{n}_*')).name for n in legacy.SOURCES}
    lookup.update({names[n]:roles for n,roles in legacy.SOURCES.items()})
    tasks = {(name,g):(ROOT.parent/name/f'part-{g}.json.gz',roles) for name,roles in lookup.items()
             for g in range(4)}
    files.update(p for p,_ in tasks.values())
    with ProcessPoolExecutor(4) as pool:
        packs,cpu = zip(*pool.map(work,tasks.values()))
    sessions = dict(zip(tasks,packs,strict=True))
    fit = model.train([[r for r,_ in sessions[k,g]['online']] for k in old.TRAIN for g in range(4)])
    model.MODEL.write_text(json.dumps(fit,allow_nan=False)+'\n')
    bank = json.loads(study.BANK.read_text())
    blobs = [subprocess.check_output(['git','show',k]) for k in (arc.report.optics.DESK,arc.report.arm.logs.SOURCE)]
    archive = json.loads((legacy.prior.ROOT/'results.json').read_text())
    assert [sha256(v).hexdigest() for v in blobs]==list(archive['blobs'].values())
    desk = list(model.review(arc.report.paired(*(StringIO(b.decode('utf-8-sig')) for b in blobs))))
    groups,stats,panels = {},{},dict(current=[],earlier=[])
    for name,roles in lookup.items():
        if name in old.TRAIN:
            continue
        for role in roles:
            label = name+'_'+role
            rows = groups[label] = []
            for g in range(4):
                data = sessions[name,g][role]
                output = model.stream((r for r,_ in data),bank,fit['w'])
                for (_,truth),prediction in zip(data,output,strict=True):
                    row = dict(truth,**prediction)
                    if 'deadline' in row:
                        row['original'] = row['deadline']-row['at']
                        if 'when' in row:
                            row['lead'] = row['deadline']-row['when']
                        else:
                            row.pop('rise')
                    rows.append(row)
            stats[label] = report(rows)
            panels['current' if name in TEST else 'earlier'].extend(rows)
    for k,rows in panels.items():
        s = stats[k] = report(rows)
        print(k,{j:v for j,v in s.items() if isinstance(v,int)},s['enough']['n'],s['enough']['mae'])
    contrasts = {n:legacy.contrast(*(groups[names[n]+'_'+role] for role in legacy.SOURCES[n])) for n in (1199,1214)}
    d = dict(groups=groups,stats=stats,desk=desk,contrasts=contrasts,cpu=process_time()-start+sum(cpu),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(contrasts,d['cpu'])


if __name__=='__main__':
    main()
