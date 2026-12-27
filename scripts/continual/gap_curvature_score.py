"""CL1669. Read-only replay on archived public traces. Receipts grade ages only."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np

from . import gap_curvature as model, grant_clock_score as study
from . import opening_replay

ROOT = Path('artifacts/cl1669_gap_curvature')
RESULT = ROOT/'results.json.gz'
LIFT = study.DESK.replace('optical.csv','readings.csv')


def desk(public):
    source = subprocess.check_output(['git','show',LIFT])
    public[LIFT] = sha256(source).hexdigest()
    traces = {}
    for r in csv.DictReader(source.decode().splitlines()):
        t,z = traces.setdefault(int(r['id']),([],[]))
        t.append(float(r['read_ms']))
        z.append(float(r['lift_mm']))
    for points,row in study.desk(public):
        yield row['seed'],points,traces[row['seed']],None


def simulated(panel,g,files):
    path = ROOT.parent/f'{study.SIM[panel]}{g}.json.gz'
    receipts = path.parent/(f'cost-carry-{g}.json' if panel=='switch' else f'cost-{g}.json')
    files.extend((path,receipts))
    batches = json.loads(receipts.read_bytes())['receipts']
    if panel in ('even','locked'):
        batches = batches['uniform' if panel=='even' else 'locked']['instant']
    if panel=='mixed':
        batches = batches['base']
    raw = json.loads(gzip.decompress(path.read_bytes()))
    for r,pack in zip(raw,batches,strict=True):
        if r['level'] is None:
            continue
        [(points,meta)] = list(study.simulated([r]))
        if not points:
            yield meta['seed'],[],None,None
            continue
        active = [v for v in r['trace'] if v['started'] and not v['stopped']]
        start = active[0]['obs']['now']
        t = [(v['obs']['now']-start)*1000 for v in active]
        enc = np.asarray([v['encoder'] for v in active])
        z = (enc-enc[:1])@opening_replay.LEVER
        ages = {}
        for d,(s,_,a,b) in zip(r['detections'],pack,strict=True):
            assert d['gate']['stamp']==s and a<=b<=s
            ages[(s-start)*1000] = 1000*(s-(a+b)/2)
        yield meta['seed'],points,(t,z),ages


def replay(stream):
    reader = model.Reader()
    rows = []
    for i,(key,points,motion,truth) in enumerate(stream):
        before = reader.predict()
        previous = reader.n
        lesson = reader.finish(points,motion) if motion else dict(reason='inactive')
        r = dict(seed=key,offer=i,past=previous,prior=before,**lesson)
        if truth and 'local' in r:
            r['age'] = mean(truth[t] for t in r['times'])
        rows.append(r)
    return dict(rows=rows,final=model.final(reader))


def summarize(groups):
    rows = [r for g in groups for r in g['rows']]
    usable = [r for r in rows if 'local' in r]
    counts = {k:sum(r.get('reason')==k for r in rows) for k in ('inactive','missing_pair','short')}
    summary = dict(offers=len(rows),missing=counts,usable=len(usable),
        ambiguous=sum(r['witness']['ambiguous'] for r in usable),
        unique=sum(sum(r['witness']['unique']) for r in usable),
        plausible=sum(bool(r['plausible']) for r in usable),
        edge=sum(r['local']['nominal'] in (10,70) for r in usable),
        rms={k:mean(r[k] for r in usable) for k in ('minimum','fixed','stationary')})
    def error(seq):
        if not seq:
            return dict(n=0)
        estimates = dict(fixed=[40]*len(seq),local=[r['local']['nominal'] for r in seq],
                        **{k:[r['prior'][k] for r in seq] for k in model.SCALES})
        errors = {k:[abs(a-r['age']) for a,r in zip(v,seq,strict=True)] for k,v in estimates.items()}
        return dict(n=len(seq),mae={k:mean(v) for k,v in errors.items()},
                    wins=sum(x<y for x,y in zip(errors['nominal'],errors['fixed'],strict=True)),
                    losses=sum(x>y for x,y in zip(errors['nominal'],errors['fixed'],strict=True)))
    sim = [r for r in usable if 'age' in r]
    if sim:
        summary.update(first=error([r for r in sim if r['offer']==0]),
                       later=error([r for r in sim if r['offer']>0]),
                       informed=error([r for r in sim if r['past']]),all=error(sim))
    return summary


def compute():
    files = [Path(__file__),Path(model.__file__),Path(study.__file__),Path(study.clock.__file__),
             Path(opening_replay.__file__),Path(study.view.__file__),Path(study.view.lens.__file__),
             Path(study.arc_belief.__file__),Path(study.view.cpu.__file__),ROOT/'PROTOCOL.md',
             Path(__file__).with_name('setup_lesson_play.py')]
    public = {}
    groups = dict(desk=[replay(desk(public))])
    for panel in study.SIM:
        groups[panel] = [replay(simulated(panel,g,files)) for g in range(4)]
    stats = {k:summarize(batches) for k,batches in groups.items()}
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    return dict(groups=groups,stats=stats,pins=pins,public=public)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    data = compute()
    cpu = study.view.cpu.cpu()
    if args.record:
        with RESULT.open('xb') as f:
            f.write(gzip.compress(json.dumps(dict(data,cpu=cpu),allow_nan=False,
                                             separators=(',',':')).encode(),mtime=0))
    else:
        saved = json.loads(gzip.decompress(RESULT.read_bytes()))
        del saved['cpu']
        assert data==saved
    for k,v in data['stats'].items():
        print(k,v['usable'],v['ambiguous'],v.get('later'))
    print('CPU',cpu)


if __name__=='__main__':
    main()
