"""CL1263. Transfer a three-read movement forecast to previously recorded activations."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import live_travel as model

ROOT = Path('artifacts/cl1263_live_travel')
IDS = ['51','52','53','54','55','57','58']


def replay(path,role):
    with gzip.open(path) as f:
        for r in json.load(f):
            if r['role']!=role or r['offer']>=8:
                continue
            start = next((j for j,t in enumerate(r['trace']) if t['started']),None)
            if start is None:
                continue
            origin = np.asarray(r['prefix']['origin'][1:4])
            zero = np.asarray(r['trace'][start]['encoder'])
            yield str(r['seed']),[(1000*i/30,np.subtract(t['issued'][1:4],origin),
                                   np.subtract(t['encoder'],zero)) for i,t in enumerate(r['trace'][start:])]


def benchmark(sets,weights):
    allrows,entries = [],[]
    for room,trials in enumerate(sets):
        memory = model.Stream(weights)
        for i,(key,tape) in enumerate(trials):
            rows = [dict(r,first=i==0,room=room) for r in memory.follow(key,tape)]
            allrows.extend(rows)
            entries.append(dict(id=key,room=room,incomplete=len(memory.queue),**model.summary(rows)))
    scores = dict(all=model.summary(allrows),first=model.summary([r for r in allrows if r['first']]),
                  later=model.summary([r for r in allrows if not r['first']]),entries=entries)
    turns = [r for r in allrows if r['kind']=='turn']
    for field in ('id','room'):
        groups = sorted({r[field] for r in turns})
        if len(groups)<2:
            continue
        def gain(rows,k):
            return sum(abs((r['pred'][k]-r['actual'])@model.LEVER) for r in rows)
        outside = {}
        for k in ('impulse','frozen','cold','reset','still','table'):
            by = {g:[r for r in turns if r[field]==g] for g in groups}
            best = max(groups,key=lambda g:gain(by[g],k)-gain(by[g],'online'))
            rest = [r for r in turns if r[field]!=best]
            outside[k] = dict(exclude=best,fraction=float(1-gain(rest,'online')/gain(rest,k)))
        scores['outside_'+field] = outside
    return scores


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',model.arm.PRIOR,*[Path(p) for p in (
        __file__,model.__file__,model.arm.__file__,model.arm.logs.__file__)]}
    files.update(Path('scripts/continual')/(n+'.py') for n in ('opening_replay','cross_axis','turn_travel'))
    def sources(directory,role):
        paths = [ROOT.parent/directory/f'part-{g}.json.gz' for g in range(4)]
        files.update(paths)
        return [list(replay(p,role)) for p in paths]
    train = model.Stream(np.zeros((3,model.N)))
    for trials in sources('cl1251_clip_play','online'):
        for key,tape in trials:
            train.follow(key,tape)
    w = train.online.weights()
    dest = ROOT/'fit.json'
    dest.write_text(json.dumps(dict(weights=w.tolist(),n=train.online.n),allow_nan=False)+'\n')
    files.add(dest)
    sim = benchmark(sources('cl1253_drop_start','balanced'),w)
    recorded = model.arm.logs.recorded()
    trials = [(k,tape) for k,tape in model.arm.logs.read(StringIO(recorded)) if k in IDS]
    assert [k for k,_ in trials]==IDS
    real = benchmark([trials],w)
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    out = dict(pins=pins,recorded=model.arm.logs.SOURCE,digest=sha256(recorded.encode()).hexdigest(),
               real=real,sim=sim,cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
