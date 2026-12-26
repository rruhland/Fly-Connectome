"""CL1355. Counterbalance response grouping with rate and order controls."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import infer_body_score as prior
from .infer_body_score import BOUNCE,SOURCE,records,profile

ROOT = Path('artifacts/cl1355_response_group')


def blocks(points,sim,desk,stride,reverse):
    table = [(k,tape[::stride]) for k,tape in points]
    out = []
    for suffix,a,b,c in [('',table[:3],sim[:4],desk[:10]),('_return',table[3:],sim[4:],desk[10:])]:
        out.append(('table'+suffix,a))
        pair = [('sim'+suffix,b),('desk'+suffix,c)]
        out.extend(pair[::-1] if reverse else pair)
    return out


def summarize(runs):
    result = {}
    for key in runs[0]:
        stats = {w:prior.average_histories([r[key][w] for r in runs]) for w in ('first','early','all','coast')}
        stats['writes'] = [[row['write'] for row in r[key]['rows']] for r in runs]
        result[key] = stats
        print(key, [sorted(set(str(i) for i in choices)) for choices in stats['writes']],
              [round(stats['all'][k],5) for k in ('recall','pooled','known')])
    return result


def main():
    start = process_time()
    src = prior.ROOT/'results.json'
    base = json.loads(src.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,*map(Path,base['pins'])}
    with gzip.open(SOURCE) as f:
        games = json.load(f)['games']
    saved = profile.logs.recorded()
    assert {profile.logs.SOURCE:sha256(saved.encode()).hexdigest()}==base['recordings']
    desk = list(profile.logs.read(StringIO(saved)))
    intervals = [t[0]-s[0] for _,tape in desk for s,t in zip(tape,tape[1:])]
    d = dict(recordings=base['recordings'],desk_ms=np.percentile(intervals,[5,50,95]).tolist())
    for stride,reverse in [(1,False),(2,False),(1,True),(2,True)]:
        name = f"table{60//stride}_"+('desk' if reverse else 'sim')
        runs = []
        for g in range(4):
            path = BOUNCE/'new'/'initial'/f'part-{g}.json.gz'
            with gzip.open(path) as f:
                sim = [(r['seed'],profile.native(records.convert(r))) for r in json.load(f)[:8]]
            points = [(i,prior.prior.opening(games[i])) for i in range(6*g,6*g+6)]
            seq = blocks(points,sim,desk,stride,reverse)
            run = base['runs'][g] if name=='table60_sim' else prior.run(seq)
            for k,group in seq:
                assert [(r['key'],r['n_all']) for r in run[k]['rows']]==[(i,len(t)-1) for i,t in group]
            runs.append(run)
        print(name)
        d[name] = dict(stats=summarize(runs),runs=runs)
    d.update(cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                           for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
