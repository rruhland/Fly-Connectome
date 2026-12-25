"""CL1010. Reversal timing and repeated changes of direction by joint."""
from pathlib import Path
from statistics import mean
from time import process_time

from . import follow_turns as run
from .follow_turns import ROOT,ROLES,load,digest,worker


def summarize(rows,k,window):
    frames = [r['data'][k][window] for r in rows]
    times = [v for r in frames for v in r['times']]
    return dict(adjacent=sum(r['adjacent'] for r in frames),
                turns=sum(map(len,times)),repeat=sum(max(0,len(t)-1) for t in times),
                fast=sum(b-a<=6 for t in times for a,b in zip(t,t[1:])),
                axis=[sum(len(r['times'][j]) for r in frames) for j in range(5)],
                ratio=mean(r['ratio'] for r in frames))


def grade(rows):
    def summary(sub):
        return {w:{k:summarize(sub,k,w) for k in ROLES} for w in ('approach','extended')}
    d = summary(rows)
    a,b = (d['extended'][k] for k in ('carry','lead0'))
    coverage = sum(r['m']>=r['n']+5 for r in rows)
    checks = {f:a[f]<=1.1*b[f] for f in ('adjacent','turns','repeat','fast','ratio')}
    checks['coverage'] = coverage>=.9*len(rows)
    return dict(metrics=d,checks=checks,coverage=coverage,complete=sum(r['m']==46 for r in rows),
                by_drive=[summary([r for r in rows if r['body']==i]) for i in range(4)])


def main():
    begin = process_time()
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md'}
    parts = [load(ROOT/f'case-{i}.json.gz',files) for i in range(4)]
    rows = [r for p in parts for r in p['rows']]
    assert len(rows)==len({(r['id'],r['leg'],r['body']) for r in rows})==732
    d = grade(rows)
    assert [d['metrics']['approach'][k]['adjacent'] for k in ROLES]==[310,557,563]
    d.update(cpu=sum(p['cpu'] for p in parts)+process_time()-begin,
             pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    worker._write(ROOT/'results.json',d)
    print(d['checks'],d['coverage'],d['complete'],d['metrics'],d['cpu'])


if __name__=='__main__':
    main()
