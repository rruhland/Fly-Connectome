"""CL1105. Convert predictions from external frame stamps into motor time."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean,median
from time import process_time

ROOT = Path('artifacts/cl1105_stamp_clock')
SOURCE = ROOT.parent/'cl1104_turn_clock/results.json'
ROLES = ('player','stamp','fixed','startup','rotated','blend')


def player(trace,read):
    at = next(t for t in trace if abs(t['i']/30-read)<1.e-8)
    e = at['effect']
    chosen = e['request'] if e['n']==1 and e['request'] else at['opening']
    return None if not chosen else 1000*(chosen['time']-.5)


def predictions(estimate,stamp,age,other):
    return dict(player=estimate,stamp=stamp,fixed=stamp-50,startup=stamp-age,rotated=stamp-other,
                blend=None if estimate is None else (stamp-age+estimate)/2)


def rows(n,d,files):
    root = next(ROOT.parent.glob(f'cl{n}_*'))
    p = root/'results.json'
    files.add(p)
    check = json.loads(p.read_bytes())
    ages = [s['external'] for s in check['starts']]
    source = {r['seed']:r for r in d['rows'][str(n)]}
    for g in range(4):
        path = root/f'part-{g}.json.gz'
        assert path in files
        for r in json.loads(gzip.decompress(path.read_bytes())):
            if r['role']!='carry' or r['level'] is None:
                continue
            s = source.pop(r['seed'])
            row = dict(seed=r['seed'],g=g,j=r['offer'],age=ages[g],active=s['activated'])
            if 'decision' in s:
                begin = next(t['gate']['read'] for t in r['detections'] if t['gate']['verified'])
                assert r['delay_ms']==ages[g]
                read = begin+s['decision']/1000
                estimate = player(r['trace'],read)
                if estimate is not None:
                    estimate -= 1000*begin
                row['pred'] = predictions(estimate,s['at']['frozen'],ages[g],ages[(g+1)%4])
                if 'collision' in s:
                    hit = r['contacts'][1]
                    assert abs(1000*(hit['time']-begin)-s['collision'])<1.e-8
                    row.update(target=s['collision'],lead=s['collision']-s['decision'],
                               won=hit['speed']>.05 and hit['rise']>=.045)
            yield row
    assert not source


def stats(seq):
    valid = [r for r in seq if 'target' in r and None not in r['pred'].values()]
    def measure(k):
        diff = [r['pred'][k]-r['target'] for r in valid]
        if not diff:
            return dict(n=0)
        return dict(n=len(diff),mae=mean(map(abs,diff)),bias=mean(diff),worst=max(map(abs,diff)),
                    within_frame=sum(abs(x)<=1000/30 for x in diff))
    scores = {k:measure(k) for k in ROLES}
    tests = {}
    for a,b in [('startup','player'),('startup','fixed'),('startup','rotated'),('blend','player')]:
        if valid:
            gains = [sum(abs(r['pred'][b]-r['target'])-abs(r['pred'][a]-r['target'])
                     for r in valid if r['g']==i) for i in range(4)]
            tests[a+'_'+b] = dict(gains=gains,omit=sum(gains)-max(gains),
                      passed=scores[a]['mae']<=.9*scores[b]['mae'] and sum(gains)>max(gains))
    return dict(n=len(seq),active=sum(r['active'] for r in seq),available=len(valid),scores=scores,
                checks=tests,lead=median(r['lead'] for r in valid) if valid else None,
                ample=sum(r['lead']>=100 for r in valid))


def main():
    t = process_time()
    d = json.loads(SOURCE.read_bytes())
    files = {SOURCE,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,d['pins'])}
    records = {n:list(rows(n,d,files)) for n in (1094,1096)}
    summary = {}
    for n,v in records.items():
        summary[n] = dict(all=stats(v),first=stats([r for r in v if not r['j']]),
                          later=stats([r for r in v if r['j']]),lost=stats([r for r in v if r.get('won') is False]),
                          groups=[stats([r for r in v if r['g']==i]) for i in range(4)])
        print(n,[(k,round(m.get('mae',0),2)) for k,m in summary[n]['all']['scores'].items()])
    out = dict(rows=records,stats=summary,cpu=process_time()-t,
               pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
