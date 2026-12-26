"""CL1259. Re-evaluate exact CL1254 crossing windows with new optical coverage."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean
from time import process_time
from . import edge_track

ROOT = Path('artifacts/cl1259_edge_track')
PARENT = ROOT.parent/'cl1254_side_future/results.json'


def estimates(r):
    model = edge_track.Track(r['delay_ms']*.001)
    return [model.observe(t['obs']) for t in r['trace']]


def score(rows):
    def metric(key):
        v = [r for r in rows if key in r['forecast']]
        def flag(r):
            return abs(r['forecast'][key])>=.06
        inner = [r for r in v if abs(r['target'])<.06]
        return dict(n=len(v),mae=mean(1000*abs(r['forecast'][key]-r['target']) for r in v) if v else None,
                    outside=len(v)-len(inner),flagged=sum(flag(r) for r in v if abs(r['target'])>=.06),
                    inside=len(inner),false=sum(flag(r) for r in inner))
    return dict(n=len(rows),**{k:metric(k) for k in ('raw','recent','hold','track')})


def main():
    start = process_time()
    prior = json.loads(PARENT.read_text())
    rows = []
    for g in range(4):
        data = json.load(gzip.open(ROOT.parent/f'cl1253_drop_start/part-{g}.json.gz'))
        for r in data:
            forecasts = estimates(r)
            if r['offer']==8:
                assert not any(forecasts)
            for c in prior['crossings']:
                if (r['seed'],r['role'])!=(c['seed'],c['source']):
                    continue
                idx = c['index']-1
                t = (r['contacts'][idx]['time'] if not c['miss'] else
                     next(e['t'] for e in prior['edges'] if (e['source'],e['seed'])==(r['role'],r['seed'])))
                i = round((t-c['lead']+.5)*30)
                assert abs(t-r['trace'][i]['obs']['now']-c['lead'])<1.e-8
                v = forecasts[i]
                assert v.get('raw')==(c['pred']['raw'] if c['pred'] else None)
                pair = idx>=3 and all(h['speed']>.05 and h['rise']>=.045 for h in r['contacts'][1:3])
                rows.append(dict(c,forecast=v,pair=pair))
    assert len(rows)==len(prior['crossings'])
    stats = {}
    for k in sorted(prior['stats']):
        selected = [r for r in rows if r['source']==k]
        stats[k] = dict(all=score(selected),exit=score([r for r in selected if r['miss']]),
                        after_pair=score([r for r in selected if r['miss'] and r['pair']]))
        a,b,c = stats[k].values()
        print(k,a['n'],a['track'],b['n'],b['raw']['n'],b['track'],c['n'],c['track']['n'])
    files = {Path(__file__),Path(edge_track.__file__),ROOT/'PROTOCOL.md',PARENT,*map(Path,prior['pins'])}
    result = dict(stats=stats,rows=rows,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
