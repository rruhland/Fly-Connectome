"""CL1393. Continuous lift changes and proximity to the scoring boundary."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time
from statistics import mean

ROOT = Path('artifacts/cl1393_lift_margin')


def compare(panel,files):
    records = []
    src = panel/'results.json'
    data = json.loads(src.read_text())
    files.add(src)
    for g in range(4):
        branches = []
        for k in ('local','frozen'):
            p = panel/k/f'part-{g}.json.gz'
            assert sha256(p.read_bytes()).hexdigest()==data['pins'][str(p)]
            files.add(p)
            with gzip.open(p) as f:
                branches.append(json.load(f)[:8])
        for a,b in zip(*branches,strict=True):
            assert a['seed']==b['seed'] and a['level']==b['level']
            def values(r):
                hits = r['contacts'][1:]
                height = [1000*x['rise'] for x in hits]
                def n(mm):
                    i = 0
                    for x in hits:
                        if x['speed']<=.05 or x['rise']<mm/1000:
                            break
                        i += 1
                    return i
                return dict(second=height[0] if height else 0.,third=height[1] if len(height)>1 else 0.,
                            runs=[n(mm) for mm in range(35,56,5)])
            u,v = values(a),values(b)
            for k,r in zip(('local','frozen'),(u,v),strict=True):
                assert r['runs'][2]==data['statistics'][k]['runs'][str(a['seed'])]
            records.append(dict(seed=a['seed'],g=g,j=a['offer'],level=a['level'],local=u,frozen=v))
    def report(group):
        def rise(k):
            d = [r['local'][k]-r['frozen'][k] for r in group]
            return dict(mean=mean(d),up=sum(x>0 for x in d),down=sum(x<0 for x in d))
        return dict(n=len(group),second=rise('second'),third=rise('third'),
                    **{k:[sum(r[k]['runs'][i] for r in group) for i in range(5)] for k in ('local','frozen')})
    return dict(rows=records,all=report(records),rooms=[report([r for r in records if r['g']==g]) for g in range(4)],
                phases={k:report([r for r in records if r['j'] in js]) for k,js in
                        dict(first=[0],later=range(1,8),switch=[2,5],other=[1,3,4,6,7]).items()},
                materials={level:report([r for r in records if r['level']==level])
                           for level in sorted({r['level'] for r in records})})


def main():
    t = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    out = {}
    for tag in ('cl1389_local_pitch','cl1391_local_rooms'):
        d = out[tag] = compare(ROOT.parent/tag,files)
        print(tag,d['all'],d['phases']['later'],[round(s['second']['mean'],2) for s in d['rooms']])
        print(d['materials'])
    result = dict(studies=out,cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
