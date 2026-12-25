"""CL1061. Compare every calibration on all four arm responses."""
from pathlib import Path
from time import process_time
import numpy as np
from . import opening_sample as sample
from .opening_sample import ROOT,source,live,engine,GRID,ORDER,PITCH,posterior,worker,digest


def estimate(priors,likelihood):
    return (posterior(priors,likelihood).T@GRID).tolist()


def grade(rows):
    error = {}
    for name,records in [('all',rows),('scheduled',[r for r in rows if r['scheduled']])]:
        error[name] = {}
        for k in records[0]['pred']:
            e = abs(np.array([r['pred'][k] for r in records])-[r['truth'] for r in records])
            error[name][k] = dict(mae=float(e.mean()),axes=e.mean(axis=0).tolist())
    passed = all(v['bank']['mae']<min(p['mae'] for k,p in v.items() if k!='bank') for v in error.values())
    return dict(errors=error,passed=passed and error['scheduled']['bank']['mae']<.23)


def main():
    start = process_time()
    files = {Path(__file__),Path(sample.__file__),ROOT/'PROTOCOL.md'}
    limits = engine.motor.Motor(False).limits
    bank = sample.Reader(limits,live.lessons(files))
    bank.begin()
    cpu = 0.
    for slot in range(4):
        data = worker._read(ROOT/f'case-{slot}.json.gz')
        assert all(digest(f)==v for f,v in data['pins'].items())
        files.update(map(Path,data['pins']))
        cpu += data['cpu']
    rows = []
    for j,r in enumerate(sample.samples(files)):
        assert j==r['index']
        seed,cmd = list(sample.commands(j%4,limits,files))[j//4]
        assert seed==r['seed']
        np.testing.assert_array_equal(cmd[:sample.N],r['u'])
        evidence = [sample.evidence(limits,r['ref'],r['u'],q) for q in r['q']]
        for i,v in enumerate(evidence):
            pred = dict(bank=estimate(bank.priors,v),current=estimate(bank.priors[:1],v),
                        none=estimate(bank.priors,np.ones_like(v)),wrong=estimate(bank.priors,evidence[i^2]))
            rows.append(dict(i=j,drive=i,scheduled=ORDER[j]==i,truth=source.strength(i)[PITCH].tolist(),pred=pred))
    assert len(rows)==48
    result = grade(rows)
    result.update(rows=rows,cpu=cpu+process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):
                  digest(p) for p in files})
    worker._write(ROOT/'results.json',result)
    print(result['passed'],result['cpu'],result['errors'])


if __name__=='__main__':
    main()
