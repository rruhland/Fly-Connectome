"""CL1417. Distill past public startup estimates into a passive wrist prior."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path('artifacts/cl1417_wrist_prior')
HISTORIES = (1006,1012,1025,1029,1036,1052,1056,1072,1078,1082,1094,1096,1117,1122,1136,
             1140,1142,1146,1159,1164,1170,1175,1184,1199,1238,1253,1321)
SIZES = (1,2,6)


def first(path):
    # Stop after the first complete record of each history.
    with gzip.open(path) as stream:
        buf = b''
        while block:=stream.read(131072):
            buf += block
            try:
                return json.JSONDecoder().raw_decode(buf.decode().lstrip()[1:].lstrip())[0]
            except (ValueError,UnicodeDecodeError):
                continue
    raise ValueError(path)


def examples(files):
    rows,views,seeds = [],set(),set()
    for n in HISTORIES:
        for path in sorted(ROOT.parent.glob(f'cl{n}_*/part-*.json.gz')):
            files.add(path)
            r = first(path)
            x = r['x']['wrist']
            if not x or r['seed'] in seeds or tuple(x) in views:
                continue
            assert r['offer']==0 and r['warm'] and r['cue']['method'] in ('relative','fixed')
            rows.append(dict(seed=r['seed'],x=x,y=r['estimate'],source=n))
            views.add(tuple(x))
            seeds.add(r['seed'])
    return rows


def fit(rows,width=6):
    x = np.array([r['x'][:width] for r in rows])
    y = np.array([r['y'] for r in rows])
    m,s = x.mean(0),x.std(0)
    z = (x-m)/s
    w = np.linalg.solve(z.T@z+4*np.eye(width),z.T@(y-y.mean()))
    return dict(center=m.tolist(),scale=s.tolist(),offset=float(y.mean()),w=w.tolist())


def estimate(model,x):
    if not x:
        return 0.
    z = (np.array(x[:len(model['w'])])-model['center'])/model['scale']
    return float(model['offset']+z@model['w'])


def test(rows,models,path,files,reference=None):
    seen = {r['seed'] for r in rows}
    result = []
    for g in range(4):
        p = path/'local'/f'part-{g}.json.gz'
        files.add(p)
        r = first(p)
        assert r['seed'] not in seen
        if reference is None:
            active = r['estimate']
        else:
            assert reference[g]['seed']==r['seed'] and r['estimate']==0.
            active = reference[g]['active']
        x = r['x']['wrist']
        pred = [0.,active,*[estimate(m,x) for m in models]]
        result.append(dict(seed=r['seed'],x=x,pred=pred,active=active,angle=r['angle']))
    return result


def metrics(rows):
    pred = np.array([r['pred'] for r in rows])
    y = np.array([r['angle'] for r in rows])[:,None]
    return dict(n=len(y),error=abs(pred-y).mean(0).tolist(),teacher=abs(pred-pred[:,1:2]).mean(0).tolist(),
                correct=(pred*y>0).sum(0).tolist(),within=(abs(pred-y)<=1).sum(0).tolist())


def main():
    t = process_time()
    src = ROOT.parent/'cl1415_tilt_record/results.json'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,json.loads(src.read_text())['pins'])}
    rows = examples(files)
    models = [fit(rows,k) for k in SIZES]
    print('training',len(rows),flush=True)
    older = ROOT.parent/'cl1412_steady_grip'
    samples = {k:test(rows,models,older/k,files) for k in ('repeat','fresh')}
    samples['fixed'] = test(rows,models,ROOT.parent/'cl1414_fixed_handle/posterior',files)
    samples['passive'] = test(rows,models,ROOT.parent/'cl1416_still_start/posterior',files,samples['fixed'])
    stats = {k:metrics(v) for k,v in samples.items()}
    for k,v in stats.items():
        print(k,v)
    gate = all(v['error'][-1]<v['error'][0] for v in stats.values()) and stats['passive']['correct'][-1]==4
    d = dict(training=rows,models=models,samples=samples,stats=stats,gate=gate,cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(gate,d['cpu'])


if __name__=='__main__':
    main()
