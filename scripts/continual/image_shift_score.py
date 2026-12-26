"""CL1413. Match public image displacement from original and exported views."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time
import numpy as np

from . import image_shift as model, release_path as source, ready_feedback_score as export

ROOT = Path('artifacts/cl1413_image_shift')


def check(a,b):
    x,y = list(model.session(a)),list(model.session(b))
    for r,s in zip(x,y,strict=True):
        assert r['prior']==s['prior']
        for k in ('observed','ms'):
            if r[k] is None:
                assert s[k] is None
            else:
                assert abs(r[k]-s[k])<1.e-4
        if r['predicted']:
            np.testing.assert_allclose(list(r['predicted'].values()),list(s['predicted'].values()),atol=1.e-8)
        else:
            assert s['predicted'] is None
    return x


def generated(path):
    with gzip.open(path) as f:
        rows = json.load(f)[:8]
    a,b = [],[]
    for r in rows:
        marks = source.lens.sim_marks(r['detections'])
        _,samples = model.reader.native(export.convert(r))
        a.append((r['seed'],marks))
        b.append((r['seed'],[s[0] for s in samples]))
    return check(a,b)


def main():
    t = process_time()
    refs = [source.lens.DESK,model.reader.arm.logs.SOURCE]
    optical,joint = blobs = [subprocess.check_output(['git','show',ref]) for ref in refs]
    a = source.cover.physical(optical)
    b = model.reader.paired(StringIO(optical.decode()),StringIO(joint.decode()))
    real = check(a.items(),[(i,[m[0] for m in s]) for i,(_,s) in enumerate(b,51)])
    data = dict(desk=real)
    old = ROOT.parent/'cl1399_next_flight'
    paths = dict(repeat=old/'repeat',fresh=old/'fresh',independent=ROOT.parent/'cl1410_free_drop/flight')
    src = ROOT.parent/'cl1411_flight_persistence/results.json'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,json.loads(src.read_text())['pins']),
             *(Path(m.__file__) for m in (model,model.reader,source,source.lens,source.cover,export,model.memory))}
    for k,path in paths.items():
        parts = [path/'local'/f'part-{g}.json.gz' for g in range(4)]
        files.update(parts)
        data[k] = sum(map(generated,parts),[])
    stats = {k:model.summarize(v) for k,v in data.items()}
    for k,v in stats.items():
        print(k,v)
    result = dict(data=data,stats=stats,cpu=process_time()-t,
                  sources={k:sha256(v).hexdigest() for k,v in zip(refs,blobs,strict=True)},
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
