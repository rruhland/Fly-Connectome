"""CL1407. Test the offline reader with no repository imports on extracted examples."""
from hashlib import sha256
import gzip
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

import numpy as np

from . import servo_review as tool, servo_distribution_score as scored

ROOT = Path('artifacts/cl1407_servo_review')


def example(row):
    data = scored.source.export.convert(row)
    data['home'] = [0.]*5
    limit = float(np.deg2rad(tool.STEP*34))
    data['limits'] = [[-limit,limit]]*5
    return data


def build(files,raw,earlier,examples):
    later = '\n'.join(s for s in raw.splitlines() if s.startswith('id,') or int(s.split(',')[0])>=51)+'\n'
    contents = {'review.py':b'from motion.servo_review import main\n\nif __name__=="__main__":\n    main()\n',
                'motion/__init__.py':b'','motion/table.json':tool.servo.PRIOR.read_bytes(),
                'START.md':(ROOT/'START.md').read_bytes(),'later.csv':later.encode(),
                'earlier.json':json.dumps(earlier,allow_nan=False).encode()}
    files.add(tool.servo.PRIOR)
    for k,r in enumerate(examples):
        contents[f'example/drop-{k}.json'] = json.dumps(r,allow_nan=False).encode()
    for name in ('hold_forecast','cross_axis','feedback_motion','servo_state','servo_profile',
                 'servo_distribution','servo_review'):
        src = Path(__file__).with_name(name+'.py')
        files.add(src)
        contents['motion/'+src.name] = src.read_bytes()
    target = ROOT/'servo-review.zip'
    with ZipFile(target,'w') as z:
        for k,v in contents.items():
            entry = ZipInfo('servo-review/'+k)
            entry.external_attr = 0o100644 << 16
            z.writestr(entry,v,compress_type=ZIP_DEFLATED)
    files.add(target)
    return target


def main():
    t = process_time()
    src = scored.ROOT/'results.json'
    prior = json.loads(src.read_text())
    files = {src,ROOT/'START.md',ROOT/'PROTOCOL.md',Path(__file__),*map(Path,prior['pins'])}
    raw = tool.servo.logs.recorded()
    assert sha256(raw.encode()).hexdigest()==prior['digest']
    d = tool.restore(None)
    records = list(tool.servo.logs.read(StringIO(raw)))
    for _,tape in records[:10]:
        tool.evaluate(d,tape)
    saved = tool.save(d)
    rows = [tool.evaluate(d,tape) for _,tape in records[10:]]
    with gzip.open(scored.source.run.ROOT/'repeat/local/part-0.json.gz') as f:
        examples = [example(r) for r in json.load(f)[:2]]
    path = build(files,raw,saved,examples)
    with TemporaryDirectory() as temp:
        with ZipFile(path) as z:
            z.extractall(temp)
        cwd = Path(temp)/'servo-review'
        def call(*args):
            return subprocess.run([sys.executable,'review.py',*args,'--json'],cwd=cwd,text=True,capture_output=True,
                                  env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'})
        p = call('later.csv','--resume','earlier.json','--save','updated.json')
        assert not p.returncode,p.stderr
        desk = json.loads(p.stdout)
        for expected,row in zip(rows,desk['rows'],strict=True):
            assert all(v==row[k] for k,v in expected.items())
        assert tool.save(d)==json.loads((cwd/'updated.json').read_text())
        assert abs(desk['summary']['mae']-prior['sets']['resumed']['stats']['all']['local']['mae'])<1.e-12
        q = call('example','--save','sim.json')
        assert not q.returncode,q.stderr
        synthetic = json.loads(q.stdout)
        assert synthetic['summary']['with_limits']==2
        assert call('example','--resume','sim.json').returncode
        before = (cwd/'sim.json').read_bytes()
        assert call('example','--save','sim.json').returncode and (cwd/'sim.json').read_bytes()==before
        for file in (cwd/'example').glob('*.json'):
            data = json.loads(file.read_text())
            del data['limits']
            file.write_text(json.dumps(data))
        unbounded = json.loads(call('example').stdout)
        assert not unbounded['summary']['with_limits']
        assert unbounded['summary']['mae']==synthetic['summary']['mae']
    result = dict(desk=desk,examples=synthetic,cpu=process_time()-t,source=prior['source'],digest=prior['digest'],
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(desk['summary'],synthetic['summary'],result['cpu'])


if __name__=='__main__':
    main()
