"""CL1392. Validate the offline replay kit and its response prior on recorded motion."""
import gzip
from hashlib import sha256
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

from . import pitch_stream as reader, local_pitch as play, ready_feedback_score as export
from . import ready_return as motor, ready_report as report
from .pitch_stream import arm

ROOT = Path('artifacts/cl1392_ready_kit')
MODULES = ('hold_forecast','cross_axis','arm_profile','response_check','paddle_future',
           'desk_landmarks','ready_report','opening_replay','observed_power','arc_crossing',
           'ready_feedback','ready_return','pitch_stream')


def build(files,examples):
    contents = {'START.md':(ROOT/'START.md').read_bytes(),'scripts/__init__.py':b'',
                'scripts/continual/__init__.py':b'',
                'replay.py':b'from scripts.continual.pitch_stream import main\n\nif __name__=="__main__":\n    main()\n'}
    for name,record in zip(('first','second'),examples,strict=True):
        contents[name+'/drop.json'] = json.dumps(record,allow_nan=False).encode()
    for src in [motor.POLICY,arm.PRIOR,reader.base.MODEL,
                *(Path(__file__).with_name(k+'.py') for k in MODULES)]:
        files.add(src)
        contents[str(src.resolve().relative_to(Path.cwd()))] = src.read_bytes()
    path = ROOT/'ready-replay.zip'
    with ZipFile(path,'w') as z:
        for k,v in contents.items():
            entry = ZipInfo('ready-replay/'+k)
            entry.external_attr = 0o100644 << 16
            z.writestr(entry,v,compress_type=ZIP_DEFLATED)
    files.add(path)
    return path


def validate(path,examples):
    with TemporaryDirectory() as temp:
        with ZipFile(path) as z:
            z.extractall(temp)
        cwd = Path(temp)/'ready-replay'
        def invoke(*args):
            env = {k:v for k,v in os.environ.items() if k!='PYTHONPATH'}
            return subprocess.run([sys.executable,'replay.py',*args,'--json'],cwd=cwd,
                                  env=env,text=True,capture_output=True)
        session = reader.Session()
        result = []
        for item,args in zip(examples,[('first','--save','arm.json'),('second','--resume','arm.json')],strict=True):
            out = invoke(*args)
            assert out.returncode==0,out.stderr
            row, = json.loads(out.stdout)['rows']
            assert row==session.replay(item)
            result.append(len(row['proposals']))
        memory = (cwd/'arm.json').read_bytes()
        bad = invoke('first','--save','arm.json')
        assert bad.returncode and 'File exists' in bad.stderr and (cwd/'arm.json').read_bytes()==memory
        return result


def metric(tapes,initial,learn=True):
    # Keep the same coefficients throughout each drop as in the local motor.
    profile = arm.Profile(initial)
    errors = []
    for key,tape in tapes:
        rows = profile.follow(tape,learn=False)
        e = abs(np.array([np.subtract(x['prediction'],x['change']) for x in rows]))
        errors.append(dict(id=key,mae=float(e.mean()),opening=float(e[:5].mean()),n=len(e)))
        if learn:
            profile.follow(tape)
    def summary(rows):
        return dict(opening=float(np.mean([x['opening'] for x in rows])),
                    mae=float(np.average([x['mae'] for x in rows],weights=[x['n'] for x in rows])))
    return dict(rows=errors,first=summary(errors[:1]),later=summary(errors[1:]),all=summary(errors))


def main():
    t = process_time()
    source = ROOT.parent/'cl1390_pitch_stream/results.json'
    files = {Path(__file__),ROOT/'START.md',ROOT/'PROTOCOL.md',source,*map(Path,json.loads(source.read_text())['pins'])}
    raw = arm.logs.recorded()
    recordings = list(arm.logs.read(StringIO(raw)))
    assert [int(k) for k,_ in recordings]==list(range(41,59))
    history = arm.Profile()
    for _,tape in recordings[:10]:
        history.follow(tape)
    test = recordings[10:]
    results = dict(desk=metric(test,history.save()),table=metric(test,None),frozen=metric(test,None,False))
    for g in range(4):
        path = play.ROOT/'local'/f'part-{g}.json.gz'
        files.add(path)
        with gzip.open(path) as f:
            rows = json.load(f)
        records = [export.convert(r) for r in rows[:8]]
        prior = arm.Profile()
        for record in records:
            if record['active'] is not None:
                prior.follow(report.native(record)[0])
        results['sim'+str(g)] = metric(test,prior.save())
        if not g:
            examples = records[:2]
    count = validate(build(files,examples),examples)
    for k,v in results.items():
        print(k,v['first'],v['all'])
    result = dict(results=results,examples=count,cpu=process_time()-t,
                  source=arm.logs.SOURCE,digest=sha256(raw.encode()).hexdigest(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(count,result['cpu'])


if __name__=='__main__':
    main()
