"""CL1451. Build and verify a standalone archive of the CL1450 offline reader."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path('artifacts/cl1451_receipt_bundle')
NAME = 'receipt-bundle'
TARGET = ROOT/(NAME+'.zip')
EXAMPLES = Path('artifacts/cl1300_ready_feedback/example')
SOURCES = ('hold_forecast cross_axis arm_profile response_check paddle_future desk_landmarks '
           'ready_report opening_replay observed_power arc_crossing ready_feedback ready_return '
           'pitch_stream next_pitch renew_stream receipt_identity').split()
PARAMETERS = ('cl952_body_recheck/priors.json', 'cl1300_ready_feedback/model.json',
              'cl1386_return_play/policy.json', 'cl1398_gradual_drive/fit.json')


def inputs():
    paths = [Path('scripts/continual')/(name+'.py') for name in SOURCES]
    paths.extend(Path('artifacts')/name for name in PARAMETERS)
    mapping = {p.as_posix():p for p in paths}
    mapping['README.md'] = ROOT/'README.md'
    for i in range(2):
        name = f'drop-{i}.json'
        mapping['example/'+name] = EXAMPLES/name
    return mapping


def build():
    files = {name:path.read_bytes() for name,path in inputs().items()}
    files.update({'scripts/__init__.py':b'', 'scripts/continual/__init__.py':b'',
                  'replay.py':b'from scripts.continual.receipt_identity import main\n\nif __name__ == "__main__":\n    main()\n'})
    buf = BytesIO()
    with ZipFile(buf,'w') as archive:
        for name,content in sorted(files.items()):
            member = ZipInfo(NAME+'/'+name)
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            archive.writestr(member,content,compress_type=ZIP_DEFLATED)
    return buf.getvalue()


def check(data):
    env = {k:v for k,v in os.environ.items() if k!='PYTHONPATH'}
    def call(cwd,*args,fail=False):
        p = subprocess.run([sys.executable,'-B',*args],cwd=cwd,env=env,capture_output=True)
        assert p.returncode==(2 if fail else 0),p.stderr
        return p.stderr if fail else p.stdout

    with TemporaryDirectory() as stage:
        with ZipFile(BytesIO(data)) as archive:
            archive.extractall(stage)
        cwd = Path(stage)/NAME
        reference = Path(stage)/'reference.json'
        original = call(Path.cwd(),'-m','scripts.continual.receipt_identity',str(EXAMPLES),
                        '--json','--save',str(reference))
        extracted = call(cwd,'replay.py','example','--json','--save','whole.json')
        assert original==extracted
        saved = reference.read_bytes()
        assert saved==(cwd/'whole.json').read_bytes()
        summary = call(cwd,'replay.py','example').decode()
        assert summary==call(Path.cwd(),'-m','scripts.continual.receipt_identity',str(EXAMPLES)).decode()
        split = []
        for i,folder in enumerate(('first','later')):
            path = cwd/folder
            path.mkdir()
            example = cwd/f'example/drop-{i}.json'
            (path/example.name).write_bytes(example.read_bytes())
            options = ['--resume','history.json','--save','continued.json'] if i else ['--save','history.json']
            out = call(cwd,'replay.py',folder,'--json',*options)
            split.extend(json.loads(out)['rows'])
        assert split==json.loads(original)['rows']
        assert (cwd/'continued.json').read_bytes()==saved
        duplicate = call(cwd,'replay.py','later','--resume','continued.json','--save','bad.json',fail=True)
        assert b'Repeated Ready record' in duplicate and not (cwd/'bad.json').exists()
        call(cwd,'replay.py','first','--save','continued.json',fail=True)
        assert (cwd/'continued.json').read_bytes()==saved
        return dict(summary=summary.splitlines(),lessons=[r['lesson'] for r in split],
                    proposals=[len(r['proposals']) for r in split],
                    json_sha256=sha256(original).hexdigest(),history_sha256=sha256(saved).hexdigest(),
                    same_json=True,same_split=True,same_history=True,reimport_rejected=True,overwrite_rejected=True)


def main():
    import numpy
    data = build()
    verified = check(data)
    files = [*inputs().values(),Path('scripts/continual/receipt_bundle.py'),Path('tests/test_receipt_bundle.py')]
    result = dict(verified=verified,bytes=len(data),python=sys.version.split()[0],numpy=numpy.__version__,
                  pins={p.as_posix():sha256(p.read_bytes()).hexdigest() for p in files})
    result['pins'][TARGET.as_posix()] = sha256(data).hexdigest()
    for path,value in [(TARGET,data),(ROOT/'results.json',(json.dumps(result,sort_keys=True,indent=2)+'\n').encode())]:
        if path.exists():
            assert path.read_bytes()==value
        else:
            with path.open('xb') as f:
                f.write(value)
    print(len(data),verified)


if __name__=='__main__':
    main()
