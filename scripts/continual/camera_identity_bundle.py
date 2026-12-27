"""Build and smoke-test a portable offline CL1845 reader using only the standard library."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from . import camera_identity as check, camera_identity_log as local
from . import ready_phase_audit as reader, ready_phase_audit_score as archive
from .camera_identity_score import ROOT

BUNDLE = ROOT / 'ready-camera-timing.zip'


def examples():
    aligned = archive.example()
    for s, m, times in zip(aligned['samples'], aligned['marks'], aligned['onset']['wrist'], strict=True):
        times[0] = times[1] = s['stamp']
        m[2][1] = 390. - (m[0][1]-m[1][1])
    return dict(aligned=aligned, disagreement=archive.example())


def contents():
    files = {'START.md': (ROOT / 'START.md').read_bytes(),
             'review.py': b'from scripts.continual.camera_identity_log import main\n\nmain()\n',
             'scripts/__init__.py': b'', 'scripts/continual/__init__.py': b''}
    for module in (local, check, reader):
        path = Path(module.__file__)
        files['scripts/continual/' + path.name] = path.read_bytes()
    for name, data in examples().items():
        files[f'examples/{name}.json'] = (json.dumps(data, indent=2, allow_nan=False)+'\n').encode()
    return files


def verify(record=False):
    payload = contents()
    if record:
        with ZipFile(BUNDLE, 'x') as package:
            for name, blob in payload.items():
                entry = ZipInfo(name)
                entry.external_attr = 0o100644 << 16
                package.writestr(entry, blob, compress_type=ZIP_DEFLATED)
    with TemporaryDirectory() as temp, ZipFile(BUNDLE) as package:
        root = Path(temp)
        assert package.namelist() == list(payload)
        for name, raw in payload.items():
            data = package.read(name)
            assert data == raw
            target = root / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
        for name, data in examples().items():
            command = [sys.executable, '-B', '-E', '-S', 'review.py', f'examples/{name}.json']
            numeric = json.loads(subprocess.check_output(command, cwd=root))
            report = subprocess.check_output([*command, '--text'], cwd=root, text=True)
            assert numeric == local.inspect(data)
            event, = numeric['events']
            assert event['prior_rise'] and (event['timing'] is None) == (name == 'disagreement')
            assert ('3.34 ms' if name == 'aligned' else '+2.083 radii') in report
            print(report)
        # No output files, caches or changes to the sample records.
        assert {str(f.relative_to(root)):f.read_bytes() for f in root.rglob('*') if f.is_file()} == payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    verify(parser.parse_args().record)
