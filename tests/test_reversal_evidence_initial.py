"""CL1647. Reproduce the pre-audit result apart from the corrected implementation."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys


def test_initial_source_and_forecast(tmp_path):
    root = Path('artifacts/cl1647_reversal_evidence')
    dest = root/'initial.json.gz'
    obj = json.loads(gzip.decompress(dest.read_bytes()))
    for path,expected in obj['pins'].items():
        p = Path(path)
        src = root/'initial_source'/p.name if p.suffix=='.py' else p
        assert sha256(src.read_bytes()).hexdigest()==expected
        (tmp_path/p).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,tmp_path/p)
    for d in ('scripts','scripts/continual'):
        (tmp_path/d/'__init__.py').touch()
    shutil.copyfile(dest,tmp_path/dest)
    cmd = 'from scripts.continual.reversal_evidence_score import main,ROOT;main(ROOT/"initial.json.gz")'
    subprocess.run([sys.executable,'-B','-c',cmd],cwd=tmp_path,check=True)
