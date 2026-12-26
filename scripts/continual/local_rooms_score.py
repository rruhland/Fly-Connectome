"""CL1391. Same independent reconstruction and metrics as the CL1389 comparisons."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from . import local_rooms as run, local_pitch_score as study
from .local_rooms import ROOT,MODES


def main():
    prior = SimpleNamespace(ROOT=run.local.ROOT,FIRST=run.FIRST,LEVEL=run.LEVEL)
    names = {k:ROOT/k for k in MODES}
    result = study.score(ROOT,prior,names)
    for src in (__file__,run.__file__):
        path = Path(src)
        result['pins'][str(path.resolve().relative_to(Path.cwd()))] = sha256(path.read_bytes()).hexdigest()
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        with run.roster(),patch.object(study,'ROOT',ROOT):
            study.audit(sys.argv[1])
    else:
        main()
