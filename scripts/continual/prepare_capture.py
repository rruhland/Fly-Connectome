"""CL290. Reissue stock CL255 through the preparatory and ordinary decision points."""
import sys
from pathlib import Path
from unittest.mock import patch
from . import reply_capture as source
from .reply_capture import record,cap,digest,_read,_write

ROOT = Path('artifacts/cl290_prepare_credit')
SCHEDULE = record.schedule


def schedule(p,k):
    return SCHEDULE(p,k)[0],cap.index(p,k)[0]


def run(slot,core):
    with (patch.object(record,'ROOT',ROOT),patch.object(record,'schedule',schedule),
          patch.object(record,'capture',source)):
        record.run(slot,core)
    path = ROOT/f'cuts-{slot}.json'
    info = _read(path)
    for m in (source,source.src,source.src.capture,record):
        f = Path(m.__file__)
        info['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    _write(path,info)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'cuts')
