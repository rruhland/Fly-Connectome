"""CL277. Capture pre-reply and ordinary cuts for the separate CL255 control."""
import sys
from pathlib import Path
from unittest.mock import patch
from . import shared_inputs as src,pre_reply_capture as record
from .shared_inputs import cap,digest,_read,_write

ROOT = Path('artifacts/cl277_reply_memory')


def games(files):
    for i,entry in enumerate(src.games(files)):
        if i>=32:
            yield entry


def schedule(p,k):
    if k<2:
        return ()
    receipt = p['credit'][k-1]['t']+1
    cue,_ = cap.index(p,k)
    assert receipt<60*p['placements']['delivered'][k]['far_contact']['time']<cue
    return receipt,cue


def run(slot,core):
    with (patch.object(record,'ROOT',ROOT),patch.object(record,'schedule',schedule),
          patch.object(record,'capture',sys.modules[__name__])):
        record.run(slot,core)
    path = ROOT/f'cuts-{slot}.json'
    info = _read(path)
    for m in (src,record,src.capture):
        f = Path(m.__file__)
        info['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    _write(path,info)


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'cuts')
