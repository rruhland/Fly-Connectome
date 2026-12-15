"""CL108. Use CL103 capture on CL107 games."""
from pathlib import Path
import os
import sys
from unittest.mock import patch
from . import reach_audit as cap,live_recovery as live
from .reach_audit import _read,_write,digest

ROOT = Path('artifacts/cl108_body_key')
PLAN = ROOT/'PROTOCOL.md'


def source(panel,slot,i):
    assert panel==0
    folder = live.folder(slot)
    meta = folder/'fixed.json'
    path = folder/f'fixed-{i:02}.json.gz'
    assert digest(meta)==_read(live.ROOT/'results.json')['pins'][str(meta)]
    assert digest(path)==_read(meta)['files'][i]
    return path


def capture(slot):
    sys.setrecursionlimit(5000)
    core = sorted(os.sched_getaffinity(0))[slot]
    with patch.multiple(cap,PANEL=(live,),ROOT=ROOT,PLAN=PLAN,source=source):
        cap.save(0,slot,core)
    path = ROOT/f'cuts-0-{slot}.json'
    meta = _read(path)
    for f in [Path(__file__),Path(live.__file__)]:
        meta['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    _write(path,meta)


if __name__=='__main__':
    capture(int(sys.argv[1]))
