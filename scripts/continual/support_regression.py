"""CL1633. Complete the earlier appearance comparison on all remaining challenges."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import earlier_reference as age
from .earlier_reference import ready_gate,panel,observer,fresh,assess,Compare,timing,grade

ROOT = Path('artifacts/cl1633_support_regression')


def run(slot):
    import cv2
    cv2.setNumThreads(1)
    model = panel.panel.residual.fit(panel.panel.residual.pairs()[:4],False)
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(age.__file__),*(Path(m.__file__) for m in
              (panel,fresh,observer,observer.core,grade,timing,ready_gate))]
    rows = []
    with ready_gate.pinned() as modules,patch.object(panel.sense,'Support',Compare):
        pins = modules.pins.copy()
        for g in (slot,slot+4):
            for changed in (False,True):
                path = (fresh.ROOT if changed else panel.ROOT)/f'room-{g}.json.gz'
                files.append(path)
                block = json.loads(gzip.decompress(path.read_bytes()))
                pins.update(block['pins'])
                for k in (fresh.KINDS if changed else panel.KINDS):
                    if k in age.KINDS:
                        continue
                    old, = [z for z in block['rows'] if z['kind']==k and z['seed']%100==g]
                    r = fresh.trial(g,k,model,modules) if changed else panel.render(g,k,model,modules)
                    item = assess(r,old,changed)
                    rows.append(item)
                    print(r['seed'],k,[v['times']['both'] for v in item.values()],process_time(),flush=True)
    pins.update({str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    with (ROOT/f'block-{slot}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=rows,pins=pins,cpu=process_time()),
                              allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    run(int(sys.argv[1]))
