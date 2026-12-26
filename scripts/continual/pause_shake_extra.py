"""CL1628. Complete the six remaining pairs, or verify a specified stored room."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import cv2

from . import pause_shake_images as play
from .pause_shake_images import ROOT,panel,archive


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run(verify_room=None):
    cv2.setNumThreads(1)
    model = panel.panel.residual.fit(panel.panel.residual.pairs()[:4],False)
    files = [Path(__file__),Path(play.__file__),ROOT/'COMPLETION.md']
    costs,rows = [],[]
    with play.ready_gate.pinned() as modules:
        for g in range(4,8):
            path = ROOT/f'room-{g}.json.gz'
            files.append(path)
            if verify_room is not None and g!=verify_room:
                continue
            previous = read(path)['rows']
            ref = read(archive.ROOT/f'room-{g}.json.gz')['rows']
            if verify_room is not None:
                for a,b in zip(ref,previous):
                    assert json.loads(json.dumps(play.matched(g,a,model,modules),allow_nan=False))==b
                return
            for old in ref[len(previous):]:
                if costs and process_time()+max(costs)>42:
                    break
                start = process_time()
                rows.append(play.matched(g,old,model,modules))
                costs.append(process_time()-start)
                print(g,old['kind'],process_time(),flush=True)
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    results = dict(pins=pins,rows=rows)
    target = ROOT/'completion.json.gz'
    if target.exists():
        saved = read(target)
        saved.pop('cpu')
        assert saved==json.loads(json.dumps(results,allow_nan=False))
    else:
        results['cpu'] = process_time()
        with target.open('xb') as out:
            out.write(gzip.compress(json.dumps(results,allow_nan=False,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-room',type=int,choices=range(4,8))
    run(parser.parse_args().verify_room)
