"""CL1797. Causal observer on the independently rendered CL1795 challenge."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.setrecursionlimit(6500)

from . import side_realism as scene, side_realism_images as job,side_response as fit


class History(scene.History):
    def __init__(self,fixed):
        super().__init__(fixed)
        self.learn = fit.Learner()

    def read(self,stamp,image,*,genuine,removed):
        d = super().read(stamp,image,genuine=genuine,removed=removed)
        d.update(self.learn.read(stamp,image,d['raw'] if genuine and not removed else None))
        return d


def run(i):
    filename = f'trial-{i}.json'
    src = scene.ROOT/filename
    with patch.multiple(scene,History=History,ROOT=fit.ROOT):
        job.run(i)
    f = fit.ROOT/filename
    data = json.loads(f.read_bytes())
    old = json.loads(src.read_bytes())
    for a,b in zip(old['records'],data['records'],strict=True):
        assert a['truth']==b['truth'] and a['stamp']==b['stamp']
        for name,bank in a['cameras'].items():
            for kind,r in bank.items():
                clone = b['cameras'][name][kind]
                assert all(clone[k]==v for k,v in r.items())
    files = [Path(__file__),Path(fit.__file__),src,fit.ROOT/'PROTOCOL.md']
    with (fit.ROOT/f'audit-{i}.json').open('x') as out:
        out.write(json.dumps(scene.pins([*files,f]))+'\n')


if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    for i in scene.CASES[int(sys.argv[1])::2]:
        run(i)
