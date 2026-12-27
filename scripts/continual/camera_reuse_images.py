"""CL1799. Audit each response model's measurement on the identical public image."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.setrecursionlimit(6500)

from . import side_response_images as previous,side_mix as geometry
from .side_response_images import scene,job,fit

ROOT = Path('artifacts/cl1799_camera_reuse')


class History(previous.History):
    def read(self,stamp,image,*,genuine,removed):
        learner = self.learn
        anchor = learner.anchor
        memory = dict(w=learner.weight.tolist(),count=learner.n,
                      bank=[list(v) for v in learner.history.values()])
        if anchor.setup is not None:
            memory['key'] = [*anchor.setup[0].tolist(),anchor.setup[1]]
            f = geometry.predict(anchor.history,stamp,anchor.setup[1])

        d = super().read(stamp,image,genuine=genuine,removed=removed)
        if d['online']:
            # CL1797 evaluates a NumPy array of exponents on teaching reads
            # and a Python list on unlabeled reads. Preserve its precision.
            ball = d['raw'] if genuine and not removed else None
            teach = ball is not None and f is not None and (
                1.8*anchor.setup[1]<=ball[1]-anchor.pause<=5.5*anchor.setup[1])
            powers = fit.POWERS if teach else fit.POWERS.tolist()
            memory['marks'] = [None if f is None else fit.locate(image,anchor.setup,f,p)
                               for p in powers]
            for role in fit.ROLES:
                value = d[role]
                pos = fit.POWERS.tolist().index(value['p'])
                assert value['mark']==memory['marks'][pos]
                assert value['n']==len(memory['bank'][pos])
        if genuine:
            memory['post'] = dict(w=learner.weight.tolist(),count=learner.n,
                                 bank=[list(v) for v in learner.history.values()])
        return dict(d,context=memory)


def run(i):
    name = f'trial-{i}.json'
    old = fit.ROOT/name
    src = ROOT/name
    with patch.multiple(scene,History=History,ROOT=ROOT,CASES=tuple(range(28))):
        job.run(i)
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(fit.__file__),Path(previous.__file__),src]
    if i in scene.CASES:
        files.append(old)
        a,b = [json.loads(p.read_bytes()) for p in (old,src)]
        for x,y in zip(a['records'],b['records'],strict=True):
            for c,values in y['cameras'].items():
                for z in values.values():
                    z.pop('context')
            assert x==y
    with (ROOT/f'audit-{i}.json').open('x') as out:
        out.write(json.dumps(scene.pins(files))+'\n')


if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    for i in range(int(sys.argv[1]),28,3):
        run(i)
