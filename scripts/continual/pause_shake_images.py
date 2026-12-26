"""CL1628. Paired camera shake on identical decoded pixels, shadow observation only."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import cv2
import numpy as np

from . import desk_marks, exposure_cache, pause_match_score as verify, pause_shake as correction
from .pause_match_score import archive, observer
from .pause_match_images import panel, ready_gate

ROOT = Path('artifacts/cl1628_pause_shake')
SETTINGS = ('shake','stationary')


def clean(r):
    return dict(r,features=[{k:v for k,v in f.items() if k!='elapsed_ms'} for f in r['features']])


def trial(g,kind,model,modules,stationary):
    corrected,offsets = [],[]
    create = archive.motion_case
    def offer(seed,task):
        obj = create(seed,task)
        if stationary:
            # The class method retains the underlying distractor. Only the
            # CL1626 instance overlay adding the camera shake is omitted.
            del obj.overlay
        return obj

    class Paired(observer.Bilateral):
        def __init__(self):
            super().__init__()
            self.register = correction.Register()
            self.tracker = desk_marks.PersistentStreak()
            self.other = observer.Bilateral()

        def observe(self,stamp,image,mark,read):
            original = super().observe(stamp,image,mark,read)
            stable,shift,n = self.register.read(stamp,image)
            ball = self.tracker.locate(stamp,stable)
            if ball is None:
                ball = desk_marks.small_recovery(self.tracker,stamp,stable)
            features = self.other.observe(stamp,stable,ball,read)
            corrected.append(dict(stamp=stamp,read=read,mark=ball,support=features))
            offsets.append(dict(stamp=stamp,shift=shift,agree=n))
            return original

    with patch.object(archive,'motion_case',offer),patch.object(panel.sense,'Support',Paired):
        data = clean(archive.trial(g,kind,model,modules))
    assert len(corrected)==len(data['features'])==len(offsets)
    for x,y in zip(corrected,data['features'],strict=True):
        assert (x['stamp'],x['read'])==(y['stamp'],y['read'])
    return dict(raw=data,registered=corrected,offsets=offsets)


def matched(g,old,model,modules):
    with exposure_cache.shared(max_bytes=140<<20,max_images=128) as stats:
        a = trial(g,old['kind'],model,modules,False)
        assert stats.rendered and not stats.hits
        b = trial(g,old['kind'],model,modules,True)
        assert stats.hits==stats.rendered==stats.stored
    x,y = a['raw'],b['raw']
    assert json.loads(json.dumps(x,allow_nan=False))==clean(old)
    assert all(x[k]==y[k] for k in ('seed','kind','sensor','color','prefix','release','deadline'))
    for f,h in zip(x['features'],y['features'],strict=True):
        assert (f['stamp'],f['read'])==(h['stamp'],h['read'])
        if f['stamp']<=0.:
            assert f==h
    assert [v for v in x['timeline'] if v['read']<=0.]==[v for v in y['timeline'] if v['read']<=0.]
    return dict(shake=a,stationary=b,cached=stats.hits)


def run(g):
    assert g in range(4,8)
    cv2.setNumThreads(1)
    model = panel.panel.residual.fit(panel.panel.residual.pairs()[:4],False)
    source = archive.ROOT/f'room-{g}.json.gz'
    previous = json.loads(gzip.decompress(source.read_bytes()))
    assert [r['kind'] for r in previous['rows']]==list(archive.KINDS)
    pins = previous['pins'].copy()
    for p in [source,ROOT/'PROTOCOL.md',Path(__file__),Path(exposure_cache.__file__),
              Path(correction.__file__),Path(verify.__file__)]:
        pins[str(p.resolve().relative_to(Path.cwd()))] = sha256(p.read_bytes()).hexdigest()
    costs,rows = [],[]
    with ready_gate.pinned() as modules:
        assert all(pins[k]==v for k,v in modules.pins.items())
        for old in previous['rows']:
            if costs and process_time()+max(costs)>58:
                break
            start = process_time()
            pair = matched(g,old,model,modules)
            rows.append(pair)
            costs.append(process_time()-start)
            print(g,old['kind'],process_time(),pair['cached'],flush=True)
    data = dict(pins=pins,room=g,rows=rows)
    out = ROOT/f'room-{g}.json.gz'
    if out.exists():
        prior = json.loads(gzip.decompress(out.read_bytes()))
        prior.pop('cpu')
        assert prior==json.loads(json.dumps(data,allow_nan=False))
    else:
        data['cpu'] = process_time()
        with out.open('xb') as f:
            f.write(gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    run(int(sys.argv[1]))
